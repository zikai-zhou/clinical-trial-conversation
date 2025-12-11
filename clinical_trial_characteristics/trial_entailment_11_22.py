from __future__ import annotations
import json
import os
import sys
from pathlib import Path
from typing import Dict, Any, List
import re
import requests

# Add patient_side path for schema implications
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), "trial_conversation", "irsrc", "patient_side"))

import apply_schema_implications as impl_mod
from tqdm import tqdm

# =========================
# ===== Config / SNOMED ===
# =========================

SNOWSTORM_BASE = os.getenv("SNOWSTORM_BASE", "http://localhost:8080")
SNOWSTORM_BRANCH = os.getenv("SNOWSTORM_BRANCH", "MAIN")
HIER_FORM = os.getenv("SNOWSTORM_FORM", "inferred")
MAX_ANCESTOR_DEPTH = int(os.getenv("MAX_ANCESTOR_DEPTH", "3"))  # Maximum depth for ancestor traversal

# Timeframe regex (aligned with their driver)
TIMEFRAME_UNITS = r"(?:minutes|hours|days|weeks|months|years)"
TIMEFRAME_RE = (
    r"(?:now|inthehistory|inthefuture|"
    r"inthepast\d+" + TIMEFRAME_UNITS + r"|"
    r"inthefuture\d+" + TIMEFRAME_UNITS + r"|"
    r"foradurationof\d+" + TIMEFRAME_UNITS + r")"
)
TF_RX = re.compile(TIMEFRAME_RE)

# Semantic-tag based filtering (to avoid super-generic ancestors)
DISALLOWED_SEMANTIC_TAGS = {
    "clinical finding",
    "finding",
    "disorder",
    "qualifier value",
    "situation",
    "core metadata concept",
    "metadata",
}

DISALLOWED_FSN_TERMS = {
    "snomed ct concept",
}

# SNOMED CT top-level concept IDs
SNOMED_TOP_LEVEL_CONCEPTS = {
    "123037004",  # Body structure
    "404684003",  # Clinical finding
    "308916002",  # Environment or geographical location
    "272379006",  # Event
    "363787002",  # Observable entity
    "410607006",  # Organism
    "373873005",  # Pharmaceutical / biologic product
    "78621006",   # Physical force
    "260787004",  # Physical object
    "71388002",   # Procedure
    "362981000",  # Qualifier value
    "419891008",  # Record artifact
    "243796009",  # Situation with explicit context
    "900000000000441003",  # SNOMED CT Model Component
    "48176007",   # Social context
    "370115009",  # Special concept
    "123038009",  # Specimen
    "254291000",  # Staging and scales
    "105590001",  # Substance
    "64572001",  # Disease
}

# =========================
# ===== SNOMED Helpers ====
# =========================

def fetch_concept_parents(concept_id: str) -> List[Dict[str, Any]]:
    """Fetch direct parents from Snowstorm."""
    url = f"{SNOWSTORM_BASE}/browser/{SNOWSTORM_BRANCH}/concepts/{concept_id}/parents"
    params = {"form": HIER_FORM}
    try:
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return [
            {
                "conceptId": item.get("conceptId", ""),
                "preferred_term": item.get("pt", {}).get("term", ""),
                "fully_specified_name": item.get("fsn", {}).get("term", ""),
                "active": item.get("active", True),
                "definitionStatus": item.get("definitionStatus", "")
            }
            for item in data
        ]
    except Exception as e:
        print(f"[WARN] Failed to fetch parents for {concept_id}: {e}")
        return []


def fetch_concept_ancestors(concept_id: str, max_depth: int = MAX_ANCESTOR_DEPTH) -> List[Dict[str, Any]]:
    """
    Fetch ancestors from Snowstorm up to a specified depth.
    
    Args:
        concept_id: The SNOMED concept ID to fetch ancestors for
        max_depth: Maximum depth to traverse (default: 3). 
                  Depth 1 = direct parents, Depth 2 = grandparents, Depth 3 = great-grandparents.
    
    Returns:
        List of ancestor concepts up to max_depth levels.
    """
    if max_depth <= 0:
        return []
    
    all_ancestors: List[Dict[str, Any]] = []
    seen_concept_ids: set[str] = {concept_id}  # Track original to avoid cycles
    current_level: set[str] = {concept_id}
    
    for depth in range(1, max_depth + 1):
        if not current_level:
            break
        
        next_level: set[str] = set()
        
        for cid in current_level:
            parents = fetch_concept_parents(cid)
            for parent in parents:
                parent_id = parent.get("conceptId", "")
                if parent_id and parent_id not in seen_concept_ids:
                    all_ancestors.append(parent)
                    seen_concept_ids.add(parent_id)
                    next_level.add(parent_id)
        
        current_level = next_level
    
    return all_ancestors


# =========================
# ===== Timeframes / Names
# =========================

def extract_timeframe_token(var_name: str) -> str:
    """
    Extract timeframe token from variable name using the same pattern
    as the patient driver (TF_RX). Defaults to 'now' if none found.
    """
    m = TF_RX.search(var_name or "")
    return m.group(0) if m else "now"


def _split_base_and_tf(varname: str) -> tuple[str, str]:
    """
    Split variable name into (base, timeframe_token) using TF_RX.
    If no timeframe token, return (varname, 'now').
    """
    m = TF_RX.search(varname or "")
    if not m:
        return varname, "now"
    tf = m.group(0)
    s, e = m.span()
    base = (varname[:s] + varname[e:]).strip("_")
    base = re.sub(r"__+", "_", base)
    return base, tf


def _canonize_entity_form(term: str) -> str:
    s = (term or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")


def _get_semantic_tag(fsn: str) -> str:
    """
    Extract SNOMED semantic tag from fully specified name, e.g.
    'Silent cerebral infarct (disorder)' -> 'disorder'
    """
    if not fsn:
        return ""
    fsn = fsn.strip()
    if "(" in fsn and fsn.endswith(")"):
        return fsn[fsn.rfind("(") + 1:-1].strip().lower()
    return ""


def _is_reasonable_ancestor(
    original: Dict[str, Any],
    parent: Dict[str, Any],
    context_role: str | None = None,
) -> bool:
    """
    Filter out over-general ancestors such as 'SNOMED CT Concept (core metadata concept)',
    'Disease (disorder)', 'Clinical finding (finding)', etc.

    Heuristics (conservative):
      - Drop explicitly blacklisted FSN terms (e.g. 'snomed ct concept')
      - Drop ancestors with very generic semantic tags unless they share the same tag
        as the original concept.
    """
    parent_term = (parent.get("preferred_term") or parent.get("fully_specified_name") or "").strip().lower()
    parent_fsn = parent.get("fully_specified_name", "") or ""
    parent_tag = _get_semantic_tag(parent_fsn)
    parent_conceptId = parent.get("conceptId", "")

    orig_fsn = original.get("fully_specified_name", "") or ""
    orig_tag = _get_semantic_tag(orig_fsn)

    # 1) Explicit bad FSN roots
    if parent_term in DISALLOWED_FSN_TERMS:
        return False
    
    # 2) SNOMED top-level concepts (too abstract)
    if parent_conceptId in SNOMED_TOP_LEVEL_CONCEPTS:
        print(f"[FILTER] Excluding top-level concept: {parent_term} ({parent_conceptId})")
        return False


    # 2) Drop very generic semantic tags unless same tag as original
    if parent_tag in DISALLOWED_SEMANTIC_TAGS and parent_tag != orig_tag:
        return False

    # 3) If we ever want context_role-specific constraints, plug here.
    #    For now, we keep it neutral.
    return True


# =========================
# ===== I/O helpers =======
# =========================

def load_trial_variables(trial_id: str, output_dir: str) -> List[Dict[str, Any]]:
    var_file = Path(output_dir) / trial_id / "06_final_variable_names_with_templates.json"
    if not var_file.exists():
        var_file = Path(output_dir) / trial_id / "05_final_variable_names.json"
        if not var_file.exists():
            raise FileNotFoundError("Variable file not found")

    with open(var_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    variables: List[Dict[str, Any]] = []
    var_dict = data.get("coded_variables") or data.get("unique_variable_names", {})

    for var_name, var_data in var_dict.items():
        conceptId = var_data.get("conceptId", "")
        if not conceptId:
            continue

        row = {
            "entity_variable_name": var_name,
            "conceptId": conceptId,
            "preferred_term": var_data.get("preferred_term", ""),
            "fully_specified_name": var_data.get("fully_specified_name", ""),
            "extracted_value": True,
            "type": "Bool",
            "timeframe": var_data.get("timeframe", "now"),
            "template": var_data.get("template", ""),
            "entity_canonical_form": var_data.get("entity_canonical_form", ""),
            "context_role": var_data.get("context_role", ""),
        }
        variables.append(row)

    return variables


# =========================
# ===== ISA enrichment ====
# =========================

def run_isa_enrichment(variables: List[Dict[str, Any]], trial_id: str, output_dir: str) -> List[Dict[str, Any]]:
    """Fetch parent and ancestor concepts for each variable from Snowstorm."""
    print(f"[ISA] Fetching concept hierarchies from Snowstorm...")
    enriched: List[Dict[str, Any]] = []

    for var in variables:
        conceptId = var.get("conceptId", "")
        if not conceptId:
            enriched.append(var)
            continue

        print(f"[ISA] Processing {var.get('entity_variable_name', 'N/A')} (concept {conceptId})")

        parents = fetch_concept_parents(conceptId)
        ancestors = fetch_concept_ancestors(conceptId)

        enriched_var = dict(var)
        enriched_var["parents_inferred"] = parents
        enriched_var["ancestors_inferred"] = ancestors
        enriched_var["enrichment_mode"] = "ancestors"

        enriched.append(enriched_var)

    return enriched


# =========================
# ===== Schema implic. ====
# =========================

def run_schema_implications(isa_enriched: List[Dict[str, Any]], trial_id: str, output_dir: str) -> List[Dict[str, Any]]:
    """
    Run apply_schema_implications and merge its outputs with our ISA-enriched variables.

    We preserve your original behavior but add a derivation_stage for provenance.
    """
    temp_isa_dir = Path(output_dir) / trial_id / ".temp_isa"
    temp_impl_dir = Path(output_dir) / trial_id / ".temp_impl"
    # temp_isa_dir.mkdir(parents=True, exist_ok=True)
    temp_impl_dir.mkdir(parents=True, exist_ok=True)

    # # Write ISA-enriched data to temp_isa_dir so process_patient can read it
    # isa_enriched_file = temp_isa_dir / "canonical.enriched.jsonl"
    # with open(isa_enriched_file, "w", encoding="utf-8") as f:
    #     for var in isa_enriched:
    #         json.dump(var, f, ensure_ascii=False)
    #         f.write("\n")

    rules = impl_mod.load_rules()
    tf_cfg = {"allow_timeframe_implications": True}

    try:
        rows, sch, tf = impl_mod.process_patient(str(temp_isa_dir), str(temp_impl_dir), rules.get("rules", []), tf_cfg)

        impl_file = temp_impl_dir / "canonical.enriched.implications.structured.json"
        enriched_file = temp_impl_dir / "canonical.enriched.jsonl"

        final: List[Dict[str, Any]] = []

        # Base enriched rows (if any)
        if enriched_file.exists():
            with open(enriched_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        final.append(obj)

        # Flatten implications
        if impl_file.exists():
            with open(impl_file, "r", encoding="utf-8") as f:
                impl_doc = json.load(f)

            if isinstance(impl_doc, dict):
                for group in impl_doc.get("groups", {}).values():
                    if isinstance(group, list):
                        for item in group:
                            if not isinstance(item, dict):
                                continue
                            # Explicit "name" row (schema/timeframe source)
                            nm = item.get("name")
                            if isinstance(nm, str) and nm:
                                final.append({
                                    "entity_variable_name": nm,
                                    "extracted_value": bool(item.get("extracted_value", True)),
                                    "type": "Bool",
                                    "fact_id": "schema_implied",
                                    "derivation_stage": "implication",
                                })
                            # Implied rows
                            for implied in item.get("implied", []) or []:
                                if not isinstance(implied, dict):
                                    continue
                                iname = implied.get("name")
                                if not isinstance(iname, str) or not iname:
                                    continue
                                final.append({
                                    "entity_variable_name": iname,
                                    "extracted_value": bool(implied.get("value", True)),
                                    "type": "Bool",
                                    "fact_id": "schema_implied",
                                    "derivation_stage": "implication",
                                })

        return final if final else isa_enriched
    except Exception as e:
        print(f"[WARN] Schema implications failed: {e}")
        return isa_enriched


# =========================
# ===== Template helpers ==
# =========================

def detect_trial_template(var_name: str) -> tuple | None:
    patterns = [
        (r"^(trial_intervention_includes_)(.+?)(_now|_inthefuture\d+\w+|_inthepast\d+\w+)$",
         "trial_intervention_includes_{entity}{timeframe}"),
        (r"^(trial_primary_endpoint_includes_)(.+?)(_inthefuture\d+\w+|_now|_inthepast\d+\w+)$",
         "trial_primary_endpoint_includes_{entity}{timeframe}"),
        (r"^(trial_secondary_endpoint_includes_)(.+?)(_inthefuture\d+\w+|_now|_inthepast\d+\w+)$",
         "trial_secondary_endpoint_includes_{entity}{timeframe}"),
        (r"^(trial_targets_condition_)(.+?)(_now|_inthefuture\d+\w+|_inthepast\d+\w+)?$",
         "trial_targets_condition_{entity}{timeframe}"),
        (r"^(trial_excludes_condition_)(.+?)(_now|_inthefuture\d+\w+|_inthepast\d+\w+)?$",
         "trial_excludes_condition_{entity}{timeframe}"),
    ]

    for pattern, template in patterns:
        match = re.match(pattern, var_name)
        if match:
            prefix = match.group(1)
            entity = match.group(2)
            timeframe = match.group(3) if len(match.groups()) >= 3 else ""
            return (template, prefix, entity, timeframe or "")
    return None


# =========================
# ===== ISA → entailed ====
# =========================

def generate_entailed_variables_from_enriched(enriched_vars: List[Dict[str, Any]]) -> List[Dict[Any, Any]]:
    """
    Generate ISA-derived trial-level variables from SNOMED parents/ancestors,
    with semantic filtering to avoid over-general ancestors.
    """
    entailed: List[Dict[str, Any]] = []
    # Avoid duplicates: (var_name, conceptId, derivation_rule)
    seen_keys = set()

    for var in enriched_vars:
        var_name = var.get("entity_variable_name", "")
        if not var_name:
            continue

        template = var.get("template", "")
        timeframe = var.get("timeframe", "") or extract_timeframe_token(var_name)
        context_role = var.get("context_role", "")

        # If no template, attempt to infer from the variable name
        if not template:
            template_info = detect_trial_template(var_name)
            if not template_info:
                print(f"[GEN] Skipping {var_name}: no template detected")
                continue
            _, _, _, tf = template_info
            # If template does not contain timeframe, fall back to detected tf token
            if tf:
                timeframe = tf

        original_conceptId = var.get("conceptId", "")
        parents = var.get("parents_inferred", []) or []
        ancestors = var.get("ancestors_inferred", []) or []

        print(f"[GEN] Processing {var_name}: {len(parents)} parents, {len(ancestors)} ancestors")

        if not parents and not ancestors:
            print(f"[GEN] Skipping {var_name}: no parents or ancestors")
            continue

        all_parents = list(parents) + list(ancestors)
        seen_conceptIds = {original_conceptId}

        for parent in all_parents:
            conceptId = parent.get("conceptId", "")
            if not conceptId or conceptId in seen_conceptIds:
                continue
            seen_conceptIds.add(conceptId)

            # Semantic filtering
            if not _is_reasonable_ancestor(var, parent, context_role):
                print(f"[GEN] Filtered out ancestor {conceptId} for {var_name}")
                continue

            term = parent.get("preferred_term") or parent.get("fully_specified_name", "")
            if not term:
                print(f"[GEN] Skipping parent {conceptId}: no term")
                continue

            canon_entity = _canonize_entity_form(term)
            if not canon_entity:
                print(f"[GEN] Skipping parent {conceptId} ({term}): canonicalization failed")
                continue

            # Build entailed variable name
            if template and "{entity_canonical_form}" in template:
                entailed_var_name = template.replace("{entity_canonical_form}", canon_entity)
                if "{timeframe}" in entailed_var_name:
                    entailed_var_name = entailed_var_name.replace("{timeframe}", timeframe if timeframe else "")
            else:
                template_info = detect_trial_template(var_name)
                if not template_info:
                    print(f"[GEN] Cannot generate for parent {conceptId}: template detection failed")
                    continue
                _, prefix, _, tf = template_info
                tf_token = tf if tf else timeframe
                entailed_var_name = f"{prefix}{canon_entity}{tf_token}"

            key = (entailed_var_name, conceptId, "isa")
            if key in seen_keys:
                continue
            seen_keys.add(key)

            print(f"[GEN] Generated: {entailed_var_name} from {var_name}")

            entailed.append({
                "entity_variable_name": entailed_var_name,
                "conceptId": conceptId,
                "preferred_term": term,
                "extracted_value": True,
                "type": "Bool",
                "timeframe": timeframe,
                "template": template,
                "entity_canonical_form": canon_entity,
                "fact_id": "isa_derived",
                "derivation_stage": "isa",
                "source_variable_name": var_name,
                "source_conceptId": original_conceptId,
                "derivation_rule": "isa",
                "context_role": context_role,
            })

    print(f"[GEN] Total entailed variables generated: {len(entailed)}")
    return entailed


# =========================
# ===== Saving helpers ====
# =========================

def save_enriched_results(enriched_vars: List[Dict[str, Any]], trial_id: str, output_dir: str):
    output_path = Path(output_dir) / trial_id / "07_entailment_enriched.json"
    result = {
        "trial_id": trial_id,
        "original_count": len([v for v in enriched_vars if not v.get("fact_id")]),
        "enriched_count": len(enriched_vars),
        "variables": enriched_vars
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[SAVE] {output_path}")


def save_entailed_variables_list(enriched_vars: List[Dict[str, Any]], trial_id: str, output_dir: str):
    original_vars = set()
    entailed_vars: List[Dict[str, Any]] = []

    for var in enriched_vars:
        var_name = var.get("entity_variable_name", "")
        if not var_name:
            continue

        fact_id = var.get("fact_id", "")
        derived_conceptId = var.get("derived_conceptId") or var.get("target_conceptId")
        source_var = var.get("source_variable_name", "")

        if not fact_id and not derived_conceptId:
            original_vars.add(var_name)
        else:
            cid = var.get("conceptId") or derived_conceptId
            base, tf = _split_base_and_tf(var_name)
            entailed_vars.append({
                "variable_name": var_name,
                "base_name": base,
                "conceptId": cid,
                "preferred_term": var.get("preferred_term", ""),
                "source_variable": source_var,
                "derivation_rule": var.get("derivation_rule", "isa"),
                "derivation_stage": var.get("derivation_stage", ""),
                "timeframe": tf,
            })

    output_path = Path(output_dir) / trial_id / "08_entailed_variables.json"
    result = {
        "trial_id": trial_id,
        "original_variables": sorted(list(original_vars)),
        "entailed_variables": entailed_vars,
        "stats": {
            "original_count": len(original_vars),
            "entailed_count": len(entailed_vars),
            "total_count": len(original_vars) + len(entailed_vars)
        }
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[SAVE] {output_path}")

    list_path = Path(output_dir) / trial_id / "08_entailed_variables_list.txt"
    with open(list_path, "w", encoding="utf-8") as f:
        f.write(f"Trial: {trial_id}\n")
        f.write(f"Original Variables ({len(original_vars)}):\n")
        for var in sorted(original_vars):
            f.write(f"  - {var}\n")
        f.write(f"\nEntailed Variables ({len(entailed_vars)}):\n")
        for var in entailed_vars:
            f.write(f"  - {var['variable_name']}\n")
            if var.get("source_variable"):
                f.write(f"    (from: {var['source_variable']})\n")
    print(f"[SAVE] {list_path}")


# =========================
# ===== Schematization ====
# =========================

def organize_variables_by_family(enriched_vars: List[Dict[str, Any]], original_var_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Organize variables by context_role (family) from coder output.
    """
    families: Dict[str, Dict[str, Any]] = {
        "primary_goal": {},
        "secondary_goal": {},
        "endpoint": {},
        "beneficial_effect": {},
        "adverse_effect": {},
        "active_intervention": {},
        "comparator_intervention": {},
        "unknown": {},
    }

    for var in enriched_vars:
        var_name = var.get("entity_variable_name", "")
        if not var_name:
            continue

        # Determine family from context_role
        family = "unknown"

        context_role = var.get("context_role", "")
        if context_role and context_role in families:
            family = context_role
        elif var_name in original_var_data:
            ctx = original_var_data[var_name].get("context_role", "")
            if ctx and ctx in families:
                family = ctx
        else:
            source_var = var.get("source_variable_name", "")
            if source_var and source_var in original_var_data:
                source_context = original_var_data[source_var].get("context_role", "")
                if source_context and source_context in families:
                    family = source_context

        # Build variable metadata
        is_original = not var.get("fact_id") and not var.get("source_variable_name")

        var_metadata: Dict[str, Any] = {
            "conceptId": var.get("conceptId", ""),
            "preferred_term": var.get("preferred_term", ""),
            "is_original": is_original,
        }

        # Template
        template = var.get("template", "") or (original_var_data.get(var_name, {}).get("template", "") if var_name in original_var_data else "")
        if template:
            var_metadata["template"] = template

        if not is_original:
            source_var = var.get("source_variable_name", "")
            if source_var:
                var_metadata["source_variable"] = source_var

            deriv_rule = var.get("derivation_rule", "")
            if deriv_rule:
                var_metadata["derivation_rule"] = deriv_rule

            if var.get("derivation_stage"):
                var_metadata["derivation_stage"] = var["derivation_stage"]

        # Optional fields
        if var.get("timeframe"):
            var_metadata["timeframe"] = var["timeframe"]

        if var.get("entity_canonical_form"):
            var_metadata["entity_canonical_form"] = var["entity_canonical_form"]

        if var.get("likelihood"):
            var_metadata["likelihood"] = var["likelihood"]

        families[family][var_name] = var_metadata

    # Remove empty families
    return {k: v for k, v in families.items() if v}


def save_schematized_output(
    enriched_vars: List[Dict[str, Any]],
    original_var_data: Dict[str, Any],
    trial_id: str,
    output_dir: str,
):
    """Save the family-organized schematized output."""
    organized = organize_variables_by_family(enriched_vars, original_var_data)

    output = {
        "trial_id": trial_id,
        "schematization_version": "1.1",  # bumped due to ISA filtering & provenance
        "families": organized,
        "stats": {
            family: {
                "total_variables": len(vars_dict),
                "original_variables": sum(1 for v in vars_dict.values() if v.get("is_original")),
                "entailed_variables": sum(1 for v in vars_dict.values() if not v.get("is_original")),
            }
            for family, vars_dict in organized.items()
        },
    }

    output_path = Path(output_dir) / trial_id / "09_schematized_variables.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"[SAVE] Schematized output: {output_path}")

    return output


def load_original_variable_data(trial_id: str, output_dir: str) -> Dict[str, Any]:
    """Load original variable data with context_role and template info."""
    coder_file = Path(output_dir) / trial_id / "06_final_variable_names_with_templates.json"
    if coder_file.exists():
        with open(coder_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("coded_variables", {})

    var_file = Path(output_dir) / trial_id / "05_arbiter_variable_names.json"
    if var_file.exists():
        with open(var_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("unique_variable_names", {})

    return {}


# =========================
# ========= main ==========
# =========================

def main(trial_id: str, output_dir: str = "output/trial_schematization"):
    print(f"[ENTAILMENT] Processing trial: {trial_id}")

    # Load original variable data (includes context_role and template)
    original_var_data = load_original_variable_data(trial_id, output_dir)

    variables = load_trial_variables(trial_id, output_dir)
    print(f"[ENTAILMENT] Loaded {len(variables)} original variables")

    # Ensure context_role / template filled from original_var_data
    for var in variables:
        var_name = var.get("entity_variable_name", "")
        if var_name in original_var_data:
            src = original_var_data[var_name]
            if not var.get("context_role"):
                var["context_role"] = src.get("context_role", "")
            if not var.get("template"):
                var["template"] = src.get("template", "")

    isa_enriched = run_isa_enrichment(variables, trial_id, output_dir)
    print(f"[ENTAILMENT] ISA enrichment: {len(isa_enriched)} total variables")

    entailed_from_concepts = generate_entailed_variables_from_enriched(isa_enriched)
    print(f"[ENTAILMENT] Generated {len(entailed_from_concepts)} entailed variables from concept hierarchies")

    all_enriched = isa_enriched + entailed_from_concepts
    print(f"[ENTAILMENT] Total before schema implications: {len(all_enriched)} variables")

    final_enriched = run_schema_implications(all_enriched, trial_id, output_dir)
    print(f"[ENTAILMENT] After schema implications: {len(final_enriched)} variables")

    # Safety: if implications pipeline returns fewer rows (e.g., bug), keep original enriched
    if len(final_enriched) < len(all_enriched):
        print(f"[WARN] Schema implications reduced variable count from {len(all_enriched)} to {len(final_enriched)}")
        print(f"[WARN] Using all_enriched instead")
        final_enriched = all_enriched

    save_enriched_results(final_enriched, trial_id, output_dir)
    save_entailed_variables_list(final_enriched, trial_id, output_dir)
    save_schematized_output(final_enriched, original_var_data, trial_id, output_dir)

    print(f"[ENTAILMENT] Complete")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--trial_id", help="Trial ID (e.g., NCT00126516)", default="NCT00126516")
    parser.add_argument("--output-dir", default="output/trial_schematization_max_depth_all")
    args = parser.parse_args()

    trialids=sorted(os.listdir(args.output_dir))
    for trialid in tqdm(trialids):
        if "09_schematized_variables.json" in os.listdir(f"{args.output_dir}/{trialid}"):
            continue
        main(trialid, args.output_dir)
    # main(args.trial_id, args.output_dir)
