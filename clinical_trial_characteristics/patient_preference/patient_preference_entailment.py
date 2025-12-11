import json
import os
import re
import sys
import time
import requests
from pathlib import Path
from typing import List, Dict, Any, Set

# Adjust path to import inference_engine if needed
# Assuming inference_engine.py is in the same directory
try:
    from inference_engine import AzureInferenceEngine
except ImportError:
    # Fallback if running from a different root
    sys.path.append(os.path.dirname(__file__))
    from inference_engine import AzureInferenceEngine

# =========================
# ===== Config / SNOMED ===
# =========================

SNOWSTORM_BASE = os.getenv("SNOWSTORM_BASE", "http://localhost:8080")
SNOWSTORM_BRANCH = os.getenv("SNOWSTORM_BRANCH", "MAIN")
HIER_FORM = os.getenv("SNOWSTORM_FORM", "inferred")

# Endpoint config for LLM
ENDPOINT = "https://shreyas-agarwal-and-ziqi-shu-azure.openai.azure.com/openai/deployments/gpt-4.1"

# =========================
# ===== SNOMED Helpers ====
# =========================

def fetch_concept_parents(concept_id: str) -> List[Dict[str, Any]]:
    url = f"{SNOWSTORM_BASE}/browser/{SNOWSTORM_BRANCH}/concepts/{concept_id}/parents"
    params = {"form": HIER_FORM}
    try:
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"[WARN] Failed to fetch parents for {concept_id}: {e}")
        return []

def fetch_concept_ancestors(concept_id: str) -> List[Dict[str, Any]]:
    url = f"{SNOWSTORM_BASE}/browser/{SNOWSTORM_BRANCH}/concepts/{concept_id}/ancestors"
    params = {"form": HIER_FORM}
    try:
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"[WARN] Failed to fetch ancestors for {concept_id}: {e}")
        return []

def fetch_concept_children(concept_id: str) -> List[Dict[str, Any]]:
    url = f"{SNOWSTORM_BASE}/browser/{SNOWSTORM_BRANCH}/concepts/{concept_id}/children"
    params = {"form": HIER_FORM}
    try:
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"[WARN] Failed to fetch children for {concept_id}: {e}")
        return []

def fetch_concept_siblings(concept_id: str) -> List[Dict[str, Any]]:
    parents = fetch_concept_parents(concept_id)
    siblings_map = {}
    for p in parents:
        p_id = p.get("conceptId")
        if not p_id: continue
        children = fetch_concept_children(p_id)
        for child in children:
            c_id = child.get("conceptId")
            if c_id and c_id != concept_id:
                siblings_map[c_id] = child
    return list(siblings_map.values())

def _canonize_entity_form(term: str) -> str:
    s = (term or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")

# =========================
# ===== Core Logic ========
# =========================

def generate_schema_name(template: str, entity_term: str, timeframe: str) -> str:
    canon = _canonize_entity_form(entity_term)
    # Handle template replacements
    # Assuming template has {entity_canonical_form} and {timeframe}
    s = template.replace("{entity_canonical_form}", canon)
    s = s.replace("{timeframe}", timeframe if timeframe else "")
    # Also handle likelihood if present in template but not passed? 
    # Input example template: trial_can_improve_{entity_canonical_form}_{likelihood}_{timeframe}
    # We need to preserve the likelihood from the original if it exists in template
    # But wait, the variable generation in previous code handled this.
    # We'll do simple replacement. If likelihood is missing in args but present in template, it stays as {likelihood} which is bad.
    # For this script, we'll assume we just replace what we have.
    return s

def score_entailment_batch(engine, original_schema, original_rationale, candidates_batch):
    """
    Score a batch of entailed schemas (up to 10).
    candidates_batch: list of dicts with {'entailed_schema', 'relation', 'term', 'id'}
    """
    
    candidates_text = ""
    for idx, cand in enumerate(candidates_batch):
        candidates_text += f"""
Candidate {idx+1}:
- Entailed Schema: "{cand['entailed_schema']}"
- Relation: {cand['relation']} ('{cand['term']}')
"""

    prompt = f"""
You are an expert clinical trial judge. 
We have a patient preference schema and its rationale. We have derived several new schemas via SNOMED CT ontology entailment.

Original Schema: "{original_schema}"
Original Rationale: "{original_rationale}"

Task: Score the validity and informativeness of each entailed schema on a scale of 1 to 5.

Scoring Guide:
1: Not valid or informative at all (e.g. completely irrelevant or factually wrong context).
2: Minimally valid/informative. Technically a relation exists, but it is too broad, too distant, or clinically meaningless for the patient's specific goal.
3: Moderately valid. A reasonable generalization or sibling, but loses significant specificity or clinical utility compared to the original.
4: Valid and informative. A useful generalization or alternative that captures most of the clinical intent, though perhaps slightly less precise than the original.
5: Highly valid and highly informative (e.g. a clinically sound generalization or alternative that maintains the core intent).

Candidates to Score:
{candidates_text}

Return ONLY a JSON object with a list of results in the same order:
{{
  "results": [
    {{ "id": 1, "score": <int 1-5>, "reasoning": "<short explanation>" }},
    ...
  ]
}}
"""
    try:
        response = engine(prompt)[0]
        clean = response.strip().replace("```json", "").replace("```", "")
        data = json.loads(clean)
        results = data.get("results", [])
        # Map back to input order
        output_map = {}
        for res in results:
            try:
                idx = int(res.get("id", -1)) - 1
                if 0 <= idx < len(candidates_batch):
                    output_map[idx] = res
            except:
                continue
        
        final_results = []
        for i in range(len(candidates_batch)):
            if i in output_map:
                final_results.append(output_map[i])
            else:
                final_results.append({"score": 1, "reasoning": "Error or missing in LLM response"})
        return final_results
        
    except Exception as e:
        print(f"[LLM ERROR] {e}")
        # Fallback
        return [{"score": 1, "reasoning": f"Error calling LLM: {str(e)}"} for _ in candidates_batch]

import concurrent.futures

def process_item(item, engine):
    """Process a single item: fetch ancestors/siblings, generate schemas, score in batches."""
    concept_id = item.get("conceptID")
    original_schema = item.get("instantiation")
    original_rationale = item.get("rationale")
    template = item.get("template")
    timeframe = item.get("timeframe")
    likelihood = item.get("likelihood", "")
    
    if "{likelihood}" in template and likelihood:
        template = template.replace("{likelihood}", likelihood)

    processed_item = dict(item)
    entailed_list = []

    if not concept_id:
        processed_item["entailed_schemas"] = []
        return processed_item

    # 1. Ancestors
    ancestors = fetch_concept_ancestors(concept_id)
    # 2. Siblings
    siblings = fetch_concept_siblings(concept_id)

    candidates = []
    seen = set()

    for a in ancestors:
        cid = a.get("conceptId")
        if cid not in seen:
            candidates.append((a, "ancestor"))
            seen.add(cid)
    
    for s in siblings:
        cid = s.get("conceptId")
        if cid not in seen:
            candidates.append((s, "sibling"))
            seen.add(cid)

    print(f"  > {original_schema} ({concept_id}): Found {len(ancestors)} ancestors, {len(siblings)} siblings.")

    # Pre-calculate schemas
    all_prepared_candidates = []
    for concept, rel_type in candidates:
        term = concept.get("preferred_term") or concept.get("pt", {}).get("term", "")
        if not term: continue
        
        new_schema = generate_schema_name(template, term, timeframe)
        all_prepared_candidates.append({
            "entailed_schema": new_schema,
            "conceptID": concept.get("conceptId"),
            "term": term,
            "relation": rel_type,
            "concept_obj": concept
        })

    # Process in batches of 10
    batch_size = 10
    for i in range(0, len(all_prepared_candidates), batch_size):
        batch = all_prepared_candidates[i:i+batch_size]
        # print(f"    Scoring batch {i//batch_size + 1} for {original_schema}...")
        
        scores = score_entailment_batch(
            engine,
            original_schema,
            original_rationale,
            batch
        )
        
        for cand, score_data in zip(batch, scores):
            entailed_list.append({
                "entailed_schema": cand["entailed_schema"],
                "conceptID": cand["conceptID"],
                "term": cand["term"],
                "relation": cand["relation"],
                "score": score_data.get("score"),
                "reasoning": score_data.get("reasoning")
            })

    processed_item["entailed_schemas"] = entailed_list
    return processed_item

def process_file(input_path, output_path, engine):
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    output_data = {}
    
    # Collect all tasks
    # We need to preserve the group structure
    # So we'll iterate groups, submit tasks, and collect results per group
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
        future_to_group_idx = {}
        
        # Submit all tasks
        for group, items in data.items():
            if not isinstance(items, list):
                output_data[group] = items
                continue
            
            output_data[group] = [None] * len(items) # Placeholder
            
            for idx, item in enumerate(items):
                future = executor.submit(process_item, item, engine)
                future_to_group_idx[future] = (group, idx)
        
        # Collect results as they complete
        for future in concurrent.futures.as_completed(future_to_group_idx):
            group, idx = future_to_group_idx[future]
            try:
                result = future.result()
                output_data[group][idx] = result
            except Exception as e:
                print(f"[ERROR] Item processing failed for {group}[{idx}]: {e}")
                # Keep original item if failed? or processed_item with error?
                # For now, minimal handling
                output_data[group][idx] = {"error": str(e)}

    # Ensure output directory exists
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"Saved output to {output_path}")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input JSON file path")
    parser.add_argument("--output", required=True, help="Output JSON file path")
    parser.add_argument("--azure-api-base", type=str, default=ENDPOINT,
                       help="Azure API endpoint (e.g., 'https://your-resource.openai.azure.com/')")
    args = parser.parse_args()

    engine = AzureInferenceEngine(
        endpoint=args.azure_api_base,
        api_key_env_var="OPENAI_API_KEY",
        model_name="gpt-4.1",
        default_temperature=0.0
    )

    process_file(args.input, args.output, engine)

if __name__ == "__main__":
    main()

