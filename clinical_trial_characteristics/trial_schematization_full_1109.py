from __future__ import annotations
from typing import Dict, Any, List, Callable, Tuple
import json
import re
import os
from pathlib import Path

from patient_preference.inference_engine import AzureInferenceEngine
from patient_preference.FastVectorEmbeddingConceptSearch import VectorEmbeddingConceptSearch
from tqdm import tqdm


# ============================================================================
# Load Prompts
# ============================================================================
def load_prompt(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()

LINKER_PROMPT = load_prompt("trial_characteristic_linker_prompt.txt")
VERIFIER_PROMPT = load_prompt("trial_characteristic_verifier_prompt.txt")
CLASSIFIER_PROMPT = load_prompt("trial_characteristic_classifier_prompt.txt")
ARBITER_PROMPT = load_prompt("trial_characteristic_arbiter_prompt.txt")
CODER_PROMPT = load_prompt("trial_characteristic_variable_coder_prompt.txt")
NER_PROMPT = load_prompt("medical_recog_prompt.txt")



# ============================================================================
# Helper Functions
# ============================================================================
def _raw_text(req: Any) -> str:
    """Return the criterion text regardless of wrapper schema."""
    if isinstance(req, str):
        return req
    if isinstance(req, dict):
        for k in ("text", "requirement", "requirement_text", "sentence"):
            if k in req and req[k]:
                return str(req[k])
    return json.dumps(req, ensure_ascii=False)


def _call_llm_with_retries(
    engine: Callable,
    prompt: str,
    max_attempts: int = 3,
    verbose: bool = True
) -> str:
    """Call LLM with retry logic."""
    for attempt in range(1, max_attempts + 1):
        try:
            response = engine(prompt)[0]
            return response
        except Exception as e:
            if verbose:
                print(f"[LLM] Attempt {attempt} failed: {e}")
            if attempt == max_attempts:
                raise
    return ""


def _parse_json_from_response(response: str) -> List[Dict[str, Any]]:
    """Extract and parse JSON array from LLM response."""
    first_bracket = response.find('[')
    last_bracket = response.rfind(']')
    if first_bracket != -1 and last_bracket != -1:
        json_str = response[first_bracket:last_bracket+1]
        return json.loads(json_str)
    raise ValueError("No JSON array found in response")


def make_key(text: str, start: int, end: int) -> Tuple[str, int, int]:
    """Create tuple key for entity mapping."""
    return (text, start, end)


def save_json(data: Any, filepath: str, verbose: bool = True):
    """Save data as JSON."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    if verbose:
        print(f"[SAVE] {filepath}")


def save_text(text: str, filepath: str, verbose: bool = True):
    """Save text file."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(text)
    if verbose:
        print(f"[SAVE] {filepath}")


# ============================================================================
# Stage 1: Entity Recognition (NER)
# ============================================================================
class LLMBasedMedicalEntityRecognizer:
    """Extract medical entities from clinical trial text."""
    
    def __init__(self, engine: Callable, prompt: str, max_attempts: int = 3, verbose: bool = True):
        self.engine = engine
        self.prompt_template = prompt
        self.max_attempts = max_attempts
        self.verbose = verbose
    
    def forward(self, text: str) -> List[Dict[str, Any]]:
        """Extract entities from text."""
        prompt = self.prompt_template.replace("#REQUIREMENT_TEXT#", text)
        
        # Call LLM
        response = _call_llm_with_retries(self.engine, prompt, self.max_attempts, self.verbose)
        
        # Parse response
        entities = self._parse_entities(response, text)
        
        if self.verbose:
            print(f"[NER] Extracted {len(entities)} entities")
        
        return entities, response
    
    def _parse_entities(self, response: str, original_text: str) -> List[Dict[str, Any]]:
        """Parse entity pairs from LLM response and attach offsets."""
        # Try to extract JSON
        try:
            pairs = _parse_json_from_response(response)
        except:
            # Fallback parsing logic (simplified)
            pairs = []
        
        # Attach offsets for each entity occurrence
        entities = []
        for pair in pairs:
            entity_name = pair.get("entity_name", "")
            exact_span = pair.get("exact_span", pair.get("extracted_span", ""))
            
            # Find all occurrences
            hits = [m.span() for m in re.finditer(re.escape(exact_span), original_text, flags=re.I)]
            
            for start, end in hits:
                entities.append({
                    "entity_name": entity_name,
                    "text": exact_span,
                    "start": start,
                    "end": end,
                    "all_offsets": [{"start": start, "end": end}]
                })
        
        return entities


# ============================================================================
# Stage 2: Linker
# ============================================================================
class LLMBasedLinker:
    """Link entities to SNOMED concepts."""
    
    def __init__(
        self,
        engine: Callable,
        vec_search: VectorEmbeddingConceptSearch,
        prompt: str,
        batch_size: int = 25,
        max_attempts: int = 3,
        verbose: bool = True
    ):
        self.engine = engine
        self.vec_search = vec_search
        self.prompt_template = prompt
        self.batch_size = batch_size
        self.max_attempts = max_attempts
        self.verbose = verbose
    
    def forward(
        self,
        entities: List[Dict[str, Any]],
        original_text: str
    ) -> Tuple[Dict[Tuple[str, int, int], Dict[str, Any]], str]:
        """Link entities to SNOMED concepts."""
        # Run vector search to get candidates
        entities_with_candidates = self._get_candidates(entities)
        
        # Build prompt with candidates
        candidates_dict = {}
        for i, ent in enumerate(entities_with_candidates, 1):
            formatted_candidates = []
            for cand in ent.get("candidates", []):
                formatted_candidates.append({
                    "conceptId": cand.get("conceptId", ""),
                    "preferred_term": cand.get("preferred_term", ""),
                    "fully_specified_name": cand.get("fully_specified_name", ""),
                    "top_type": cand.get("type", "")
                })
            
            candidates_dict[f"entity_{i}"] = {
                "text": ent["text"],
                "entity_name": ent["entity_name"],
                "offset": [ent["start"], ent["end"]],
                "candidates": formatted_candidates
            }
        
        candidates_json = json.dumps(candidates_dict, indent=2, ensure_ascii=False)
        prompt = self.prompt_template.replace("#CONTEXT#", original_text)
        prompt = prompt.replace("#CANDIDATES#", candidates_json)
        
        # Call LLM
        response = _call_llm_with_retries(self.engine, prompt, self.max_attempts, self.verbose)
        
        # Parse response
        concept_map = self._parse_linker_response(response, entities_with_candidates)
        
        if self.verbose:
            print(f"[LINKER] Linked {len(concept_map)} entities")
        
        return concept_map, response
    
    def _get_candidates(self, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Get SNOMED candidates using vector search."""
        # Use vector search to find candidates
        for ent in entities:
            # Mock candidates if vector search not available
            ent["candidates"] = []
        
        # If vector search is available, run it
        try:
            # Create a context dict for vector search
            ctx = {
                "current_requirement_index": 0,
                "requirements": [""],  # Not used in this flow
                "llm_surface_entities_by_req": {0: entities},
                "note_id": "temp"
            }
            ctx = self.vec_search(ctx)
            return ctx["llm_surface_entities_by_req"][0]
        except:
            return entities
    
    def _parse_linker_response(
        self, 
        response: str,
        entities_with_candidates: List[Dict[str, Any]]
    ) -> Dict[Tuple[str, int, int], Dict[str, Any]]:
        """Parse linker response into concept_map."""
        parsed_results = _parse_json_from_response(response)
        
        concept_map = {}
        for result in parsed_results:
            entity_key = list(result.keys())[0]
            entity_data = result[entity_key]
            
            extracted_span = entity_data.get("extracted_span", "")
            offset = entity_data.get("offset", [])
            concept = entity_data.get("concept")
            
            if concept and offset and len(offset) == 2:
                start, end = int(offset[0]), int(offset[1])
                key = make_key(extracted_span, start, end)
                
                concept_dict = {
                    "conceptId": concept.get("conceptId", ""),
                    "preferred_term": concept.get("preferred_term", ""),
                    "fully_specified_name": concept.get("fully_specified_name", ""),
                    "top_type": concept.get("top_type", ""),
                    "entity_name": entity_data.get("entity_name", ""),
                    # Add metadata fields that verifier might use
                    "synonyms": [],  # Can be populated from candidates if needed
                    "definition": ""  # Can be populated from candidates if needed
                }
                
                # Populate synonyms and definition from candidates if available
                # Find the matched concept in the original candidates list
                for ent in entities_with_candidates:
                    if ent["text"] == extracted_span and ent["start"] == start and ent["end"] == end:
                        # Look for the matching concept in candidates
                        for cand in ent["candidates"]:
                            if cand.get("conceptId") == concept.get("conceptId"):
                                # Populate synonyms if available (field is "all_terms" in VectorEmbeddingConceptSearch)
                                if "all_terms" in cand:
                                    concept_dict["synonyms"] = cand.get("all_terms", [])
                                # Populate definition if available
                                if "definition" in cand:
                                    concept_dict["definition"] = cand.get("definition", "")
                                break
                        break
                
                concept_map[key] = concept_dict
        
        return concept_map


# ============================================================================
# Stage 3: Verifier
# ============================================================================
class LLMBasedVerifier:
    """Verify entity-concept links."""
    
    def __init__(
        self,
        engine: Callable,
        prompt: str,
        batch_size: int = 20,
        max_attempts: int = 3,
        verbose: bool = True
    ):
        self.engine = engine
        self.prompt_template = prompt
        self.batch_size = batch_size
        self.max_attempts = max_attempts
        self.verbose = verbose
    
    def forward(
        self,
        concept_map: Dict[Tuple[str, int, int], Dict[str, Any]],
        original_text: str
    ) -> Tuple[Dict[Tuple[str, int, int], Dict[str, Any]], str]:
        """Verify concept links."""
        # Build pairs for verification
        pairs = []
        for (text, start, end), concept_dict in concept_map.items():
            pair = {
                "extracted_span": text,
                "entity_name": concept_dict.get("entity_name", ""),
                "offset": [start, end],
                "conceptId": concept_dict.get("conceptId", ""),
                "preferred_term": concept_dict.get("preferred_term", ""),
                "top_type": concept_dict.get("top_type", ""),
                "synonyms": concept_dict.get("synonyms", []),
                "definition": concept_dict.get("definition", "")
            }
            pairs.append(pair)
        
        pairs_json = json.dumps(pairs, indent=2, ensure_ascii=False)
        prompt = self.prompt_template.replace("#CONTEXT#", original_text)
        prompt = prompt.replace("#PAIRS#", pairs_json)
        
        # Call LLM
        # Save prompt for reference
        with open("tmp.txt", "w") as f:
            f.write(prompt)
        response = _call_llm_with_retries(self.engine, prompt, self.max_attempts, self.verbose)
        
        # Parse response
        verified_map = self._parse_verifier_response(response, concept_map)
        
        if self.verbose:
            print(f"[VERIFIER] Kept {len(verified_map)}/{len(concept_map)} entities")
        
        return verified_map, response
    
    def _parse_verifier_response(
        self,
        response: str,
        concept_map: Dict[Tuple[str, int, int], Dict[str, Any]]
    ) -> Dict[Tuple[str, int, int], Dict[str, Any]]:
        """Parse verifier response into verified_map."""
        parsed_results = _parse_json_from_response(response)
        
        verified_map = {}
        for result in parsed_results:
            if result.get("decision") == "KEEP":
                extracted_span = result.get("extracted_span", "")
                offset = result.get("offset", [])
                
                if offset and len(offset) == 2:
                    start, end = int(offset[0]), int(offset[1])
                    key = make_key(extracted_span, start, end)
                    
                    if key in concept_map:
                        verified_map[key] = concept_map[key]
        
        return verified_map


# ============================================================================
# Stage 4: Classifier
# ============================================================================
class LLMBasedClassifier:
    """Classify entity context roles."""
    
    def __init__(
        self,
        engine: Callable,
        prompt: str,
        max_attempts: int = 3,
        verbose: bool = True
    ):
        self.engine = engine
        self.prompt_template = prompt
        self.max_attempts = max_attempts
        self.verbose = verbose
    
    def forward(
        self,
        verified_map: Dict[Tuple[str, int, int], Dict[str, Any]],
        original_text: str
    ) -> Tuple[Dict[Tuple[str, int, int], Dict[str, Any]], str]:
        """Classify entity context roles."""
        # Build candidate objects
        candidate_objects = []
        for (text, start, end), concept_dict in verified_map.items():
            obj = {
                "extracted_span": text,
                "entity_name": concept_dict.get("entity_name", ""),
                "preferred_term": concept_dict.get("preferred_term", ""),
                "type": concept_dict.get("top_type", ""),
                "offset": [start, end]
            }
            candidate_objects.append(obj)
        
        objects_json = json.dumps(candidate_objects, indent=2, ensure_ascii=False)
        prompt = self.prompt_template.replace("#CONTEXT#", original_text)
        prompt = prompt.replace("#STRINGS#", objects_json)
        
        # Call LLM
        response = _call_llm_with_retries(self.engine, prompt, self.max_attempts, self.verbose)
        
        # Parse response
        classified_map = self._parse_classifier_response(response, verified_map)
        
        if self.verbose:
            print(f"[CLASSIFIER] Classified {len(classified_map)} entities")
        
        return classified_map, response
    
    def _parse_classifier_response(
        self,
        response: str,
        verified_map: Dict[Tuple[str, int, int], Dict[str, Any]]
    ) -> Dict[Tuple[str, int, int], Dict[str, Any]]:
        """Parse classifier response."""
        parsed_results = _parse_json_from_response(response)
        
        classified_map = {}
        for result in parsed_results:
            extracted_span = result.get("extracted_span", "")
            offset = result.get("offset", [])
            context_role = result.get("context_role", "other")
            
            if offset and len(offset) == 2:
                start, end = int(offset[0]), int(offset[1])
                key = make_key(extracted_span, start, end)
                
                if key in verified_map:
                    classified_map[key] = {
                        **verified_map[key],
                        "context_role": context_role
                    }
        
        return classified_map


# ============================================================================
# Stage 5: Arbiter (Rule Application + Variable Name Generation)
# ============================================================================
class LLMBasedArbiter:
    """Apply rules and generate variable names for entities."""
    
    def __init__(
        self,
        engine: Callable,
        prompt: str,
        max_attempts: int = 3,
        verbose: bool = True
    ):
        self.engine = engine
        self.prompt_template = prompt
        self.max_attempts = max_attempts
        self.verbose = verbose
    
    def forward(
        self,
        classified_map: Dict[Tuple[str, int, int], Dict[str, Any]],
        original_text: str
    ) -> Tuple[Dict[str, Dict[str, Any]], str]:
        """Apply rules and generate variable names."""
        # Filter out "other" and "eligibility" roles (as shown in notebook)
        filtered_objects = []
        for (text, start, end), concept_dict in classified_map.items():
            context_role = concept_dict.get("context_role", "other")
            if context_role not in ("other", "eligibility"):
                obj = {
                    "extracted_span": text,
                    "entity_name": concept_dict.get("entity_name", ""),
                    "preferred_term": concept_dict.get("preferred_term", ""),
                    "type": concept_dict.get("top_type", ""),
                    "offset": [start, end],
                    "context_role": context_role
                }
                filtered_objects.append(obj)
        
        if self.verbose:
            print(f"[ARBITER] Filtered to {len(filtered_objects)} entities (removed 'other' and 'eligibility')")
        
        if not filtered_objects:
            return {}, ""
        
        # Build prompt
        objects_json = json.dumps(filtered_objects, indent=2, ensure_ascii=False)
        prompt = self.prompt_template.replace("#CONTEXT#", original_text)
        prompt = prompt.replace("#STRINGS#", objects_json)
        
        # Call LLM
        response = _call_llm_with_retries(self.engine, prompt, self.max_attempts, self.verbose)
        
        # Parse response
        unique_variable_names = self._parse_arbiter_response(response, classified_map)
        
        if self.verbose:
            print(f"[ARBITER] Generated {len(unique_variable_names)} unique variable names")
        
        return unique_variable_names, response
    
    def _parse_arbiter_response(
        self,
        response: str,
        classified_map: Dict[Tuple[str, int, int], Dict[str, Any]]
    ) -> Dict[str, Dict[str, Any]]:
        """Parse arbiter response into unique variable names."""
        parsed_results = _parse_json_from_response(response)
        
        # Extract all variable names from KEEP decisions
        variable_names_map = {}
        for result in parsed_results:
            if result.get("keep") == "YES":
                variable_name = result.get("variable_name", "")
                if variable_name and variable_name != "N/A":
                    # Store unique variable names with their metadata
                    if variable_name not in variable_names_map:
                        extracted_span = result.get("extracted_span", "")
                        offset = result.get("offset", [])
                        conceptId = ""
                        fully_specified_name = ""
                        
                        if offset and len(offset) == 2:
                            start, end = int(offset[0]), int(offset[1])
                            key = make_key(extracted_span, start, end)
                            if key in classified_map:
                                conceptId = classified_map[key].get("conceptId", "")
                                fully_specified_name = classified_map[key].get("fully_specified_name", "")
                        
                        variable_names_map[variable_name] = {
                            "conceptId": conceptId,
                            "preferred_term": result.get("preferred_term", ""),
                            "fully_specified_name": fully_specified_name,
                            "context_role": result.get("context_role", ""),
                            "extracted_span": extracted_span,
                            "entity_name": result.get("entity_name", ""),
                            "type": result.get("type", ""),
                            "offset": offset
                        }
        
        return variable_names_map


# ============================================================================
# Stage 6: Variable Coder (Template Extraction)
# ============================================================================
class LLMBasedVariableCoder:
    """Extract template components from variable names."""
    
    def __init__(
        self,
        engine: Callable,
        prompt: str,
        max_attempts: int = 3,
        verbose: bool = True
    ):
        self.engine = engine
        self.prompt_template = prompt
        self.max_attempts = max_attempts
        self.verbose = verbose
    
    def forward(
        self,
        variable_names_map: Dict[str, Dict[str, Any]]
    ) -> Tuple[Dict[str, Dict[str, Any]], str]:
        """Extract template metadata from variable names."""
        if not variable_names_map:
            return {}, ""
        
        variables_list = []
        for var_name, var_data in variable_names_map.items():
            variables_list.append({
                "variable_name": var_name,
                "preferred_term": var_data.get("preferred_term", ""),
                "conceptId": var_data.get("conceptId", ""),
                "context_role": var_data.get("context_role", "")
            })
        
        variables_json = json.dumps(variables_list, indent=2, ensure_ascii=False)
        prompt = self.prompt_template.replace("#VARIABLES#", variables_json)
        
        response = _call_llm_with_retries(self.engine, prompt, self.max_attempts, self.verbose)
        
        coded_variables = self._parse_coder_response(response, variable_names_map)
        
        if self.verbose:
            print(f"[CODER] Extracted templates for {len(coded_variables)} variables")
        
        return coded_variables, response
    
    def _normalize_template_and_extract_entity(
        self,
        template: str,
        slot_values: Dict[str, Any]
    ) -> Tuple[str, str]:
        """
        Normalize template by replacing all entity placeholders with a single {entity_canonical_form},
        and extract the entity canonical form from slot_values.
        
        For templates with multiple entity placeholders (e.g., 
        trial_helps_alleviate_{side_effect_entity}_from_{cause_entity}_{timeframe}),
        we replace all entity placeholders with a single {entity_canonical_form} and concatenate values.
        
        Args:
            template: Template string with various entity placeholders
            slot_values: Dictionary mapping placeholder names to values
            
        Returns:
            Tuple of (normalized_template, entity_canonical_form)
        """
        if not template:
            return template, ""
        
        # Find all placeholders in the template
        placeholder_pattern = r'\{([^}]+)\}'
        placeholders = re.findall(placeholder_pattern, template)
        
        normalized_template = template
        entity_canonical_form = ""
        
        # Find entity placeholders (anything that's not timeframe or likelihood)
        entity_placeholders = [p for p in placeholders if p not in ("timeframe", "likelihood")]
        
        if entity_placeholders:
            # Extract entity values from slot_values
            entity_values = []
            for entity_ph in entity_placeholders:
                value = slot_values.get(entity_ph, "")
                if value:
                    entity_values.append(value)
            
            # Build entity_canonical_form by concatenating values
            if entity_values:
                if len(entity_values) > 1:
                    # For multiple entities, check template structure to determine separator
                    # Look for patterns like "_from_" or "_to_" in the template
                    if "}_from_{" in template or "_from_" in template:
                        entity_canonical_form = "_from_".join(entity_values)
                    elif "}_to_{" in template or "_to_" in template:
                        entity_canonical_form = "_to_".join(entity_values)
                    else:
                        # Default: join with underscore
                        entity_canonical_form = "_".join(entity_values)
                else:
                    entity_canonical_form = entity_values[0]
            
            # Replace all entity placeholders with {entity_canonical_form}
            for entity_ph in entity_placeholders:
                normalized_template = normalized_template.replace(f"{{{entity_ph}}}", "{entity_canonical_form}")
            
            # Clean up: if we have patterns like {entity_canonical_form}_from_{entity_canonical_form},
            # replace with a single {entity_canonical_form}
            # Handle common separators: _from_, _to_, and just consecutive placeholders
            normalized_template = re.sub(
                r'\{entity_canonical_form\}(?:_(?:from|to)_\{entity_canonical_form\})+',
                '{entity_canonical_form}',
                normalized_template
            )
            # Also handle consecutive placeholders without separators
            normalized_template = re.sub(
                r'\{entity_canonical_form\}_\{entity_canonical_form\}',
                '{entity_canonical_form}',
                normalized_template
            )
        
        return normalized_template, entity_canonical_form
    
    def _parse_coder_response(
        self,
        response: str,
        variable_names_map: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Dict[str, Any]]:
        """Parse coder response and merge with existing data."""
        parsed_results = _parse_json_from_response(response)
        
        coded_map = {}
        unmatched_vars = []
        expected_var_names = set(variable_names_map.keys())
        returned_var_names = []
        
        for result in parsed_results:
            var_name = result.get("variable_name", "")
            returned_var_names.append(var_name)
            if var_name in variable_names_map:
                template = result.get("template", "")
                slot_values = result.get("slot_values", {})
                
                # Normalize template and extract entity_canonical_form
                normalized_template, entity_canonical_form = self._normalize_template_and_extract_entity(
                    template, slot_values
                )
                
                # Build normalized slot_values with only timeframe, likelihood, and entity_canonical_form
                normalized_slot_values = {}
                if "timeframe" in slot_values:
                    normalized_slot_values["timeframe"] = slot_values["timeframe"]
                if "likelihood" in slot_values:
                    normalized_slot_values["likelihood"] = slot_values["likelihood"]
                if entity_canonical_form:
                    normalized_slot_values["entity_canonical_form"] = entity_canonical_form
                
                coded_map[var_name] = {
                    **variable_names_map[var_name],
                    "template": normalized_template,
                    "slot_values": normalized_slot_values,
                    "entity_canonical_form": entity_canonical_form,
                    "timeframe": result.get("timeframe", ""),
                    "likelihood": result.get("likelihood", "")
                }
            else:
                unmatched_vars.append(var_name)
        
        # Debug output
        if self.verbose:
            if unmatched_vars:
                print(f"[CODER] Warning: {len(unmatched_vars)} variable names from LLM response don't match input:")
                for v in unmatched_vars[:5]:  # Show first 5
                    print(f"  - LLM returned: '{v}'")
                if len(unmatched_vars) > 5:
                    print(f"  ... and {len(unmatched_vars) - 5} more")
                print(f"[CODER] Expected variable names (first 3): {list(expected_var_names)[:3]}")
                print(f"[CODER] Returned variable names (first 3): {returned_var_names[:3]}")
        
        return coded_map


# ============================================================================
# Main Pipeline
# ============================================================================
class TrialSchematizationPipeline:
    """Complete trial schematization pipeline."""
    
    def __init__(
        self,
        engine: Callable,
        vec_search: VectorEmbeddingConceptSearch = None,
        output_dir: str = "output/trial_schematization",
        verbose: bool = True
    ):
        self.engine = engine
        self.vec_search = vec_search
        self.output_dir = output_dir
        self.verbose = verbose
        
        # Initialize stages
        self.ner = LLMBasedMedicalEntityRecognizer(engine, NER_PROMPT, verbose=verbose)
        self.linker = LLMBasedLinker(engine, vec_search, LINKER_PROMPT, verbose=verbose)
        self.verifier = LLMBasedVerifier(engine, VERIFIER_PROMPT, verbose=verbose)
        self.classifier = LLMBasedClassifier(engine, CLASSIFIER_PROMPT, verbose=verbose)
        self.arbiter = LLMBasedArbiter(engine, ARBITER_PROMPT, verbose=verbose)
        self.coder = LLMBasedVariableCoder(engine, CODER_PROMPT, verbose=verbose)
    
    def forward(
        self,
        trial_json: str,
        trial_id: str = "trial",
        resume_from: str = None
    ) -> Dict[str, Any]:
        """
        Run complete pipeline.
        
        Args:
            trial_json: Trial data as JSON string
            trial_id: Trial identifier
            resume_from: Stage to resume from. Options: 'coder', 'arbiter', 'classifier', 'verifier', 'linker', None (start from beginning)
        """
        original_text = _raw_text(trial_json)
        output_subdir = os.path.join(self.output_dir, trial_id)
        # create the output directory if it doesn't exist
        os.makedirs(output_subdir, exist_ok=True)
        
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"Processing Trial: {trial_id}")
            if resume_from:
                print(f"Resuming from: {resume_from}")
            print(f"{'='*80}\n")
        
        # Stage 1: NER
        if resume_from in [None, 'ner']:
            if self.verbose:
                print("[STAGE 1] Entity Recognition")
            entities, ner_response = self.ner.forward(original_text)
            save_text(ner_response, f"{output_subdir}/01_ner_raw_response.txt", self.verbose)
            save_json({
                "original_text": original_text,
                "entities": entities
            }, f"{output_subdir}/01_ner_entities.json", self.verbose)
        else:
            if self.verbose:
                print("[STAGE 1] Loading from disk...")
            with open(f"{output_subdir}/01_ner_entities.json", "r", encoding="utf-8") as f:
                data = json.load(f)
                entities = data["entities"]
                original_text = data["original_text"]
        
        # Stage 2: Linker
        if resume_from in [None, 'ner', 'linker']:
            if self.verbose:
                print(f"\n[STAGE 2] Linking to SNOMED")
            concept_map, linker_response = self.linker.forward(entities, original_text)
            save_text(linker_response, f"{output_subdir}/02_linker_raw_response.txt", self.verbose)
            
            concept_map_json = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in concept_map.items()}
            save_json({
                "original_text": original_text,
                "concept_map": concept_map_json
            }, f"{output_subdir}/02_linker_concept_map.json", self.verbose)
        else:
            if self.verbose:
                print(f"\n[STAGE 2] Loading from disk...")
            with open(f"{output_subdir}/02_linker_concept_map.json", "r", encoding="utf-8") as f:
                data = json.load(f)
                original_text = data["original_text"]
                concept_map_json = data["concept_map"]
                # Convert back to tuple keys
                concept_map = {}
                for key_str, concept_dict in concept_map_json.items():
                    parts = key_str.split("|")
                    if len(parts) == 3:
                        text, start, end = parts[0], int(parts[1]), int(parts[2])
                        concept_map[make_key(text, start, end)] = concept_dict
        
        # Stage 3: Verifier
        if resume_from in [None, 'ner', 'linker', 'verifier']:
            if self.verbose:
                print(f"\n[STAGE 3] Verifying Links")
            verified_map, verifier_response = self.verifier.forward(concept_map, original_text)
            save_text(verifier_response, f"{output_subdir}/03_verifier_raw_response.txt", self.verbose)
            
            verified_map_json = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in verified_map.items()}
            save_json({
                "original_text": original_text,
                "verified_map": verified_map_json,
                "stats": {
                    "original_count": len(concept_map),
                    "kept_count": len(verified_map),
                    "rejected_count": len(concept_map) - len(verified_map)
                }
            }, f"{output_subdir}/03_verifier_verified_map.json", self.verbose)
        else:
            if self.verbose:
                print(f"\n[STAGE 3] Loading from disk...")
            with open(f"{output_subdir}/03_verifier_verified_map.json", "r", encoding="utf-8") as f:
                data = json.load(f)
                original_text = data["original_text"]
                verified_map_json = data["verified_map"]
                # Convert back to tuple keys
                verified_map = {}
                for key_str, concept_dict in verified_map_json.items():
                    parts = key_str.split("|")
                    if len(parts) == 3:
                        text, start, end = parts[0], int(parts[1]), int(parts[2])
                        verified_map[make_key(text, start, end)] = concept_dict
        
        # Stage 4: Classifier
        if resume_from in [None, 'ner', 'linker', 'verifier', 'classifier']:
            if self.verbose:
                print(f"\n[STAGE 4] Classifying Context Roles")
            classified_map, classifier_response = self.classifier.forward(verified_map, original_text)
            save_text(classifier_response, f"{output_subdir}/04_classifier_raw_response.txt", self.verbose)
            
            classified_map_json = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in classified_map.items()}
            save_json({
                "original_text": original_text,
                "classified_map": classified_map_json
            }, f"{output_subdir}/04_classifier_classified_map.json", self.verbose)
        else:
            if self.verbose:
                print(f"\n[STAGE 4] Loading from disk...")
            with open(f"{output_subdir}/04_classifier_classified_map.json", "r", encoding="utf-8") as f:
                data = json.load(f)
                original_text = data["original_text"]
                classified_map_json = data["classified_map"]
                # Convert back to tuple keys
                classified_map = {}
                for key_str, concept_dict in classified_map_json.items():
                    parts = key_str.split("|")
                    if len(parts) == 3:
                        text, start, end = parts[0], int(parts[1]), int(parts[2])
                        classified_map[make_key(text, start, end)] = concept_dict
        # Optional: filter out the items with context_role == "other" or "eligibility"
        # classified_map = {k: v for k, v in classified_map.items() if v["context_role"] not in ("other", "eligibility")}
        
        # Stage 5: Arbiter (Apply Rules + Generate Variable Names)
        if resume_from in [None, 'ner', 'linker', 'verifier', 'classifier', 'arbiter']:
            if self.verbose:
                print(f"\n[STAGE 5] Applying Rules & Generating Variable Names")
            unique_variable_names, arbiter_response = self.arbiter.forward(classified_map, original_text)
            save_text(arbiter_response, f"{output_subdir}/05_arbiter_raw_response.txt", self.verbose)
            
            save_json({
                "original_text": original_text,
                "unique_variable_names": unique_variable_names,
                "stats": {
                    "total_classified_entities": len(classified_map),
                    "unique_variables": len(unique_variable_names)
                }
            }, f"{output_subdir}/05_arbiter_variable_names.json", self.verbose)
        else:
            if self.verbose:
                print(f"\n[STAGE 5] Loading from disk...")
            with open(f"{output_subdir}/05_arbiter_variable_names.json", "r", encoding="utf-8") as f:
                data = json.load(f)
                unique_variable_names = data["unique_variable_names"]
                original_text = data["original_text"]
        
        # Stage 6: Variable Coder (Extract Template Components)
        if self.verbose:
            print(f"\n[STAGE 6] Extracting Template Components")
        coded_variables, coder_response = self.coder.forward(unique_variable_names)
        save_text(coder_response, f"{output_subdir}/06_coder_raw_response.txt", self.verbose)
        
        save_json({
            "original_text": original_text,
            "coded_variables": coded_variables,
            "stats": {
                "total_variables": len(coded_variables)
            }
        }, f"{output_subdir}/06_final_variable_names_with_templates.json", self.verbose)
        
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"Pipeline Complete: {len(coded_variables)} variables with templates")
            print(f"Output saved to: {output_subdir}")
            print(f"{'='*80}\n")
        
        return {
            "entities": entities,
            "concept_map": concept_map,
            "verified_map": verified_map,
            "classified_map": classified_map,
            "unique_variable_names": unique_variable_names,
            "coded_variables": coded_variables
        }
    
    # def run_entailment(self, trial_id: str) -> Dict[str, Any]:
    #     """
    #     Run entailment enrichment after schematization is complete.
    #     This calls the trial_entailment module to generate entailed variables
    #     and produce the final schematized output organized by family.
        
    #     Args:
    #         trial_id: Trial identifier
            
    #     Returns:
    #         Dictionary with entailment results
    #     """
    #     if self.verbose:
    #         print(f"\n{'='*80}")
    #         print(f"Running Entailment for Trial: {trial_id}")
    #         print(f"{'='*80}\n")
        
    #     # Import entailment module
    #     try:
    #         import trial_entailment_11_13 as entailment
    #     except ImportError:
    #         print("[ERROR] Could not import trial_entailment_11_13 module")
    #         return {}
        
    #     # Run entailment
    #     try:
    #         entailment.main(trial_id, self.output_dir)
            
    #         # Load schematized output
    #         schematized_path = Path(self.output_dir) / trial_id / "09_schematized_variables.json"
    #         if schematized_path.exists():
    #             with open(schematized_path, "r", encoding="utf-8") as f:
    #                 schematized_data = json.load(f)
                
    #             if self.verbose:
    #                 print(f"\n[ENTAILMENT] Schematized output by family:")
    #                 for family, vars in schematized_data.get("families", {}).items():
    #                     stats = schematized_data.get("stats", {}).get(family, {})
    #                     print(f"  {family}: {stats.get('total_variables', 0)} total "
    #                           f"({stats.get('original_variables', 0)} original + "
    #                           f"{stats.get('entailed_variables', 0)} entailed)")
                
    #             return schematized_data
    #         else:
    #             print("[WARN] Schematized output file not found")
    #             return {}
    #     except Exception as e:
    #         print(f"[ERROR] Entailment failed: {e}")
    #         import traceback
    #         traceback.print_exc()
    #         return {}


# ============================================================================
# Example Usage
# ============================================================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Rerank clinical trials using RankGPT with Azure OpenAI GPT-4.1")
    parser.add_argument("--azure-api-base", type=str, default="https://shreyas-agarwal-and-ziqi-shu-azure.openai.azure.com/openai/deployments/gpt-4.1",
                       help="Azure API endpoint (e.g., 'https://your-resource.openai.azure.com/')")
    
    args = parser.parse_args()
    # Initialize engine
    engine = AzureInferenceEngine(
        endpoint=args.azure_api_base,
        api_key_env_var="OPENAI_API_KEY",
        model_name="gpt-4.1",
        default_temperature=0.0,
        default_max_tokens=32768,
        per_attempt_read_timeout=60.0*3
    )
    
    # Initialize vector search (optional)
    try:
        vec_search = VectorEmbeddingConceptSearch(
            es_url=os.getenv("ES_URL", "http://localhost:9200"),
            index="snomed_vectors",
            top_k=5,
            score_cut=0.30,
            verbose=True
        )
    except:
        vec_search = None
        print("[WARN] Vector search not available, using without candidates")
    
    trialids=sorted(os.listdir("sigir-20141"), key=lambda x: int(x.split("_")[0].split("rank")[1]))

    for idx in tqdm(range(len(trialids))):
        print("IDX", idx)
        # Load trial
        # with open("sigir-20141/rank18_NCT00126516.json", "r") as f:
        #     trial = json.load(f)

        with open(f"sigir-20141/{trialids[idx]}", "r") as f:
            trial = json.load(f)

        # Run pipeline
        pipeline = TrialSchematizationPipeline(
            engine=engine,
            vec_search=vec_search,
            output_dir="output/trial_schematization_max_depth_all",
            verbose=True
        )
        
        # Run pipeline (set resume_from='coder' to skip to coder stage)
        results = pipeline.forward(
            json.dumps(trial),
            trial_id=trialids[idx].split("_")[1].split(".json")[0],
            resume_from=None  # Options: None, 'linker', 'verifier', 'classifier', 'arbiter', 'coder'
        )
        
        print("\n[FINAL] Coded Variables with Templates:")
        for var_name, data in list(results["coded_variables"].items())[:10]:
            print(f"  {var_name}")
            print(f"    Template: {data.get('template', 'N/A')}")
            print(f"    Entity: {data.get('entity_canonical_form', 'N/A')}")
            print(f"    Timeframe: {data.get('timeframe', 'N/A')}")
        
        # # Optional: Run entailment to generate ancestor variables and organize by family
        # print("\n[ENTAILMENT] Running entailment enrichment...")
        # schematized = pipeline.run_entailment("NCT00126516")
        
        # if schematized:
        #     print("\n[FINAL] Schematized Variables by Family:")
        #     for family, variables in schematized.get("families", {}).items():
        #         print(f"\n  {family.upper()}:")
        #         for var_name in list(variables.keys())[:3]:  # Show first 3
        #             var_data = variables[var_name]
        #             origin = "ORIGINAL" if var_data.get("is_original") else f"ENTAILED from {var_data.get('source_variable', 'N/A')}"
        #             print(f"    - {var_name} ({origin})")
        #         if len(variables) > 3:
        #             print(f"    ... and {len(variables) - 3} more")
