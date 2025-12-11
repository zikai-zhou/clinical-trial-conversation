"""
Batch Trial Linker Pipeline
Processes all trials in a folder through NER -> Vector Search -> Linker stages
with multithreading support and resume capability.
"""
from __future__ import annotations
from typing import Dict, Any, List, Callable, Tuple, Optional
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from datetime import datetime

from trial_conversation.psrc.inference_engine import AzureInferenceEngine
from trial_conversation.psrc.modules.EntityCanonicalizer.stages.VectorEmbeddingConceptSearch import VectorEmbeddingConceptSearch

# Import from existing pipeline
from trial_schematization_full_1109 import (
    LLMBasedMedicalEntityRecognizer,
    NER_PROMPT,
    LINKER_PROMPT,
    _raw_text,
    _call_llm_with_retries,
    _parse_json_from_response,
    make_key,
    save_json,
    save_text
)


# ============================================================================
# Decomposed Linker Components
# ============================================================================
class DecomposedLinker:
    """Linker split into vector search and LLM call stages."""
    
    def __init__(
        self,
        engine: Callable,
        vec_search: VectorEmbeddingConceptSearch,
        prompt: str,
        max_attempts: int = 3,
        verbose: bool = False
    ):
        self.engine = engine
        self.vec_search = vec_search
        self.prompt_template = prompt
        self.max_attempts = max_attempts
        self.verbose = verbose
    
    def get_candidates(self, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Stage 2a: Get SNOMED candidates using vector search."""
        if not entities:
            return []
        
        # Initialize candidates
        for ent in entities:
            ent["candidates"] = []
        
        if self.vec_search is None:
            return entities
        
        try:
            # Create a context dict for vector search
            ctx = {
                "current_requirement_index": 0,
                "requirements": [""],
                "llm_surface_entities_by_req": {0: entities},
                "note_id": "temp"
            }
            ctx = self.vec_search(ctx)
            return ctx["llm_surface_entities_by_req"][0]
        except Exception as e:
            if self.verbose:
                print(f"[VECTOR_SEARCH] Error: {e}")
            return entities
    
    def link_with_candidates(
        self,
        entities_with_candidates: List[Dict[str, Any]],
        original_text: str
    ) -> Tuple[Dict[Tuple[str, int, int], Dict[str, Any]], str]:
        """Stage 2b: Link entities to SNOMED using LLM."""
        if not entities_with_candidates:
            return {}, ""
        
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
    
    def _parse_linker_response(
        self, 
        response: str,
        entities_with_candidates: List[Dict[str, Any]]
    ) -> Dict[Tuple[str, int, int], Dict[str, Any]]:
        """Parse linker response into concept_map."""
        try:
            parsed_results = _parse_json_from_response(response)
        except Exception as e:
            print(f"[LINKER] Failed to parse response: {e}")
            return {}
        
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
                    "synonyms": [],
                    "definition": ""
                }
                
                # Populate synonyms and definition from candidates
                for ent in entities_with_candidates:
                    if ent["text"] == extracted_span and ent["start"] == start and ent["end"] == end:
                        for cand in ent["candidates"]:
                            if cand.get("conceptId") == concept.get("conceptId"):
                                if "all_terms" in cand:
                                    concept_dict["synonyms"] = cand.get("all_terms", [])
                                if "definition" in cand:
                                    concept_dict["definition"] = cand.get("definition", "")
                                break
                        break
                
                concept_map[key] = concept_dict
        
        return concept_map


# ============================================================================
# Batch Processing Pipeline
# ============================================================================
class BatchTrialLinkerPipeline:
    """Process multiple trials through NER -> Vector Search -> Linker."""
    
    def __init__(
        self,
        engine: Callable,
        vec_search: VectorEmbeddingConceptSearch,
        input_dir: str,
        output_dir: str,
        verbose: bool = True
    ):
        self.engine = engine
        self.vec_search = vec_search
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.verbose = verbose
        
        # Initialize components
        self.ner = LLMBasedMedicalEntityRecognizer(engine, NER_PROMPT, verbose=False)
        self.linker = DecomposedLinker(engine, vec_search, LINKER_PROMPT, verbose=False)
        
        # Thread lock for printing
        self.print_lock = threading.Lock()
    
    def _safe_print(self, msg: str):
        """Thread-safe printing."""
        if self.verbose:
            with self.print_lock:
                print(msg)
    
    def _get_trial_id(self, filepath: str) -> str:
        """Extract trial ID from filename."""
        filename = Path(filepath).stem
        # Extract NCT ID from filename like "rank18_NCT00126516"
        parts = filename.split("_")
        if len(parts) >= 2:
            return parts[1]  # NCT00126516
        return filename
    
    def _get_trial_output_dir(self, trial_id: str) -> str:
        """Get output directory for a trial."""
        return os.path.join(self.output_dir, trial_id)
    
    def _should_skip_stage(self, trial_id: str, stage: str) -> bool:
        """Check if stage output already exists."""
        output_dir = self._get_trial_output_dir(trial_id)
        
        if stage == "ner":
            return os.path.exists(os.path.join(output_dir, "01_ner_entities.json"))
        elif stage == "vector_search":
            return os.path.exists(os.path.join(output_dir, "02a_entities_with_candidates.json"))
        elif stage == "linker":
            return os.path.exists(os.path.join(output_dir, "02b_linker_concept_map.json"))
        
        return False
    
    def _load_trial_json(self, filepath: str) -> Tuple[str, str]:
        """Load trial JSON and extract text."""
        with open(filepath, "r", encoding="utf-8") as f:
            trial = json.load(f)
        
        original_text = _raw_text(trial)
        return original_text, json.dumps(trial, ensure_ascii=False)
    
    # ========================================================================
    # Stage 1: NER (Parallel)
    # ========================================================================
    def _process_ner_single(self, filepath: str) -> Tuple[str, bool, Optional[List[Dict[str, Any]]], Optional[str]]:
        """Process NER for a single trial."""
        trial_id = self._get_trial_id(filepath)
        output_dir = self._get_trial_output_dir(trial_id)
        
        # Check if already done
        if self._should_skip_stage(trial_id, "ner"):
            self._safe_print(f"[NER] {trial_id}: Skipping (already exists)")
            return trial_id, True, None, None
        
        try:
            # Load trial
            original_text, _ = self._load_trial_json(filepath)
            
            # Run NER
            self._safe_print(f"[NER] {trial_id}: Processing...")
            entities, ner_response = self.ner.forward(original_text)
            
            # Save results
            save_text(ner_response, f"{output_dir}/01_ner_raw_response.txt", verbose=False)
            save_json({
                "original_text": original_text,
                "entities": entities
            }, f"{output_dir}/01_ner_entities.json", verbose=False)
            
            self._safe_print(f"[NER] {trial_id}: ✓ Extracted {len(entities)} entities")
            return trial_id, True, entities, original_text
        
        except Exception as e:
            self._safe_print(f"[NER] {trial_id}: ✗ Error: {e}")
            return trial_id, False, None, None
    
    def run_ner_stage(self, trial_files: List[str], max_workers: int = 5) -> Dict[str, bool]:
        """Run NER stage for all trials in parallel."""
        self._safe_print(f"\n{'='*80}")
        self._safe_print(f"STAGE 1: Entity Recognition (NER)")
        self._safe_print(f"Processing {len(trial_files)} trials with {max_workers} workers")
        self._safe_print(f"{'='*80}\n")
        
        results = {}
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self._process_ner_single, f): f for f in trial_files}
            
            for future in as_completed(futures):
                trial_id, success, _, _ = future.result()
                results[trial_id] = success
        
        success_count = sum(1 for s in results.values() if s)
        self._safe_print(f"\n[NER] Completed: {success_count}/{len(trial_files)} successful\n")
        
        return results
    
    # ========================================================================
    # Stage 2: Vector Search (Sequential)
    # ========================================================================
    def _process_vector_search_single(self, trial_id: str) -> Tuple[str, bool]:
        """Process vector search for a single trial."""
        output_dir = self._get_trial_output_dir(trial_id)
        
        # Check if already done
        if self._should_skip_stage(trial_id, "vector_search"):
            self._safe_print(f"[VEC_SEARCH] {trial_id}: Skipping (already exists)")
            return trial_id, True
        
        try:
            # Load NER results
            ner_file = os.path.join(output_dir, "01_ner_entities.json")
            if not os.path.exists(ner_file):
                self._safe_print(f"[VEC_SEARCH] {trial_id}: ✗ NER results not found")
                return trial_id, False
            
            with open(ner_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                entities = data["entities"]
                original_text = data["original_text"]
            
            # Run vector search
            self._safe_print(f"[VEC_SEARCH] {trial_id}: Processing {len(entities)} entities...")
            entities_with_candidates = self.linker.get_candidates(entities)
            
            # Save results
            save_json({
                "original_text": original_text,
                "entities_with_candidates": entities_with_candidates
            }, f"{output_dir}/02a_entities_with_candidates.json", verbose=False)
            
            candidate_counts = [len(e.get("candidates", [])) for e in entities_with_candidates]
            avg_candidates = sum(candidate_counts) / len(candidate_counts) if candidate_counts else 0
            self._safe_print(f"[VEC_SEARCH] {trial_id}: ✓ Avg {avg_candidates:.1f} candidates/entity")
            
            return trial_id, True
        
        except Exception as e:
            self._safe_print(f"[VEC_SEARCH] {trial_id}: ✗ Error: {e}")
            return trial_id, False
    
    def run_vector_search_stage(self, trial_ids: List[str]) -> Dict[str, bool]:
        """Run vector search stage sequentially."""
        self._safe_print(f"\n{'='*80}")
        self._safe_print(f"STAGE 2: Vector Search (Sequential)")
        self._safe_print(f"Processing {len(trial_ids)} trials")
        self._safe_print(f"{'='*80}\n")
        
        results = {}
        
        for trial_id in trial_ids:
            trial_id_result, success = self._process_vector_search_single(trial_id)
            results[trial_id_result] = success
        
        success_count = sum(1 for s in results.values() if s)
        self._safe_print(f"\n[VEC_SEARCH] Completed: {success_count}/{len(trial_ids)} successful\n")
        
        return results
    
    # ========================================================================
    # Stage 3: Linker LLM (Parallel)
    # ========================================================================
    def _process_linker_single(self, trial_id: str) -> Tuple[str, bool]:
        """Process linker for a single trial."""
        output_dir = self._get_trial_output_dir(trial_id)
        
        # Check if already done
        if self._should_skip_stage(trial_id, "linker"):
            self._safe_print(f"[LINKER] {trial_id}: Skipping (already exists)")
            return trial_id, True
        
        try:
            # Load vector search results
            vec_file = os.path.join(output_dir, "02a_entities_with_candidates.json")
            if not os.path.exists(vec_file):
                self._safe_print(f"[LINKER] {trial_id}: ✗ Vector search results not found")
                return trial_id, False
            
            with open(vec_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                entities_with_candidates = data["entities_with_candidates"]
                original_text = data["original_text"]
            
            # Run linker
            self._safe_print(f"[LINKER] {trial_id}: Processing...")
            concept_map, linker_response = self.linker.link_with_candidates(
                entities_with_candidates, original_text
            )
            
            # Save results
            save_text(linker_response, f"{output_dir}/02b_linker_raw_response.txt", verbose=False)
            
            concept_map_json = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in concept_map.items()}
            save_json({
                "original_text": original_text,
                "concept_map": concept_map_json
            }, f"{output_dir}/02b_linker_concept_map.json", verbose=False)
            
            self._safe_print(f"[LINKER] {trial_id}: ✓ Linked {len(concept_map)} entities")
            return trial_id, True
        
        except Exception as e:
            self._safe_print(f"[LINKER] {trial_id}: ✗ Error: {e}")
            import traceback
            self._safe_print(f"[LINKER] {trial_id}: {traceback.format_exc()}")
            return trial_id, False
    
    def run_linker_stage(self, trial_ids: List[str], max_workers: int = 5) -> Dict[str, bool]:
        """Run linker stage for all trials in parallel."""
        self._safe_print(f"\n{'='*80}")
        self._safe_print(f"STAGE 3: Linker LLM (Parallel)")
        self._safe_print(f"Processing {len(trial_ids)} trials with {max_workers} workers")
        self._safe_print(f"{'='*80}\n")
        
        results = {}
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self._process_linker_single, tid): tid for tid in trial_ids}
            
            for future in as_completed(futures):
                trial_id, success = future.result()
                results[trial_id] = success
        
        success_count = sum(1 for s in results.values() if s)
        self._safe_print(f"\n[LINKER] Completed: {success_count}/{len(trial_ids)} successful\n")
        
        return results
    
    # ========================================================================
    # Main Pipeline
    # ========================================================================
    def process_all(
        self,
        max_ner_workers: int = 5,
        max_linker_workers: int = 5,
        resume_from: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process all trials through the pipeline.
        
        Args:
            max_ner_workers: Number of parallel workers for NER
            max_linker_workers: Number of parallel workers for Linker
            resume_from: Stage to resume from ('vector_search', 'linker', or None)
        """
        start_time = datetime.now()
        
        # Get all trial files
        trial_files = sorted(Path(self.input_dir).glob("*.json"))
        trial_files = [str(f) for f in trial_files]
        
        if not trial_files:
            print(f"No trial files found in {self.input_dir}")
            return {}
        
        self._safe_print(f"\n{'='*80}")
        self._safe_print(f"Batch Trial Linker Pipeline")
        self._safe_print(f"Input: {self.input_dir}")
        self._safe_print(f"Output: {self.output_dir}")
        self._safe_print(f"Trials: {len(trial_files)}")
        if resume_from:
            self._safe_print(f"Resume from: {resume_from}")
        self._safe_print(f"{'='*80}\n")
        
        results = {
            "ner": {},
            "vector_search": {},
            "linker": {}
        }
        
        # Stage 1: NER
        if resume_from is None:
            results["ner"] = self.run_ner_stage(trial_files, max_ner_workers)
        else:
            self._safe_print(f"[SKIP] Stage 1: NER (resuming from {resume_from})")
        
        # Get trial IDs for subsequent stages
        trial_ids = [self._get_trial_id(f) for f in trial_files]
        
        # Stage 2: Vector Search
        if resume_from in [None, "vector_search"]:
            results["vector_search"] = self.run_vector_search_stage(trial_ids)
        else:
            self._safe_print(f"[SKIP] Stage 2: Vector Search (resuming from {resume_from})")
        
        # Stage 3: Linker
        if resume_from in [None, "vector_search", "linker"]:
            results["linker"] = self.run_linker_stage(trial_ids, max_linker_workers)
        
        # Summary
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        self._safe_print(f"\n{'='*80}")
        self._safe_print(f"Pipeline Complete")
        self._safe_print(f"Duration: {duration:.1f}s ({duration/60:.1f} min)")
        self._safe_print(f"{'='*80}\n")
        
        return results


# ============================================================================
# Main Entry Point
# ============================================================================
if __name__ == "__main__":
    import sys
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
        default_max_tokens=32768
    )
    
    # Initialize vector search
    try:
        es_url = os.getenv("ES_URL", "http://localhost:9200")
        print("[INFO] Initializing vector search...")
        print(f"[INFO] ES_URL: {es_url}")
        
        # Quick ES connection test
        print("[INFO] Testing Elasticsearch connection...")
        import requests
        try:
            response = requests.get(es_url, timeout=5)
            print(f"[INFO] ✓ Elasticsearch is reachable (status: {response.status_code})")
        except requests.exceptions.Timeout:
            print("[WARN] Elasticsearch connection timed out (5s)")
        except requests.exceptions.ConnectionError:
            print("[WARN] Cannot connect to Elasticsearch - is it running?")
        except Exception as conn_e:
            print(f"[WARN] ES connection test failed: {conn_e}")
        
        print("[INFO] Loading VectorEmbeddingConceptSearch (this may take a minute)...")
        vec_search = VectorEmbeddingConceptSearch(
            es_url=es_url,
            index="snomed_vectors",
            top_k=5,
            score_cut=0.30,
            umls_api_key=os.getenv("UMLS_API_KEY"),  # Read from environment variable
            verbose=True  # Enable verbose for debugging
        )
        print("[INFO] ✓ Vector search initialized successfully")
    except Exception as e:
        print(f"[ERROR] Failed to initialize vector search: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Create pipeline
    pipeline = BatchTrialLinkerPipeline(
        engine=engine,
        vec_search=vec_search,
        input_dir="sigir-20141",
        # input_dir="try",
        output_dir="output/sigir-20141",
        # output_dir="output/try",
        verbose=True
    )
    
    # Run pipeline
    # Options for resume_from: None, 'vector_search', 'linker'
    results = pipeline.process_all(
        max_ner_workers=20,
        max_linker_workers=20,
        resume_from=None  # Set to 'vector_search' or 'linker' to resume
    )
    
    print("\n[FINAL] Results Summary:")
    for stage, stage_results in results.items():
        if stage_results:
            success = sum(1 for s in stage_results.values() if s)
            total = len(stage_results)
            print(f"  {stage}: {success}/{total} successful")

