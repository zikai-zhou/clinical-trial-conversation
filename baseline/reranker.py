import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict, Tuple

class TrialReranker:
    def __init__(self, model_name: str = "Qwen/Qwen3-Reranker-4B"):
        """
        Initialize the reranker with Qwen3-Reranker-4B model
        
        Args:
            model_name: HuggingFace model ID for Qwen reranker model
        """
        print(f"Loading model: {model_name}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load tokenizer with left padding
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left', trust_remote_code=True)
        
        # Load model - can enable flash_attention_2 for better performance
        if self.device == "cuda":
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16,
                    attn_implementation="flash_attention_2",
                    trust_remote_code=True
                ).cuda().eval()
            except (ValueError, ImportError):
                # Fallback if flash_attention_2 is not available
                print("  flash_attention_2 not available, using default attention")
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16,
                    trust_remote_code=True
                ).cuda().eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True
            ).eval()
        
        # Set up tokens for yes/no classification
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.max_length = 8192
        
        # Set up prefix and suffix tokens
        prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)
        
        # Task instruction for clinical trial matching
        self.task = "Given a patient description, determine if the clinical trial is relevant for this patient based on their condition, eligibility criteria, and treatment needs."
    
    def format_instruction(self, instruction: str, query: str, doc: str) -> str:
        """
        Format instruction, query, and document for the reranker
        
        Args:
            instruction: Task instruction
            query: Patient description (query)
            doc: Trial document
            
        Returns:
            Formatted string
        """
        if instruction is None:
            instruction = self.task
        output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(
            instruction=instruction,
            query=query,
            doc=doc
        )
        return output
    
    def format_trial_text(self, trial: Dict) -> str:
        """
        Format a trial JSON into a readable text for reranking
        
        Args:
            trial: Trial dictionary
            
        Returns:
            Formatted trial text
        """
        trial_text = f"""
Trial ID: {trial.get('NCTID', 'N/A')}
Title: {trial.get('brief_title', 'N/A')}
Phase: {trial.get('phase', 'N/A')}
Diseases: {', '.join(trial.get('diseases_list', []))}
Interventions/Drugs: {', '.join(trial.get('drugs_list', []))}
Enrollment: {trial.get('enrollment', 'N/A')}
Inclusion Criteria: {trial.get('inclusion_criteria', 'N/A')}
Exclusion Criteria: {trial.get('exclusion_criteria', 'N/A')}
Summary: {trial.get('brief_summary', 'N/A')}
"""
        return trial_text.strip()
    
    def process_inputs(self, pairs: List[str]):
        """
        Process input pairs with prefix and suffix tokens
        
        Args:
            pairs: List of formatted instruction strings
            
        Returns:
            Processed inputs ready for model
        """
        inputs = self.tokenizer(
            pairs, padding=False, truncation='longest_first',
            return_attention_mask=False,
            max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        )
        
        for i, ele in enumerate(inputs['input_ids']):
            inputs['input_ids'][i] = self.prefix_tokens + ele + self.suffix_tokens
        
        inputs = self.tokenizer.pad(inputs, padding=True, return_tensors="pt", max_length=self.max_length)
        
        for key in inputs:
            inputs[key] = inputs[key].to(self.model.device)
        
        return inputs
    
    def compute_logits(self, inputs, **kwargs):
        """
        Compute relevance scores using yes/no token logits
        
        Args:
            inputs: Processed model inputs
            
        Returns:
            List of relevance scores (0-1)
        """
        batch_scores = self.model(**inputs).logits[:, -1, :]
        true_vector = batch_scores[:, self.token_true_id]
        false_vector = batch_scores[:, self.token_false_id]
        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
        scores = batch_scores[:, 1].exp().tolist()
        return scores
    
    def rerank_trials(self, patient_description: str, trials: List[Dict], batch_size: int = 8) -> List[Tuple[Dict, float]]:
        """
        Rerank trials for a given patient using batch processing
        
        Args:
            patient_description: Patient description text
            trials: List of trial dictionaries
            batch_size: Number of trials to process in each batch
            
        Returns:
            List of (trial, score) tuples sorted by score (descending)
        """
        print(f"  Reranking {len(trials)} trials...")
        
        # Format all query-document pairs
        pairs = []
        for trial in trials:
            trial_text = self.format_trial_text(trial)
            formatted = self.format_instruction(self.task, patient_description, trial_text)
            pairs.append(formatted)
        
        # Process in batches
        all_scores = []
        for i in range(0, len(pairs), batch_size):
            batch_pairs = pairs[i:i + batch_size]
            inputs = self.process_inputs(batch_pairs)
            
            with torch.no_grad():
                batch_scores = self.compute_logits(inputs)
            
            all_scores.extend(batch_scores)
            print(f"    Processed batch {i // batch_size + 1}/{(len(pairs) + batch_size - 1) // batch_size}")
        
        # Combine trials with scores
        scored_trials = list(zip(trials, all_scores))
        
        # Sort by score descending
        scored_trials.sort(key=lambda x: x[1], reverse=True)
        
        return scored_trials
    
    def process_all_patients(self, data_path: str, output_path: str):
        """
        Process all patients and save reranked results
        
        Args:
            data_path: Path to retrieved_trials.json
            output_path: Path to save reranked results
        """
        print(f"Loading data from {data_path}")
        with open(data_path, 'r') as f:
            data = json.load(f)
        
        all_results = []
        
        for patient_idx, patient in enumerate(data):
            print(f"\nProcessing patient {patient_idx + 1}/{len(data)}: {patient['patient_id']}")
            
            patient_id = patient['patient_id']
            patient_description = patient['patient']
            
            # Collect trials with label 1 and 2
            relevant_trials = []
            relevant_trials.extend(patient.get('1', []))
            relevant_trials.extend(patient.get('2', []))
            
            print(f"  Found {len(relevant_trials)} relevant trials (label 1 or 2)")
            
            if len(relevant_trials) == 0:
                print(f"  Skipping patient {patient_id} - no relevant trials")
                continue
            
            # Rerank the trials
            reranked = self.rerank_trials(patient_description, relevant_trials)
            
            result = {
                'patient_id': patient_id,
                'patient_description': patient_description,
                'reranked_trials': [
                    {
                        'rank': i + 1,
                        'trial_id': trial['NCTID'],
                        'title': trial.get('brief_title', 'N/A'),
                        'relevance_score': float(score),
                        'trial_data': trial
                    }
                    for i, (trial, score) in enumerate(reranked)
                ]
            }
            
            all_results.append(result)
        
        # Save results
        print(f"\nSaving results to {output_path}")
        with open(output_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        print(f"Reranking completed! Processed {len(all_results)} patients.")
        return all_results


if __name__ == "__main__":
    # Initialize reranker with Qwen3-Reranker-4B
    reranker = TrialReranker(model_name="Qwen/Qwen3-Reranker-4B")
    
    # Process all patients
    reranker.process_all_patients(
        data_path="../data/sigir/retrieved_trials.json",
        output_path="../data/sigir/reranked_trials.json"
    )
