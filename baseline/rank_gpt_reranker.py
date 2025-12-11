import json
import sys
import os
from typing import List, Dict
from pathlib import Path

# Add RankGPT directory to path
sys.path.insert(0, str(Path(__file__).parent / "RankGPT"))
from rank_gpt import permutation_pipeline, sliding_windows, run_llm, create_permutation_instruction, receive_permutation
import copy


class RankGPTReranker:
    def __init__(self, api_key: str = None, azure_api_base: str = None, azure_api_version: str = "2023-05-15"):
        """
        Initialize the RankGPT reranker with Azure OpenAI GPT-4.1
        
        Args:
            api_key: Azure API key (or set AZURE_API_KEY environment variable)
            azure_api_base: Azure API endpoint (e.g., 'https://your-resource.openai.azure.com/') or set AZURE_API_BASE env var
            azure_api_version: Azure API version (default: '2023-05-15') or set AZURE_API_VERSION env var
        """
        # Fixed to Azure OpenAI GPT-4.1
        self.model_name = "azure/gpt-4.1"
        self.use_azure = True
        
        # Set Azure environment variables for LiteLLM
        if api_key:
            os.environ['AZURE_API_KEY'] = api_key
            self.api_key = api_key
        else:
            self.api_key = os.getenv("AZURE_API_KEY")
            if self.api_key is None:
                raise ValueError("Please provide api_key or set AZURE_API_KEY environment variable")
        
        if azure_api_base:
            os.environ['AZURE_API_BASE'] = azure_api_base
        else:
            azure_api_base = os.getenv('AZURE_API_BASE')
            if azure_api_base is None:
                raise ValueError("Please provide azure_api_base or set AZURE_API_BASE environment variable")
        
        if azure_api_version:
            os.environ['AZURE_API_VERSION'] = azure_api_version
        else:
            azure_api_version = os.getenv('AZURE_API_VERSION', '2023-05-15')
            os.environ['AZURE_API_VERSION'] = azure_api_version
        
        print(f"Initialized RankGPT reranker with Azure OpenAI GPT-4.1")
        print(f"  API Base: {os.getenv('AZURE_API_BASE')}")
        print(f"  API Version: {os.getenv('AZURE_API_VERSION')}")
    
    def _azure_permutation_pipeline(self, item, rank_start=0, rank_end=100):
        """
        Custom permutation pipeline for Azure OpenAI that ensures LiteLLM is used
        """
        # Force use of LiteLLM for Azure by using a model name that routes to LitellmClient
        # or by directly calling LiteLLM
        if self.use_azure:
            # Create instruction
            messages = create_permutation_instruction(item=item, rank_start=rank_start, rank_end=rank_end,
                                                      model_name=self.model_name)
            
            # Use LiteLLM directly for Azure
            from litellm import completion
            response = completion(
                model=self.model_name,
                messages=messages,
                temperature=0,
                api_key=self.api_key
            )
            permutation = response.choices[0].message.content
            
            # Apply permutation
            item = receive_permutation(item, permutation, rank_start=rank_start, rank_end=rank_end)
            return item
        else:
            # Use standard RankGPT pipeline
            return permutation_pipeline(item, rank_start, rank_end, 
                                       model_name=self.model_name, api_key=self.api_key)
    
    def _azure_sliding_windows(self, item, rank_start=0, rank_end=100, window_size=20, step=10):
        """
        Custom sliding windows for Azure OpenAI
        """
        item = copy.deepcopy(item)
        end_pos = rank_end
        start_pos = rank_end - window_size
        while start_pos >= rank_start:
            start_pos = max(start_pos, rank_start)
            item = self._azure_permutation_pipeline(item, start_pos, end_pos)
            end_pos = end_pos - step
            start_pos = start_pos - step
        return item
    
    def format_trial_content(self, trial: Dict) -> str:
        """
        Format a trial JSON into content string for RankGPT
        
        Args:
            trial: Trial dictionary
            
        Returns:
            Formatted trial content string
        """
        title = trial.get('brief_title', 'N/A')
        phase = trial.get('phase', 'N/A')
        diseases = ', '.join(trial.get('diseases_list', []))
        drugs = ', '.join(trial.get('drugs_list', []))
        enrollment = trial.get('enrollment', 'N/A')
        inclusion = trial.get('inclusion_criteria', 'N/A')
        exclusion = trial.get('exclusion_criteria', 'N/A')
        summary = trial.get('brief_summary', 'N/A')
        nctid = trial.get('NCTID', 'N/A')
        
        # Format as Title: ... Content: ... similar to RankGPT examples
        content = f"Title: {title} Content: "
        content_parts = []
        
        if phase and phase != 'N/A':
            content_parts.append(f"Phase: {phase}")
        if diseases:
            content_parts.append(f"Diseases: {diseases}")
        if drugs:
            content_parts.append(f"Interventions/Drugs: {drugs}")
        if enrollment and enrollment != 'N/A':
            content_parts.append(f"Enrollment: {enrollment}")
        if inclusion and inclusion != 'N/A':
            content_parts.append(f"Inclusion Criteria: {inclusion}")
        if exclusion and exclusion != 'N/A':
            content_parts.append(f"Exclusion Criteria: {exclusion}")
        if summary and summary != 'N/A':
            content_parts.append(f"Summary: {summary}")
        if nctid and nctid != 'N/A':
            content_parts.append(f"Trial ID: {nctid}")
        
        content += ' '.join(content_parts)
        
        # Clean up whitespace
        content = ' '.join(content.split())
        
        return content
    
    def rerank_trials(self, patient_description: str, trials: List[Dict], use_sliding_window: bool = False, 
                     window_size: int = 10, step: int = 5, auto_sliding_window: bool = True) -> List[Dict]:
        """
        Rerank trials for a given patient using RankGPT
        
        Args:
            patient_description: Patient description text
            trials: List of trial dictionaries
            use_sliding_window: Whether to use sliding window strategy (for large lists)
            window_size: Window size for sliding window (if use_sliding_window=True)
            step: Step size for sliding window (if use_sliding_window=True)
            auto_sliding_window: Automatically use sliding window if trials > window_size
            
        Returns:
            List of reranked trial dictionaries (with original trial data)
        """
        if len(trials) == 0:
            return []
        
        print(f"  Reranking {len(trials)} trials using RankGPT...")
        
        # Format trials as hits for RankGPT
        hits = []
        for idx, trial in enumerate(trials):
            content = self.format_trial_content(trial)
            hits.append({
                'content': content,
                'trial_data': trial,  # Store original trial data
                'original_index': idx  # Store original index as backup
            })
        
        # Create item in RankGPT format
        item = {
            'query': patient_description,
            'hits': hits
        }
        
        # Determine if we should use sliding window
        should_use_sliding = use_sliding_window or (auto_sliding_window and len(trials) > window_size)
        
        # Rerank using RankGPT
        try:
            if should_use_sliding and len(trials) > window_size:
                print(f"  Using sliding window (window_size={window_size}, step={step})")
                if self.use_azure:
                    reranked_item = self._azure_sliding_windows(
                        item=item,
                        rank_start=0,
                        rank_end=len(trials),
                        window_size=window_size,
                        step=step
                    )
                else:
                    reranked_item = sliding_windows(
                        item=item,
                        rank_start=0,
                        rank_end=len(trials),
                        window_size=window_size,
                        step=step,
                        model_name=self.model_name,
                        api_key=self.api_key
                    )
            else:
                print(f"  Using permutation pipeline for {len(trials)} trials")
                if self.use_azure:
                    reranked_item = self._azure_permutation_pipeline(
                        item=item,
                        rank_start=0,
                        rank_end=len(trials)
                    )
                else:
                    reranked_item = permutation_pipeline(
                        item=item,
                        rank_start=0,
                        rank_end=len(trials),
                        model_name=self.model_name,
                        api_key=self.api_key
                    )
            
            # Extract reranked trials with their original data
            reranked_trials = []
            for hit in reranked_item['hits']:
                # Get original trial data
                trial_data = hit.get('trial_data')
                if trial_data is None:
                    # Fallback: use original index if trial_data is lost
                    original_idx = hit.get('original_index', 0)
                    if original_idx < len(trials):
                        trial_data = trials[original_idx]
                    else:
                        print(f"  Warning: Could not recover trial data for hit")
                        continue
                reranked_trials.append(trial_data)
            
            return reranked_trials
            
        except Exception as e:
            print(f"  Error during reranking: {str(e)}")
            import traceback
            traceback.print_exc()
            # Return original order if reranking fails
            return trials
    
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
            
            # Rerank the trials (using default sliding window: window_size=10, step=5)
            reranked_trials = self.rerank_trials(
                patient_description,
                relevant_trials
            )
            
            # Create result structure
            result = {
                'patient_id': patient_id,
                'patient_description': patient_description,
                'reranked_trials': [
                    {
                        'rank': i + 1,
                        'trial_id': trial['NCTID'],
                        'title': trial.get('brief_title', 'N/A'),
                        'trial_data': trial
                    }
                    for i, trial in enumerate(reranked_trials)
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
    import argparse
    
    parser = argparse.ArgumentParser(description="Rerank clinical trials using RankGPT with Azure OpenAI GPT-4.1")
    parser.add_argument("--api-key", type=str, default='',
                       help="Azure API key (or set AZURE_API_KEY environment variable)")
    parser.add_argument("--azure-api-base", type=str, default="https://shreyas-agarwal-and-ziqi-shu-azure.openai.azure.com/openai/deployments/gpt-4.1",
                       help="Azure API endpoint (e.g., 'https://your-resource.openai.azure.com/') or set AZURE_API_BASE env var")
    parser.add_argument("--data-path", type=str, default="../data/sigir/retrieved_trials.json",
                       help="Path to retrieved_trials.json")
    parser.add_argument("--output-path", type=str, default="output/rank_gpt_reranked_trials.json",
                       help="Path to save reranked results")
    
    args = parser.parse_args()
    
    # Initialize reranker with Azure OpenAI GPT-4.1
    reranker = RankGPTReranker(
        api_key=args.api_key,
        azure_api_base=args.azure_api_base
    )
    
    # Process all patients
    reranker.process_all_patients(
        data_path=args.data_path,
        output_path=args.output_path
    )

