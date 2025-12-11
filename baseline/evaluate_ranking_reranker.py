import json
import math
import csv
from pathlib import Path
from typing import Dict, List, Any, Tuple
import numpy as np
from scipy import stats

def load_ground_truth(gt_path: str) -> Dict[str, float]:
    """
    Loads ground truth file.
    Expected format: List of [trial_id, score, explanation_dict]
    Returns: Dict[trial_id, score]
    """
    with open(gt_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    scores = {}
    for item in data:
        # GT file format is list of dicts with "trial_id" key, OR list of lists [id, score, ...]
        if isinstance(item, dict):
            trial_id = item.get("trial_id")
            score = float(item.get("score", 0.0))
            if trial_id:
                scores[trial_id] = score
        elif isinstance(item, list) and len(item) >= 2:
            trial_id = item[0]
            score = float(item[1])
            scores[trial_id] = score
            
    return scores

def load_reranker_output(output_path: str) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """
    Loads reranker output (Qwen reranker).
    Expected format: { persona_id: { query_variant: { doc_variant: [ {rank, trial_id, score}, ... ] } } }
    Returns: The raw nested dictionary structure
    """
    with open(output_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_ranking_from_scores(scores: Dict[str, float]) -> List[str]:
    """
    Converts a map of trial_id->score into a ranked list of trial_ids (highest score first).
    """
    # Sort by score descending
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [item[0] for item in sorted_items]

def compute_ndcg(predicted_order: List[str], truth_scores: Dict[str, float], k: int = None) -> float:
    """
    Computes Normalized Discounted Cumulative Gain at k (NDCG@k).
    predicted_order: List of trial_ids in the order predicted by the model.
    truth_scores: Map of trial_id -> relevance score (ground truth).
    k: Number of top items to consider. If None, use all items.
    """
    def dcg(relevances: List[float]) -> float:
        return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances))

    # If k is None, use all items
    if k is None:
        k = len(predicted_order)
    
    # Get relevance scores for the predicted order (up to k)
    predicted_relevances = [truth_scores.get(tid, 0.0) for tid in predicted_order[:k]]
    
    # Get ideal relevance scores (top k scores from ground truth)
    ideal_relevances = sorted(truth_scores.values(), reverse=True)[:k]
    
    actual_dcg = dcg(predicted_relevances)
    ideal_dcg = dcg(ideal_relevances)
    
    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg

def compute_correlations(predicted_order: List[str], truth_scores: Dict[str, float]) -> Dict[str, float]:
    """
    Computes Kendall's Tau and Spearman's Rho between predicted rank and ground truth rank.
    Returns a dict with correlation coefficients and p-values.
    """
    # Filter to common items (intersection of predicted and truth)
    common_ids = [tid for tid in predicted_order if tid in truth_scores]
    
    if len(common_ids) < 2:
        return {
            "kendall_tau": 0.0, "kendall_p": 1.0,
            "spearman_rho": 0.0, "spearman_p": 1.0
        }

    # Ground truth rank (1-based) based on score
    sorted_gt_ids = get_ranking_from_scores(truth_scores)
    gt_rank_map = {tid: i+1 for i, tid in enumerate(sorted_gt_ids)}
    
    # Predicted ranks
    pred_rank_map = {tid: i+1 for i, tid in enumerate(predicted_order)}
    
    # Arrays for correlation
    x = [pred_rank_map[tid] for tid in common_ids]
    y = [gt_rank_map[tid] for tid in common_ids]
    
    tau, tau_p = stats.kendalltau(x, y)
    rho, rho_p = stats.spearmanr(x, y)
    
    return {
        "kendall_tau": tau,
        "kendall_p": tau_p,
        "spearman_rho": rho,
        "spearman_p": rho_p
    }

def main():
    # Use the script's directory as base (works whether run from baseline/ or parent/)
    base_dir = Path(__file__).parent
    output_dir = base_dir / "output"
    gt_dir = base_dir / "gt"
    
    # Map persona names in output filenames to GT filenames
    # Output file: qwen_reranker_results_{persona}.json
    # GT file: {persona}.json (not gt_{persona}.json)
    
    personas = [
        "diagnostic_clarity_seeker",
        "holistic_integrative",
        "prevention_maximizer",
        "qol_optimizer",
        "safety_first_conservative"
    ]
    
    summary = []
    
    print(f"{'Persona':<30} | {'Query Variant':<50} | {'NDCG@10':<8} | {'NDCG@20':<8} | {'NDCG@40':<8} | {'NDCG@80':<8} | {'NDCG@all':<8} | {'Tau':<8} | {'Rho':<8}")
    print("-" * 180)
    
    for persona in personas:
        gt_path = gt_dir / f"{persona}.json"
        output_path = output_dir / f"qwen_reranker_results_{persona}.json"
        
        if not gt_path.exists() or not output_path.exists():
            print(f"Skipping {persona} - Missing file(s)")
            continue
            
        truth_scores = load_ground_truth(str(gt_path))
        rank_data = load_reranker_output(str(output_path))
        
        # Iterate through the structure: persona -> query_variant -> doc_variant
        if persona not in rank_data:
            print(f"Warning: Persona {persona} key not found in its own output file.")
            continue
            
        persona_data = rank_data[persona]
        
        for query_var, doc_data in persona_data.items():
            # We are mainly interested in "original_text" doc variant based on previous context,
            # but let's iterate whatever is there.
            for doc_var, ranked_list in doc_data.items():
                if doc_var != "original_text": 
                    continue # Focusing on original_text for now as requested/implied
                
                predicted_ids = [item['trial_id'] for item in ranked_list]
                
                # Debug: Print samples if metrics are zero
                common = [t for t in predicted_ids if t in truth_scores]
                if not common and len(predicted_ids) > 0:
                    print(f"\nDEBUG: ID Mismatch for {persona}")
                    print(f"  Sample Predicted IDs: {predicted_ids[:3]}")
                    print(f"  Sample Truth IDs:     {list(truth_scores.keys())[:3]}")
                
                metrics = compute_correlations(predicted_ids, truth_scores)
                ndcg_10 = compute_ndcg(predicted_ids, truth_scores, k=10)
                ndcg_20 = compute_ndcg(predicted_ids, truth_scores, k=20)
                ndcg_40 = compute_ndcg(predicted_ids, truth_scores, k=40)
                ndcg_80 = compute_ndcg(predicted_ids, truth_scores, k=80)
                ndcg_all = compute_ndcg(predicted_ids, truth_scores, k=None)
                
                print(f"{persona:<30} | {query_var:<50} | {ndcg_10:.4f}   | {ndcg_20:.4f}   | {ndcg_40:.4f}   | {ndcg_80:.4f}   | {ndcg_all:.4f}    | {metrics['kendall_tau']:.4f} | {metrics['spearman_rho']:.4f}")
                
                summary.append({
                    "persona": persona,
                    "query": query_var,
                    "ndcg_10": ndcg_10,
                    "ndcg_20": ndcg_20,
                    "ndcg_40": ndcg_40,
                    "ndcg_80": ndcg_80,
                    "ndcg_all": ndcg_all,
                    "tau": metrics['kendall_tau'],
                    "tau_p": metrics['kendall_p'],
                    "rho": metrics['spearman_rho'],
                    "rho_p": metrics['spearman_p']
                })
    
    # Evaluate description only ranking against each persona's ground truth
    desc_only_path = output_dir / "qwen_reranker_results_description_only.json"
    if desc_only_path.exists():
        print("\n" + "-" * 180)
        print("Evaluating description only ranking against persona ground truths:")
        print("-" * 180)
        
        desc_only_data = load_reranker_output(str(desc_only_path))
        
        # The description_only file has a persona key (diagnostic_clarity_seeker) but we evaluate against all personas
        # Find the first persona key to get the structure
        if desc_only_data:
            first_persona_key = list(desc_only_data.keys())[0]
            desc_only_rankings = desc_only_data[first_persona_key]
            
            # Evaluate against each persona's ground truth
            for persona in personas:
                gt_path = gt_dir / f"{persona}.json"
                
                if not gt_path.exists():
                    print(f"Skipping {persona} - Missing GT file")
                    continue
                
                truth_scores = load_ground_truth(str(gt_path))
                
                # Evaluate each query variant in the description_only file
                for query_var, doc_data in desc_only_rankings.items():
                    # Evaluate original_text document variant
                    doc_var = "original_text"
                    if doc_var not in doc_data:
                        continue
                    
                    ranked_list = doc_data[doc_var]
                    predicted_ids = [item['trial_id'] for item in ranked_list]
                    
                    metrics = compute_correlations(predicted_ids, truth_scores)
                    ndcg_10 = compute_ndcg(predicted_ids, truth_scores, k=10)
                    ndcg_20 = compute_ndcg(predicted_ids, truth_scores, k=20)
                    ndcg_40 = compute_ndcg(predicted_ids, truth_scores, k=40)
                    ndcg_80 = compute_ndcg(predicted_ids, truth_scores, k=80)
                    ndcg_all = compute_ndcg(predicted_ids, truth_scores, k=None)
                    
                    # Simplified label - just "description_only" since ranking doesn't vary by persona
                    query_label = "description_only"
                    print(f"{persona:<30} | {query_label:<50} | {ndcg_10:.4f}   | {ndcg_20:.4f}   | {ndcg_40:.4f}   | {ndcg_80:.4f}   | {ndcg_all:.4f}    | {metrics['kendall_tau']:.4f} | {metrics['spearman_rho']:.4f}")
                    
                    summary.append({
                        "persona": persona,
                        "query": query_label,
                        "ndcg_10": ndcg_10,
                        "ndcg_20": ndcg_20,
                        "ndcg_40": ndcg_40,
                        "ndcg_80": ndcg_80,
                        "ndcg_all": ndcg_all,
                        "tau": metrics['kendall_tau'],
                        "tau_p": metrics['kendall_p'],
                        "rho": metrics['spearman_rho'],
                        "rho_p": metrics['spearman_p']
                    })
    else:
        print(f"\nNote: Description only file not found at {desc_only_path}")
        print("Skipping description only evaluation.")
    
    # Save results to CSV
    csv_path = base_dir / "output" / "ranking_evaluation_results_qwen_reranker.csv"
    if summary:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ["persona", "query", "ndcg_10", "ndcg_20", "ndcg_40", "ndcg_80", "ndcg_all", "tau", "tau_p", "rho", "rho_p"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in summary:
                writer.writerow(row)
        print(f"\nResults saved to {csv_path}")
    else:
        print("\nNo results to save.")

if __name__ == "__main__":
    main()

