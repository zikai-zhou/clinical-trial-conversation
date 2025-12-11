import sys
import os

# Get the directory of the current script
current_dir = os.path.dirname(os.path.abspath(__file__))
# Get the parent directory (the 'CT' folder)
project_root = os.path.dirname(current_dir)

# Add the project root to the system path
if project_root not in sys.path:
    sys.path.append(project_root)
from typing import Dict, Any, List, Tuple
import copy
import os
import json
import numpy as np
from collections import defaultdict
from inference_engine import AzureInferenceEngine
from clinical_trial_characteristics.patient_preference.FastVectorEmbeddingConceptSearch import VectorEmbeddingConceptSearch
from patient_preference_util import *
from patient_preference_entailment import *
import math
from patient_llm import *
from trial_utils import *
# from baseline.evaluate_ranking import load_ground_truth, compute_ndcg, compute_correlations
import argparse
from datetime import datetime
from dotenv import load_dotenv



def generate_search_landscape(all_trials, ranked_trials, user_profile, temperature=1.0):
    """
    Generates a summary of the current 'Search Space' to help an LLM 
    decide what to ask next.
    """
    
    # --- 1. Calculate Probability Mass (The "Relevance Cloud") ---
    # (Same logic as before: Softmax on scores to weigh trials)
    valid_trials = [t for t in ranked_trials if t[1] > -100]
    
    if not valid_trials:
        return {"state": "NO_MATCHES", "message": "No suitable trials found."}

    ids = [t[0] for t in valid_trials]
    scores = np.array([t[1] for t in valid_trials])

    # 2. Apply the Mask (Set bad/zero scores to Negative Infinity)
    # This keeps the array length the same, but kills their probability
    masked_scores = scores.copy()
    masked_scores[masked_scores <= 0] = -np.inf

    if np.all(masked_scores == -np.inf):
        # No trial has been scored yet
        return {
            "search_phase": "EXPLORATION",
            "top_trial_count": len(valid_trials),
            "dominant_features": defaultdict(list),
            "contentious_features": defaultdict(list) # "Splitters"
        }
    
    # Determine Confidence
    # If the spread between top and bottom scores is high, we are in "Refinement"
    # If scores are flat (Cold Start), we are in "Exploration"
    active_scores = scores[scores > 0]
    score_std = np.std(active_scores) if len(active_scores) > 1 else 0
    search_phase = "REFINEMENT" if score_std > 2.0 else "EXPLORATION"


    # Softmax
    exp_scores = np.exp((masked_scores - np.max(masked_scores)) / temperature)
    probs = exp_scores / exp_scores.sum()
    trial_probs = dict(zip(ids, probs))

    print(trial_probs)

    # --- 2. Map Known Concepts ---
    known_concepts = set()
    for family, prefs in user_profile.items():
        for p in prefs:
            p_inst = p['instantiation']
            p_time = p.get("timeframe", "")
            cleaned_inst = "_".join([p_i for p_i in p_inst.split("_") if not (p_time and p_time in p_i)])
            # known_concepts.add(p.get('conceptID'))
            known_concepts.add(cleaned_inst)
            for ent in p.get('entailed_schemas', []):
                if ent.get('score', 0) >= -1:
                    cleaned_ent = "_".join([p_i for p_i in ent['entailed_schema'].split("_") if not (p_time and p_time in p_i)])
                    # known_concepts.add(ent.get('conceptID'))
                    known_concepts.add(cleaned_ent)

    # --- 3. Build the Landscape Report ---
    landscape = {
        "search_phase": search_phase,
        "top_trial_count": len(valid_trials),
        "dominant_features": defaultdict(list),
        "contentious_features": defaultdict(list) # "Splitters"
    }

    # We aggregate mass for every concept
    concept_mass = defaultdict(lambda: defaultdict(float))
    concept_meta = {}

    for t_id, prob in trial_probs.items():
        # if prob < 0.001: continue # Noise filter

        trial_data = all_trials[t_id]
        
        for family, vars_dict in trial_data.get('families', {}).items():
            for var_key, var_data in vars_dict.items():
                # Only Original Concepts
                # if not var_data.get('is_original', False): continue
                v_time = var_data.get("timeframe", "")
                c_name = "_".join([i for i in var_key.split("_") if not (v_time and v_time in i)])
                
                c_id = var_data.get('conceptId')
                if c_name in known_concepts: continue
                
                # c_name = var_data.get('preferred_term', var_key)
                
                concept_mass[family][c_name] += prob
                if c_name not in concept_meta:
                    concept_meta[c_name] = c_id

    # --- 4. Categorize Features for the LLM ---
    for family, concepts in concept_mass.items():
        sorted_concepts = sorted(concepts.items(), key=lambda x: x[1], reverse=True)
        # Choose top 10 concepts
        for name, mass in sorted_concepts[:10]:
            # print(family, name, mass)
            entry = {
                "name": name,
                "id": concept_meta[name],
                "relevance": f"{int(mass * 100)}%"
            }
            
            # If > 70% of the probability mass has this, it's a Dominant feature.
            # The LLM should VALIDATE it ("It looks like...")
            if mass > 0.70:
                landscape["dominant_features"][family].append(entry)
            
            # If 30% - 70%, it's a Splitter.
            # The LLM should ASK about it ("Do you prefer X or Y?")
            elif mass > 0.30:
                landscape["contentious_features"][family].append(entry)

    return landscape


def calculate_entropy(probability):
    # Binary entropy: High entropy = 50/50 split (Good for questioning)
    if probability <= 0 or probability >= 1: return 0.0
    return -probability * math.log2(probability) - (1 - probability) * math.log2(1 - probability)

def generate_dual_stream_landscape(all_trials, ranked_trials, user_profile):
    """
    Prepares two lists of concepts:
    1. 'Candidates': Concepts from trials that currently match (Score > 0).
    2. 'Sleepers': Concepts from trials that don't match yet (Score <= 0).
    The LLM decides which list to prioritize.
    """
    
    # --- 1. Identify Known Concepts (Don't ask about these) ---
    known_concepts = set()
    for family, prefs in user_profile.items():
        for p in prefs:
            # Normalize user preference keys
            p_inst = p['instantiation']
            p_time = p.get("timeframe", "")
            cleaned_inst = "_".join([p_i for p_i in p_inst.split("_") if not (p_time and p_time in p_i)])
            known_concepts.add(cleaned_inst)
            
            # Assume all entailments are also known
            for ent in p.get('entailed_schemas', []):
                if ent.get('score', 0) >= -1:
                    cleaned_ent = "_".join([p_i for p_i in ent['entailed_schema'].split("_") if not (p_time and p_time in p_i)])
                    known_concepts.add(cleaned_ent)

    # --- 2. Split Trials into Streams ---
    candidate_trials = []
    sleeper_trials = []
    candidate_scores = []

    for t_id, score, _ in ranked_trials:
        if score > 0:
            candidate_trials.append(t_id)
            candidate_scores.append(score)
        elif score > -100: # Exclude hard-rejected trials
            sleeper_trials.append(t_id)

    # --- 3. Analysis Helper ---
    def analyze_group(trial_ids, sort_by="entropy"):
        if not trial_ids: return {}
        
        total = len(trial_ids)
        counts = defaultdict(lambda: defaultdict(int))
        meta = {}

        # Count frequencies
        for t_id in trial_ids:
            trial_data = all_trials[t_id]
            for family, vars_dict in trial_data.get('families', {}).items():
                for var_key, var_data in vars_dict.items():
                    # Only Original Concepts
                    # if not var_data.get('is_original', False): continue

                    v_time = var_data.get("timeframe", "")
                    c_name = "_".join([i for i in var_key.split("_") if not (v_time and v_time in i)])
                    
                    if c_name in known_concepts: continue

                    counts[family][c_name] += 1
                    if c_name not in meta:
                        meta[c_name] = var_data.get('conceptId')

        # Format results
        results = {}
        for family, c_counts in counts.items():
            fam_list = []
            for name, count in c_counts.items():
                prob = count / total
                entropy = calculate_entropy(prob)
                
                fam_list.append({
                    "concept": name,
                    "id": meta[name],
                    "frequency": f"{int(prob*100)}%",
                    "entropy": round(entropy, 2)
                })
            
            # Sorting Logic
            if sort_by == "entropy":
                # For candidates, we want Splitters (High Entropy)
                fam_list.sort(key=lambda x: x['entropy'], reverse=True)
            else:
                # For sleepers, we want High Frequency (Common features we missed)
                fam_list.sort(key=lambda x: float(x['frequency'].strip('%')), reverse=True)
                
            results[family] = fam_list[:25] # Top 5 per family
        return results

    # --- 4. Build Output ---
    return {
        "candidate_summary": {
            "count": len(candidate_trials),
            # "quality_signal": "High" if np.mean(candidate_scores or [0]) > 5.0 else "Low/Medium",
            "concepts": analyze_group(candidate_trials, sort_by="entropy")
        },
        "sleeper_summary": {
            "count": len(sleeper_trials),
            "concepts": analyze_group(sleeper_trials, sort_by="frequency")
        }
    }


def merge_prefs(curr_prefs, new_prefs):
    m_prefs = copy.deepcopy(curr_prefs)
    for family, prefs in new_prefs.items():
        curr_fam = curr_prefs.get(family, {})
        curr_ents = set()
        for ent in curr_fam:
            p_time = ent.get('timeframe', "")
            p_inst = ent["instantiation"]
            cleaned_entity = "_".join([p for p in p_inst.split("_") if not (p_time and p_time in p)])
            curr_ents.add(cleaned_entity)
        for pref in prefs:
            p_time = pref.get('timeframe', "")
            p_inst = pref["instantiation"]
            cleaned_entity = "_".join([p for p in p_inst.split("_") if not (p_time and p_time in p)])
            if cleaned_entity not in curr_ents:
                m_prefs[family] = m_prefs.get(family, []) + [pref]
    return m_prefs

def format_conversation_history(conversation_history):
    if len(conversation_history) == 0:
        return "No user interactions yet"
    formatted_txt = ""
    for turn in conversation_history:
        formatted_txt += f"Assistant: {turn['assistant']}\nUser: {turn['user']}\n\n"
    return formatted_txt

def main(persona: str, n_turns: int):
    patient_prefs = {}
    load_dotenv()

    ENDPOINT = os.getenv("OPENAI_ENDPOINT", "https://shreyas-agarwal-and-ziqi-shu-azure.openai.azure.com/openai/deployments/gpt-4.1")
    ES_URL = os.getenv("ES_URL", "http://localhost:9200")
    UMLS_API_KEY = os.getenv("UMLS_API_KEY", "") # From notebook

    # Load Patient Types
    patient_types = {}
    with open("patient_types.jsonl", "r") as f:
        for line in f:
            if line.strip():
                json_line = json.loads(line)
                patient_types[json_line["user_type_id"]] = json_line
    # print(patient_types)

    # persona = "diagnostic_clarity_seeker"
    # Load patient preference schema
    with open(f"../clinical_trial_characteristics/patient_preference/outputs/sigir_20141/{persona}.json", "r") as f:
        gt_patient_pref_schema = json.load(f)
    patient_llm = PatientLLM("A 58-year-old African-American woman presents to the ER with episodic pressing/burning anterior chest pain that began two days earlier for the first time in her life. The pain started while she was walking, radiates to the back, and is accompanied by nausea, diaphoresis and mild dyspnea, but is not increased on inspiration. The latest episode of pain ended half an hour prior to her arrival. She is known to have hypertension and obesity. She denies smoking, diabetes, hypercholesterolemia, or a family history of heart disease. She currently takes no medications. Physical examination is normal. The EKG shows nonspecific changes.", json.dumps(gt_patient_pref_schema), patient_types[persona])


    # truth_scores = load_ground_truth(f"../baseline/gt/{persona}.json")

    engine = AzureInferenceEngine(
        endpoint=ENDPOINT,
        api_key_env_var="OPENAI_API_KEY",
        model_name="gpt-4.1",
        default_temperature=0.0,
        default_max_tokens=32768,
        per_attempt_read_timeout=60.0*3
    )

    vec_search = VectorEmbeddingConceptSearch(
        es_url=ES_URL,
        index="snomed_vectors",
        top_k=5,
        score_cut=0.30,
        verbose=True,
        umls_api_key=UMLS_API_KEY
    )

    
    # Load prompts
    next_question_prompt_template = load_prompt("generate_question_v2.txt")
    # next_question_prompt_template = load_prompt("generate_next_question.txt")
    patient_response_rewriter_prompt_template = load_prompt("patient_response_rewriter.txt")
    query_to_entity_prompt_template = load_prompt("patient_query_entity_extractor.txt")
    snomed_select_prompt_template = load_prompt("3_snomed_linker.txt")
    schema_prompt_template = load_prompt("4_schema_coder.txt")

    trials = load_trials("../clinical_trial_characteristics/output/trial_schematization_max_depth")

    conversation_history = []

    all_data = {}
    for rounds in range(n_turns):
        all_data[rounds] = {}
        s = time.perf_counter()
        ranked = rank_trials(trials, patient_prefs)
        all_data[rounds]["ranking"] = ranked
        # ranked_ids = [r[0] for r in ranked]
        # metrics = compute_correlations(ranked_ids, truth_scores)
        # ndcg = compute_ndcg(ranked_ids, truth_scores, k=5)
        # print(ndcg)
        # ndcg = compute_ndcg(ranked_ids, truth_scores, k=10)
        # print(ndcg)
        # ndcg = compute_ndcg(ranked_ids, truth_scores, k=15)
        # print(ndcg)
        # ndcg = compute_ndcg(ranked_ids, truth_scores, k=20)
        # print(ndcg)
        # ndcg = compute_ndcg(ranked_ids, truth_scores, k=len(ranked_ids))
        # print(ndcg)
        # raise Exception
        # print(f"[METRICS LOG] ROUND {rounds}:")
        # print(f"{persona:<30} |   {ndcg:.4f}   | {metrics['kendall_tau']:.4f} ({metrics['kendall_p']:.4f}) | {metrics['spearman_rho']:.4f} ({metrics['spearman_p']:.4f})")
        
        # landscape = generate_search_landscape(trials, ranked, patient_prefs)
        landscape = generate_dual_stream_landscape(trials, ranked, patient_prefs)
        print(landscape)
        all_data[rounds]["landscape"] = landscape
        print("DONE GENERATING LANDSCAPE", time.perf_counter() - s)
        s = time.perf_counter()
        
        next_question_prompt = next_question_prompt_template.replace("{landscape}", json.dumps(landscape)).replace("{user_interaction_history}", format_conversation_history(conversation_history))
        print(next_question_prompt)
        for i in ranked:
            print(i[0], i[1])

        resp = engine(next_question_prompt)[0]
        resp = json.loads(resp)

        print(resp)
        print()

        patient_response = patient_llm.query(engine, format_conversation_history(conversation_history), resp["question_text"])

        # patient_response = input(resp["question_text"] + "\n")
        print(patient_response)


        conversation_history.append({
            "assistant": resp["question_text"],
            "user": patient_response
        })

        print("DONE GENERATING ASKING QUESTION", time.perf_counter() - s)
        s = time.perf_counter()

        patient_response_rewriter_prompt = patient_response_rewriter_prompt_template.replace("{conversation}", format_conversation_history(conversation_history[-1:]))
        response = engine(patient_response_rewriter_prompt)[0]

        try:
            clean_response = response.strip()
            if clean_response.startswith("```json"):
                clean_response = clean_response[7:]
            if clean_response.endswith("```"):
                clean_response = clean_response[:-3]
            parsed_response = json.loads(clean_response)
        except json.JSONDecodeError as e:
            print(f"Error parsing preference JSON: {e}")
            return None
        
        print(parsed_response)

        print("DONE REWRITING RESPONSE", time.perf_counter() - s)
        s = time.perf_counter()




        # 1. Extract Clinical Context
        query_to_entity_prompt = query_to_entity_prompt_template.replace("{user_response}", parsed_response['preference_statements'])
        response = engine(query_to_entity_prompt)[0]
        try:
            clean_response = response.strip()
            if clean_response.startswith("```json"):
                clean_response = clean_response[7:]
            if clean_response.endswith("```"):
                clean_response = clean_response[:-3]
            nl_prefs = json.loads(clean_response)
        except json.JSONDecodeError as e:
            print(f"Error parsing preference JSON: {e}")
            return None
        print(nl_prefs)

        print("DONE QUERY TO ENTITY", time.perf_counter() - s)
        s = time.perf_counter()
        # 3. SNOMED Vector Search
        nl_prefs_with_candidates = run_snomed_search(vec_search, nl_prefs)

        print("DONE SNOMED SEARCH", time.perf_counter() - s)
        s = time.perf_counter()
        # 4. Select SNOMED Concepts
        enriched_prefs = select_snomed_concepts(nl_prefs_with_candidates, engine, snomed_select_prompt_template)

        print("DONE SELECT SNOMED CONCEPT", time.perf_counter() - s)
        s = time.perf_counter()
        # 5. Schematization
        final_schema = schematize_preferences(enriched_prefs, engine, schema_prompt_template)

        print("DONE SCHEMATIZE PREFERENCES", time.perf_counter() - s)
        s = time.perf_counter()

        os.makedirs("outputs", exist_ok=True)

        with open("outputs/final_schema.json", "w") as f:
            json.dump(final_schema, f, indent=2)

        entailed_schema = process_data(final_schema, engine)

        print("DONE ENTAILMENT", time.perf_counter() - s)
        s = time.perf_counter()

        with open("outputs/patient_entailed.json", "w") as f:
            json.dump(entailed_schema, f, indent=2)
        
        # Update patient prefs with new data
        patient_prefs = merge_prefs(patient_prefs, entailed_schema)

        print("DONE MERGE PREFS", time.perf_counter() - s)
        s = time.perf_counter()

        with open("outputs/patient_prefs.json", "w") as f:
            json.dump(patient_prefs, f, indent=2)


    # Final update of ranking+landscape
    all_data[n_turns] = {}
    s = time.perf_counter()
    ranked = rank_trials(trials, patient_prefs)
    all_data[n_turns]["ranking"] = ranked
    # ranked_ids = [r[0] for r in ranked]
    # metrics = compute_correlations(ranked_ids, truth_scores)
    # ndcg = compute_ndcg(ranked_ids, truth_scores, k=5)
    # print(ndcg)
    # ndcg = compute_ndcg(ranked_ids, truth_scores, k=10)
    # print(ndcg)
    # ndcg = compute_ndcg(ranked_ids, truth_scores, k=15)
    # print(ndcg)
    # ndcg = compute_ndcg(ranked_ids, truth_scores, k=20)
    # print(ndcg)
    # ndcg = compute_ndcg(ranked_ids, truth_scores, k=len(ranked_ids))
    # print(ndcg)
    # raise Exception
    # print(f"[METRICS LOG] ROUND {rounds}:")
    # print(f"{persona:<30} |   {ndcg:.4f}   | {metrics['kendall_tau']:.4f} ({metrics['kendall_p']:.4f}) | {metrics['spearman_rho']:.4f} ({metrics['spearman_p']:.4f})")
    
    # landscape = generate_search_landscape(trials, ranked, patient_prefs)
    landscape = generate_dual_stream_landscape(trials, ranked, patient_prefs)
    print(landscape)
    all_data[n_turns]["landscape"] = landscape
    print("DONE GENERATING LANDSCAPE", time.perf_counter() - s)

    
    run_id = f"{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}_nturns{n_turns}"
    os.makedirs(f"outputs/{persona}/{run_id}", exist_ok=True)

    with open(f"outputs/{persona}/{run_id}/data.json", "w") as f:
        json.dump(all_data, f, indent=2)

    with open(f"outputs/{persona}/{run_id}/conversation.json", "w") as f:
        json.dump(conversation_history, f, indent=2)
    
    with open(f"outputs/{persona}/{run_id}/patient_prefs.json", "w") as f:
        json.dump(patient_prefs, f, indent=2)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the patient-trial conversation for a given persona.")
    parser.add_argument("-p", "--persona", type=str, default="diagnostic_clarity_seeker",
                        help="persona id to run (matches user_type_id in patient_types.jsonl).")
    parser.add_argument("-n", "--n_turns", type=int, default=10,
                        help="Number of conversation turns to run.")
    args = parser.parse_args()
    main(args.persona, args.n_turns)