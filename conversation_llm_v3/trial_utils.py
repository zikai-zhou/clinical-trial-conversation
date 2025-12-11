from typing import List, Dict, Tuple, Any
import json
import os
import copy

def load_trials(trial_characteristic_dir):
    trialids=sorted(os.listdir(trial_characteristic_dir))
    files = {}
    for t in trialids:
        with open(os.path.join(trial_characteristic_dir, f"{t}/09_schematized_variables.json"), "r") as f:
            files[t] = json.load(f)
    return files

def match_fn(pref, trial_vars):
    pref_label = pref.get("preference_label", 0)  # +1 or -1
    pref_inst = pref.get("instantiation", "")
    pref_tfrm = pref.get("timeframe", "")

    entailed_schemas = pref.get("entailed_schemas", [])

    all_schemas = [{
        'entailed_schema': pref_inst,
        'score': 6
    }] + [
        copy.deepcopy(s) for s in entailed_schemas
    ]

    for elem in all_schemas:
        elem['entailed_schema'] = "_".join([p for p in elem['entailed_schema'].split("_") if not (pref_tfrm and pref_tfrm in p)])

    all_schemas = sorted(all_schemas, key=lambda x: -x['score'])

    # best_match_reason = None

    # parts = pref_inst.split("_")
    # p = "_".join([p for p in parts if not (pref_tfrm and pref_tfrm in p)])
    for p in all_schemas:
        for k, v in trial_vars.items():
            if p['entailed_schema'] in k:
                return pref_label * p['score'], v, p
    return 0, None, None

# --- main ranking function
def rank_trials(
    files: Dict[str, Any],
    patient_prefs: Dict[str, Any]
) -> List[Tuple[str, float, Any]]:
    """
    Rank trials in `files` for the given `patient_prefs`.

    Returns list of tuples: (trial_id, score, explanation_dict) sorted by score desc.
    """
    # Default family weights (tunable)
    family_weights = {
        "primary_goal": 1.0,
        "secondary_goal": 1.0,
        "endpoint": 1.0,
        "beneficial_effect": 1.0,
        "adverse_effect": 1.0,
        "active_intervention": 1.0,
        "comparator_intervention": 1.0,
    }

    # Normalize trial families structure and precompute simple maps for quick lookup
    ranked = []
    for trial_id, trial_data in files.items():
        score = 0.0
        explanation = {"matches": [], "family_scores": {}}

        for family, prefs in patient_prefs.items():
            if family not in family_weights.keys():
                continue
            fam_weight = family_weights.get(family, 1.0)
            fam_score = 0.0

            # trial-side variables in this family (dict of varname->metadata)
            trial_vars = trial_data.get("families", {}).get(family, {})

            # Keep track of which entities (and corresponding score) have been used for each preference so we don't double count
            fam_ents = {}

            # iterate patient preferences for this family
            for pref in prefs:
                pref_label = pref.get("preference_label", 0)  # +1 or -1
                # pref_inst = pref.get("instantiation", "")
                # pref_tfrm = pref.get("timeframe", "")

                # best_match_reason = None

                # parts = pref_inst.split("_")
                # new_pref_inst = "_".join([p for p in parts if not (pref_tfrm and pref_tfrm in p)])

                match_score, trial_entity, patient_pref_entity = match_fn(pref, trial_vars)

                # fam_score += match_score
                
                if match_score != 0:
                    ent_name = patient_pref_entity['entailed_schema']
                    if ent_name not in fam_ents or match_score > fam_ents[ent_name]['score']:
                        pref_copy = copy.deepcopy(pref)
                        pref_copy.pop("entailed_schemas", None)
                        fam_ents[ent_name] = {
                            "trial": trial_id,
                            "family": family,
                            "pref": pref_copy,
                            "signed": float(pref_label),
                            "trial_reason": trial_entity,
                            "patient_reason": patient_pref_entity,
                            "score": match_score
                        }
                    # explanation["matches"].append({
                    #     "trial": trial_id,
                    #     "family": family,
                    #     "pref": pref,
                    #     "signed": float(pref_label),
                    #     "trial_reason": trial_entity,
                    #     "patient_reason": patient_pref_entity
                    # })
            
            for k, v in fam_ents.items():
                fam_score+=v['score']
                explanation["matches"].append(v)

            # scale family contribution by family weight
            fam_contribution = fam_score * fam_weight
            explanation["family_scores"][family] = fam_contribution
            score += fam_contribution

        ranked.append((trial_id, score, explanation))

    # sort descending by score
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked
