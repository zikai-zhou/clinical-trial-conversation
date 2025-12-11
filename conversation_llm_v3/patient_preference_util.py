import json
import os
import glob
import re
from pathlib import Path


# Paths
BASE_DIR = Path(__file__).parent
PROMPTS_DIR = BASE_DIR / "prompts"

def load_prompt(filename):
    with open(PROMPTS_DIR / filename, 'r', encoding='utf-8') as f:
        return f.read()

def extract_clinical_context(engine, patient_description, prompt_template):
    prompt = prompt_template.replace("{patient_description}", patient_description)
    print(f"Extracting clinical context...")
    response = engine(prompt)[0]
    try:
        # Try to clean up markdown code blocks if present
        clean_response = response.strip()
        if clean_response.startswith("```json"):
            clean_response = clean_response[7:]
        if clean_response.endswith("```"):
            clean_response = clean_response[:-3]
        return json.loads(clean_response)
    except json.JSONDecodeError as e:
        print(f"Error parsing clinical context JSON: {e}")
        print(f"Response: {response}")
        return None

def generate_natural_language_preference(engine, user_persona, clinical_context, prompt_template):
    prompt = prompt_template.replace("{user_persona}", json.dumps(user_persona))
    prompt = prompt.replace("{clinical_context}", json.dumps(clinical_context))
    print(f"Generating preferences for {user_persona.get('user_type_id')}...")
    response = engine(prompt)[0]
    try:
        clean_response = response.strip()
        if clean_response.startswith("```json"):
            clean_response = clean_response[7:]
        if clean_response.endswith("```"):
            clean_response = clean_response[:-3]
        return json.loads(clean_response)
    except json.JSONDecodeError as e:
        print(f"Error parsing preference JSON: {e}")
        return None

def extract_all_clinical_entities(preference_json):
    """
    Extract all clinical_entity values from the preference JSON.
    Returns a list of tuples: (path, clinical_entity_text)
    """
    entities = []
    
    def add_entity(path, item):
        if isinstance(item, dict) and 'clinical_entity' in item:
            entities.append((path, item['clinical_entity']))
    
    # Iterate through known keys
    keys = ['primary_goal', 'secondary_goal', 'endpoint', 'beneficial_effect', 'adverse_effect', 'comparator_intervention']
    for key in keys:
        if key in preference_json:
            for i, item in enumerate(preference_json[key]):
                add_entity((key, i), item)
    
    # Nested active_intervention
    if 'active_intervention' in preference_json:
        active_int = preference_json['active_intervention']
        for category in ['diagnostic_procedures', 'medications', 'procedures', 'behavioral_interventions']:
            if category in active_int:
                for i, item in enumerate(active_int[category]):
                    add_entity(('active_intervention', category, i), item)
    
    return entities

def set_nested_value(d, path, key, value):
    """Set a value in a nested dictionary/list structure."""
    current = d
    for i, p in enumerate(path[:-1]):
        current = current[p]
    current[path[-1]][key] = value

def run_snomed_search(vec_search, natural_language_preference):
    clinical_entities = extract_all_clinical_entities(natural_language_preference)
    print(f"Found {len(clinical_entities)} clinical entities to search")

    entities_for_search = []
    for idx, (path, clinical_entity_text) in enumerate(clinical_entities):
        entities_for_search.append({
            "text": clinical_entity_text,
            "entity_name": clinical_entity_text,
            "start": 0,
            "end": len(clinical_entity_text),
            "path": path
        })

    context = {
        "current_requirement_index": 0,
        "requirements": ["Patient preference clinical entities"],
        "llm_surface_entities_by_req": {
            0: entities_for_search
        },
        "note_id": "preference_search"
    }

    print("Running SNOMED vector search...")
    context = vec_search(context)
    entities_with_candidates = context["llm_surface_entities_by_req"][0]

    # Add candidates back to preference JSON
    for entity in entities_with_candidates:
        path = entity['path']
        candidates = entity.get('candidates', [])
        set_nested_value(natural_language_preference, path, 'candidates', candidates)
    
    return natural_language_preference

def format_entity_for_selection(item, category, subcategory=None):
    entity_data = {
        "clinical_entity": item.get("clinical_entity"),
        "description": item.get("description"),
        "preference_level": item.get("preference_level"),
        "candidates": item.get("candidates", [])
    }
    
    # Optional fields
    for field in ["timeframe", "likelihood", "goal_type", "endpoint_type", "effect_type", "comparison_type"]:
        if field in item:
            entity_data[field] = item[field]
            
    entity_data["preference_category"] = category
    if subcategory:
        entity_data["preference_subcategory"] = subcategory
    
    return entity_data

def process_preference_category_for_snomed_selection(preference_json, category, engine, prompt_template, subcategory=None):
    if subcategory:
        items = preference_json.get(category, {}).get(subcategory, [])
    else:
        items = preference_json.get(category, [])
    
    if not items:
        return []
    
    entities_for_selection = []
    for item in items:
        entities_for_selection.append(format_entity_for_selection(item, category, subcategory))
    
    entities_json_str = json.dumps(entities_for_selection, indent=2)
    prompt = prompt_template.replace("{entities_json}", entities_json_str)
    
    print(f"  Selecting concepts for {category}" + (f".{subcategory}" if subcategory else "") + f" ({len(items)} items)...")
    response = engine(prompt)[0]
    
    try:
        clean_response = response.strip()
        if clean_response.startswith("```json"):
            clean_response = clean_response[7:]
        if clean_response.endswith("```"):
            clean_response = clean_response[:-3]
        selected_concepts = json.loads(clean_response)
    except json.JSONDecodeError:
        print(f"  ERROR: Failed to parse selection response for {category}")
        return []
        
    updated_items = []
    for i, (original_item, selected_entity) in enumerate(zip(items, selected_concepts)):
        if selected_entity.get("concept") is not None:
            updated_item = original_item.copy()
            updated_item["concept"] = selected_entity["concept"]
            updated_items.append(updated_item)
        else:
            # Discarded
            pass
            
    return updated_items

def select_snomed_concepts(natural_language_preference, engine, prompt_template):
    user_type_id = natural_language_preference.get("user_type_id", "unknown")
    enriched_preference = {
        "user_type_id": user_type_id,
        # Add patient_id if available in natural_language_preference or pass it separately
    }
    
    categories_to_process = [
        ("primary_goal", None),
        ("secondary_goal", None),
        ("endpoint", None),
        ("beneficial_effect", None),
        ("adverse_effect", None),
        ("active_intervention", "diagnostic_procedures"),
        ("active_intervention", "medications"),
        ("active_intervention", "procedures"),
        ("active_intervention", "behavioral_interventions"),
        ("comparator_intervention", None)
    ]
    
    for category, subcategory in categories_to_process:
        updated_items = process_preference_category_for_snomed_selection(
            natural_language_preference, category, engine, prompt_template, subcategory
        )
        
        if subcategory:
            if category not in enriched_preference:
                enriched_preference[category] = {}
            enriched_preference[category][subcategory] = updated_items
        else:
            enriched_preference[category] = updated_items
            
    return enriched_preference

def post_process_nested_templates(data_dict):
    def replacement_logic(match):
        content = match.group(1)
        if content in ["timeframe", "likelihood"]:
            return f"{{{content}}}"
        return "{entity_canonical_form}"

    for section_key, item_list in data_dict.items():
        if not isinstance(item_list, list):
            continue
        for item in item_list:
            original_template = item.get("template", "")
            new_template = re.sub(r"\{(\w+)\}", replacement_logic, original_template)
            item["template"] = new_template
    return data_dict

def schematize_preferences(enriched_preference, engine, prompt_template):
    prompt = prompt_template.replace("{enriched_preference_with_snomed}", json.dumps(enriched_preference, indent=2))
    print("Schematizing preferences...")
    response = engine(prompt)[0]
    
    try:
        clean_response = response.strip().replace('\xa0', ' ')
        if clean_response.startswith("```json"):
            clean_response = clean_response[7:]
        if clean_response.endswith("```"):
            clean_response = clean_response[:-3]
        
        parsed_data = json.loads(clean_response)
        final_structured_data = post_process_nested_templates(parsed_data)
        return final_structured_data
    except json.JSONDecodeError as e:
        print(f"Error parsing schema JSON: {e}")
        return None
