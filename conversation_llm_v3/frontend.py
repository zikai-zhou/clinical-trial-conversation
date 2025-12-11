import streamlit as st
import json
import os
import time
import sys
import copy  # Added copy module
from dotenv import load_dotenv
import glob

# --- Import your existing backend logic ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

from inference_engine import AzureInferenceEngine
from clinical_trial_characteristics.patient_preference.FastVectorEmbeddingConceptSearch import VectorEmbeddingConceptSearch
from patient_preference_util import load_prompt
from patient_preference_entailment import process_data
from run_conversation import (
    load_trials, rank_trials, generate_dual_stream_landscape, 
    merge_prefs, format_conversation_history, 
    run_snomed_search, select_snomed_concepts, schematize_preferences
)

# --- Path Config ---
READABLE_DATA_DIR = "../clinical_trial_characteristics/sigir-20141"

def load_readable_trial_data(trial_id):
    search_pattern = os.path.join(READABLE_DATA_DIR, f"*_{trial_id}.json")
    files = glob.glob(search_pattern)
    if files:
        with open(files[0], 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

# --- Configuration & Cache ---

@st.cache_resource
def initialize_system():
    load_dotenv()
    
    trials_data = load_trials("../clinical_trial_characteristics/output/trial_schematization_max_depth")

    # Read endpoint from env var with fallback default
    openai_endpoint = os.getenv(
        "OPENAI_ENDPOINT",
        "https://shreyas-agarwal-and-ziqi-shu-azure.openai.azure.com/openai/deployments/gpt-4.1"
    )
    
    engine = AzureInferenceEngine(
        endpoint=openai_endpoint,
        api_key_env_var="OPENAI_API_KEY",
        model_name="gpt-4.1",
        default_temperature=0.0,
        default_max_tokens=32768,
        per_attempt_read_timeout=180.0
    )

    vec_search = VectorEmbeddingConceptSearch(
        es_url=os.getenv("ES_URL", "http://localhost:9200"),
        index="snomed_vectors",
        top_k=5,
        score_cut=0.30,
        verbose=True,
        umls_api_key=os.getenv("UMLS_API_KEY", "")
    )

    prompts = {
        "next_question": load_prompt("generate_question_v2.txt"),
        "rewrite": load_prompt("patient_response_rewriter.txt"),
        "extract": load_prompt("patient_query_entity_extractor.txt"),
        "snomed": load_prompt("3_snomed_linker.txt"),
        "schema": load_prompt("4_schema_coder.txt")
    }

    return trials_data, engine, vec_search, prompts

# --- UI Setup ---

st.set_page_config(layout="wide", page_title="Clinical Trial Matcher")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "patient_prefs" not in st.session_state:
    st.session_state.patient_prefs = {}
if "ranked_results" not in st.session_state:
    st.session_state.ranked_results = []
if "selected_trial_id" not in st.session_state:
    st.session_state.selected_trial_id = None
if "initialized" not in st.session_state:
    st.session_state.initialized = False

try:
    trials, engine, vec_search, prompts = initialize_system()
except Exception as e:
    st.error(f"Failed to initialize system. Check paths and API keys. Error: {e}")
    st.stop()

# --- Logic Functions ---

def safe_rank_trials(prefs):
    """
    Wrapper to rank trials using a deep copy of preferences.
    This prevents the ranking logic from mutating the session state (e.g., popping entailments).
    """
    prefs_copy = copy.deepcopy(prefs)
    return rank_trials(trials, prefs_copy)

def delete_preference(family, idx):
    """Callback to remove a preference and re-rank immediately."""
    try:
        # Remove the item
        items = st.session_state.patient_prefs[family]
        if 0 <= idx < len(items):
            items.pop(idx)
        
        # If family empty, remove key
        if not items:
            del st.session_state.patient_prefs[family]
            
        # Re-run ranking with SAFE wrapper
        st.session_state.ranked_results = safe_rank_trials(st.session_state.patient_prefs)
    except Exception as e:
        st.error(f"Error deleting preference: {e}")

def update_selected_trial(trial_id):
    st.session_state.selected_trial_id = trial_id

def run_pipeline_step(user_input):
    # 1. Combine history
    all_msgs = st.session_state.messages + [{"role": "user", "content": user_input}]
    
    # Convert to paired history format
    paired_history = []
    i = 0
    while i < len(all_msgs):
        turn = {"assistant": "", "user": ""}
        msg = all_msgs[i]
        if msg["role"] == "assistant":
            turn["assistant"] = msg["content"]
            if i + 1 < len(all_msgs) and all_msgs[i+1]["role"] == "user":
                turn["user"] = all_msgs[i+1]["content"]
                i += 2 
            else:
                i += 1 
        elif msg["role"] == "user":
            turn["user"] = msg["content"]
            i += 1
        paired_history.append(turn)
    
    # 2. Pipeline Execution
    with st.status("Analyzing response...", expanded=False) as status:
        status.write("Rewriting response for clarity...")
        last_turn_context = format_conversation_history(paired_history[-1:])
        rewrite_prompt = prompts["rewrite"].replace("{conversation}", last_turn_context)
        
        rewritten_json_str = engine(rewrite_prompt)[0]
        try:
            clean_str = rewritten_json_str.strip().strip("`").replace("json", "")
            parsed_response = json.loads(clean_str)
        except:
            st.error("Failed to parse rewriter response")
            return

        status.write("Extracting clinical entities...")
        extract_prompt = prompts["extract"].replace("{user_response}", parsed_response['preference_statements'])
        extracted_str = engine(extract_prompt)[0]
        try:
            clean_str = extracted_str.strip().strip("`").replace("json", "")
            nl_prefs = json.loads(clean_str)
        except:
            return

        status.write("Searching SNOMED ontology...")
        nl_prefs_candidates = run_snomed_search(vec_search, nl_prefs)
        
        status.write("Selecting best concepts...")
        enriched_prefs = select_snomed_concepts(nl_prefs_candidates, engine, prompts["snomed"])
        
        status.write("Schematizing preferences...")
        final_schema = schematize_preferences(enriched_prefs, engine, prompts["schema"])
        
        status.write("Running ontology entailment...")
        entailed_schema = process_data(final_schema, engine) 
        
        st.session_state.patient_prefs = merge_prefs(st.session_state.patient_prefs, entailed_schema)
        
        status.write("Ranking trials...")
        # Use SAFE ranking
        ranked = safe_rank_trials(st.session_state.patient_prefs)
        st.session_state.ranked_results = ranked
        
        status.write("Thinking of next question...")
        landscape = generate_dual_stream_landscape(trials, ranked, st.session_state.patient_prefs)
        full_history_str = format_conversation_history(paired_history)
        
        nq_prompt = prompts["next_question"].replace(
            "{landscape}", json.dumps(landscape)
        ).replace(
            "{user_interaction_history}", full_history_str
        )
        
        nq_response_str = engine(nq_prompt)[0]
        nq_response = json.loads(nq_response_str)
        next_q = nq_response["question_text"]
        
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.session_state.messages.append({"role": "assistant", "content": next_q})
        status.update(label="Complete!", state="complete", expanded=False)

# --- Initial Start ---
if not st.session_state.initialized:
    # Use SAFE ranking
    ranked = safe_rank_trials(st.session_state.patient_prefs)
    st.session_state.ranked_results = ranked
    
    landscape = generate_dual_stream_landscape(trials, ranked, st.session_state.patient_prefs)
    nq_prompt = prompts["next_question"].replace(
        "{landscape}", json.dumps(landscape)
    ).replace(
        "{user_interaction_history}", "No interaction yet."
    )
    nq_response_str = engine(nq_prompt)[0]
    try:
        nq_response = json.loads(nq_response_str)
        first_q = nq_response["question_text"]
        st.session_state.messages.append({"role": "assistant", "content": first_q})
    except:
        st.session_state.messages.append({"role": "assistant", "content": "Hello. I am here to help you find a clinical trial."})
    
    st.session_state.initialized = True

# --- Layout ---

# === ROW 1: Chat & Preferences ===
row1_col1, row1_col2 = st.columns([2, 1]) 

with row1_col1:
    st.header("Patient Interview")
    chat_container = st.container(height=400)
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    if prompt := st.chat_input("Type your answer here..."):
        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)
        run_pipeline_step(prompt)
        st.rerun()

with row1_col2:
    st.header("Extracted Preferences")
    with st.container(height=450): 
        if st.session_state.patient_prefs:
            # Iterate categories
            for family, items in list(st.session_state.patient_prefs.items()):
                # Title case for category
                st.markdown(f"**{family.replace('_', ' ').title()}**")
                
                for i, item in enumerate(items):
                    # Use columns to place Delete button next to text
                    p_col1, p_col2 = st.columns([0.85, 0.15])
                    
                    with p_col1:
                        pref_label = item.get('preference_label')
                        concept_text = item.get('instantiation', 'Unknown')
                        
                        if pref_label == 1:
                            st.markdown(f"- :green[{concept_text}]")
                        elif pref_label == -1:
                            st.markdown(f"- :red[{concept_text}]")
                        else:
                            st.markdown(f"- {concept_text}")
                    
                    with p_col2:
                        # Unique key for every button is crucial
                        if st.button("🗑️", key=f"del_{family}_{i}", help="Remove preference"):
                            delete_preference(family, i)
                            st.rerun()
                
                st.write("") # Spacer between categories
        else:
            st.info("No preferences extracted yet.")

st.divider()

# === ROW 2: Rankings & Details ===
row2_col1, row2_col2 = st.columns([1, 5]) 

# --- RANKED LIST ---
with row2_col1:
    st.subheader("Ranked Trials")
    with st.container(height=600):
        top_trials = st.session_state.ranked_results[:100]
        for t_id, score, explanation in top_trials:
            score_color = "green" if score > 5 else "orange" if score > 0 else "red" if score < 0 else "grey"
            is_selected = (st.session_state.selected_trial_id == t_id)
            btn_type = "primary" if is_selected else "secondary"
            label = f"**{t_id}** : :{score_color}[{score:.1f}]"
            
            st.button(
                label, 
                key=f"btn_{t_id}", 
                type=btn_type, 
                use_container_width=True,
                on_click=update_selected_trial,
                args=(t_id,)
            )

# --- TRIAL DETAILS ---
with row2_col2:
    st.subheader("Trial Details")
    selected_id = st.session_state.selected_trial_id
    
    if selected_id:
        schema_data = trials.get(selected_id, {})
        readable_data = load_readable_trial_data(selected_id)

        if not readable_data:
            st.warning(f"Detailed readable file not found for {selected_id}. Showing raw schema.")
            st.json(schema_data)
        else:
            tab_overview, tab_schema = st.tabs(["📄 Overview", "⚙️ Technical Schema"])

            # --- TAB 1: READABLE ---
            with tab_overview:
                # Match Explanation (Updated with Score)
                match_data = next((item[2] for item in st.session_state.ranked_results if item[0] == selected_id), None)
                if match_data and match_data.get("matches"):
                    with st.container(border=True):
                        st.caption("✅ **MATCH REASONING**")
                        for m in match_data["matches"]:
                            schema_text = m.get('patient_reason', {}).get('entailed_schema', 'Concept')
                            score_val = m.get('score', 0)
                            
                            # Color code the score contribution
                            if score_val > 0:
                                score_badge = f":green[+{score_val}]"
                            elif score_val < 0:
                                score_badge = f":red[{score_val}]"
                            else:
                                score_badge = f":grey[{score_val}]"

                            st.markdown(f"- {score_badge} Matched **{schema_text}** via _{m.get('family')}_")

                st.title(readable_data.get("title", "Untitled Study"))
                
                badges = [
                    f"**ID:** {readable_data.get('id')}",
                    f"**Status:** {readable_data.get('status')}",
                    f"**Type:** {readable_data.get('study_type')}",
                    f"**Phase:** {', '.join(readable_data.get('phases', []))}"
                ]
                st.markdown(" | ".join(badges))
                st.markdown("---")

                st.subheader("Summary")
                st.write(readable_data.get("summary", "No summary available."))

                if readable_data.get("interventions"):
                    st.subheader("Interventions")
                    for inv in readable_data["interventions"]:
                        with st.expander(f"**{inv.get('type')}:** {inv.get('name')}", expanded=True):
                            st.write(inv.get('description'))
                            if inv.get('otherNames'):
                                st.caption(f"Also known as: {', '.join(inv['otherNames'])}")

                if readable_data.get("conditions"):
                    st.subheader("Conditions")
                    st.write(", ".join(readable_data["conditions"]))

                st.subheader("Eligibility Criteria")
                criteria_text = readable_data.get("eligibility_criteria", "Not specified.")
                st.markdown(criteria_text)

                st.subheader("Outcome Measures")
                endpoints = readable_data.get("endpoints", {})
                
                if endpoints.get("primaryOutcomes"):
                    st.markdown("#### Primary Outcomes")
                    for out in endpoints["primaryOutcomes"]:
                        lines = [f"- {out.get('measure')}"]
                        if out.get('description'):
                            lines.append(f"    - Description: {out.get('description')}")
                        if out.get('timeFrame'):
                            lines.append(f"    - Timeframe: {out.get('timeFrame')}")
                        st.markdown("\n".join(lines))
                
                if endpoints.get("secondaryOutcomes"):
                    st.markdown("#### Secondary Outcomes")
                    for out in endpoints["secondaryOutcomes"]:
                        lines = [f"- {out.get('measure')}"]
                        if out.get('description'):
                            lines.append(f"    - Description: {out.get('description')}")
                        if out.get('timeFrame'):
                            lines.append(f"    - Timeframe: {out.get('timeFrame')}")
                        st.markdown("\n".join(lines))

                if readable_data.get("locations"):
                    st.subheader("Locations")
                    locs = readable_data["locations"]
                    st.write(f"Available at {len(locs)} location(s):")
                    for loc in locs:
                        line = f"- {loc.get('facility')}"
                        if loc.get("city") and loc.get("state"):
                            line += f" ({loc.get('city')}, {loc.get('state')})"
                        elif loc.get("city"):
                            line += f" ({loc.get('city')})"
                        elif loc.get("state"):
                            line += f" ({loc.get('state')})"
                        st.markdown(line)

            # --- TAB 2: SCHEMA ---
            with tab_schema:
                st.markdown("### Internal Logic Representation")
                families = schema_data.get("families", {})
                if families:
                    fam_tabs = st.tabs(list(families.keys()))
                    for i, (fam_name, fam_data) in enumerate(families.items()):
                        with fam_tabs[i]:
                            st.json(fam_data)
                else:
                    st.json(schema_data)
    else:
        st.info("👈 Select a trial from the list below to view details.")