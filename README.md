# An Ontology-Aware, Preference-Based Clinical Trial Matching Algorithm

This repository implements an intelligent clinical trial matching system with three major components:

1. **Trial Schematization**: Converts trial descriptions into structured, normalized representations
2. **Patient Preference Schematization**: Schematizes patient preferences from patient note and persona description
3. **Conversational Agent**: Engages patients (either simulated or real user) in an adaptive dialogue to narrow down eligible trials

## 📁 Repository Structure

```
CT/
├── clinical_trial_characteristics/          # Trial schematization & preference extraction
│   ├── output/trial_schematization_max_depth/  # Pre-computed schematized trials (use as-is)
│   ├── patient_preference/outputs/sigir_20141/ # Pre-computed patient preferences (use as-is)
│   ├── trial_schematization_full_1109.py       # Schematization entry point
│   ├── trial_entailment_11_22.py               # Entailment expansion (post-schematization)
│   ├── patient_preference/                     # Patient preference pipeline
│   └── trial_conversation/                     # Trial processing utilities (required external dep)
│
├── conversation_llm_v3/                     # Conversational agent
│   ├── run_conversation.py                  # Simulate patient conversation
│   ├── frontend.py                          # Interactive web/CLI interface
│   └── [supporting modules for inference & preference management]
│
├── baseline/                                # Baseline methods & evaluation scripts
│   ├── evaluate_ranking.py
│   ├── evaluate_ranking_reranker.py
│   └── output/                              # Baseline results
│
├── trial_data/                              # Raw trial JSON data
└── README.md                                # This file
```

## ⚡ Quick Start (Using Pre-computed Data)

If you just want to run the conversational agent with pre-computed trial & preference data:

### 1. Setup Environment

```bash
cd CT
conda create -n clinical python=3.12
conda activate clinical
pip install -r requirements.txt
```
In this project, we use Azure OpenAI GPT-4.1 deployment. Create an API key for this model and set the `OPENAI_ENDPOINT` and `OPENAI_API_KEY` environment variables.
```bash
export OPENAI_ENDPOINT=<your_deployment_endpoint>
export OPENAI_API_KEY=<your_api_key>
# Optional: Set UMLS_API_KEY if you have one. Otherwise, when prompted for the UMLS API key, you can simply skip (though results may not be as good).
export UMLS_API_KEY=<your_umls_key>
```

### 2. Setup SNOMED CT Docker container

<!-- Download and unzip the `trial_conversation` bundle from:
- https://drive.google.com/file/d/19PsYPXOPWjTUzpJCrSkqTZzt5OEWaLqu/view?usp=sharing

Place the unzipped folder at:
```
CT/clinical_trial_characteristics/trial_conversation/
``` -->

For SNOMED CT, install Snowstorm via Docker:

1. Follow the Docker setup instructions: https://github.com/IHTSDO/snowstorm/blob/master/docs/using-docker.md
2. Download the SNOMED CT release zip from: https://drive.google.com/file/d/1ghzIJAQghw5WRCfs7WlUyLHT9_FR2zQw/view?usp=sharing
3. Follow Snowstorm's import instructions to load the SNOMED data.

### 3. Run the Agent

**Option A: Simulate a patient conversation**
If number of conversation turns and persona_type are not passed in, then it defaults to n=10 turns and persona type of "diagnostic_clarity_seeker". Valid persona types are:
* diagnostic_clarity_seeker
* holistic_integrative
* prevention_maximizer
* qol_optimizer
* safety_first_conservative
```bash
cd conversation_llm_v3
python run_conversation.py -n <num_turns> -p <persona_type>
```

**Option B: Interactive frontend (talk to the agent yourself)**
```bash
cd conversation_llm_v3
streamlit run frontend.py
```

Plots and metrics from the paper can be reproduced by downloading the conversation data from https://drive.google.com/file/d/1Ramoy0XEGNuU6sqj9kC4sQv8HG_oB_12/view?usp=sharing and placing it at `CT/conversation_llm_v3/outputs` and then running the `CT/conversation_llm_v3/data_analysis.ipynb` file.

---

## 🔄 Regenerating Artifacts (Advanced)

### Pre-computed Artifacts Location

| Artifact | Path | Size | Regeneration Time |
|----------|------|------|-------------------|
| Schematized Trials | `clinical_trial_characteristics/output/trial_schematization_max_depth/` | ~120 MB | ~10 hours |
| Patient Preferences | `clinical_trial_characteristics/patient_preference/outputs/sigir_20141/` | ~6 MB | < 1 hour |

**⚠️ You do NOT need to regenerate these unless you modify the schematization logic or want to ingest new trial data.**

### Trial Schematization Pipeline

**Input**: Raw trial JSON from `trial_data/` directory  
**Output**: Structured trial facts in `clinical_trial_characteristics/output/trial_schematization_max_depth/`

```bash
# Stage 1: Schematize trials (map to canonical variables, extract structured facts)
cd clinical_trial_characteristics
python trial_schematization_full_1109.py --azure-api-base <your_deployment_endpoint>
# Takes: trial_data from sigir-20141/<trial_id>.json
# Outputs: schematized trials

# Stage 2: Entailment expansion (infer additional facts via implications & rules)
python trial_entailment_11_22.py
# Inputs: Outputs from Stage 1
# Outputs: Enriched facts with implications/entailments
```

**Expected runtime**: ~10 hours
**Disk space**: ~120 MB output

### Patient Preference Schematization Pipeline

**Input**: Patient note (from SIGIR)
**Output**: Structured preferences in `clinical_trial_characteristics/patient_preference/outputs/sigir_20141/`

For stage 2, the input and output paths can be modified for the other patient personas by simply switching the name "diagnostic_clarity_seeker" with the appropriate persona name ("holistic_integrative", "prevention_maximizer", etc.).

```bash
cd clinical_trial_characteristics/patient_preference
# Stage 1: Extract and schematize preferences
python run_patient_preference.py --azure-api-base <your_deployment_endpoint>
# Outputs: raw preference schematizations

# Stage 2: Entailment expansion (infer implied preferences)
python patient_preference_entailment.py --input outputs/sigir_20141/diagnostic_clarity_seeker.json --output outputs/sigir_20141/diagnostic_clarity_seeker_entailed.json --azure-api-base <your_deployment_endpoint>
# Outputs: enriched preferences with implications
```

**Expected runtime**: < 1 hour  
**Disk space**: ~6 MB output

---

## 🧪 Evaluation & Baselines

Baseline methods and evaluation scripts are in `CT/baseline/`:

- `evaluate_ranking.py`: Evaluate trial ranking quality
- `evaluate_ranking_reranker.py`: Evaluate reranking approaches
- Baseline models and results in `baseline/output/`

Run evaluation:
```bash
cd baseline
python evaluate_ranking.py
```

---

## 📖 Workflow Overview

### 1. Trial Schematization (One-time)
```
Raw Trial Text (trial_data/)
    ↓
trial_schematization_full_1109.py
    ├─ Extract structured facts (inclusion/exclusion criteria, procedures, etc.)
    ├─ Map to canonical SNOMED variables
    └─ Output: schematized trials
    ↓
trial_entailment_11_22.py
    ├─ Apply implication rules
    ├─ Infer transitive relationships
    └─ Final: enriched trial knowledge graph
    ↓
Output: clinical_trial_characteristics/output/trial_schematization_max_depth_all/
```

### 2. Patient Preference Schematization (One-time)
```
Patient Preference Text (from TREC data)
    ↓
run_patient_preference.py
    ├─ Extract stated preferences
    ├─ Normalize to canonical forms
    └─ Output: schematized preferences
    ↓
patient_preference_entailment.py
    ├─ Infer implied preferences
    └─ Final: enriched preference graph
    ↓
Output: clinical_trial_characteristics/patient_preference/outputs/sigir_20141/
```

### 3. Conversational Agent (Runtime)
```
Patient (via CLI or API)
    ↓
conversation_llm_v3/run_conversation.py or frontend.py
    ├─ Load schematized trials
    ├─ Load patient preferences
    ├─ Select next diagnostic question (entropy-based)
    ├─ Update patient state
    └─ Rank/filter eligible trials
    ↓
Output: Trial recommendations + conversation log at conversation_llm_v3/outputs
```

---

## 📊 Data Formats

### Trial Schematization Output
```json
{
  "trial_id": "NCT00000369",
  "families": {
    "primary_goal": {
        "trial_helps_prevent_heart_disease_inthefuture": {
            "conceptId": "56265001",
            "preferred_term": "Heart disease",
            "is_original": true,
            "template": "trial_helps_prevent_{entity_canonical_form}_{timeframe}",
            "timeframe": "inthefuture",
            "entity_canonical_form": "heart_disease"
        },
        ...
    },
    ...
  },
  "stats": {
    "primary_goal": {
      "total_variables": 1,
      "original_variables": 1,
      "entailed_variables": 1
    },
    ...
  }
}
```

### Patient Preference Output
```json
{
    "primary_goal": [
        {
            "template": "trial_helps_diagnose_{entity_canonical_form}_{timeframe}",
            "instantiation": "trial_helps_diagnose_acute_coronary_syndrome_now",
            "entity_canonical_form": "acute_coronary_syndrome",
            "rationale": "My top priority is to establish whether my chest pain is due to acute coronary syndrome. I need diagnostic certainty to understand the root cause and make informed decisions about further treatment.",
            "conceptID": "394659003",
            "preference_label": 1,
            "timeframe": "now",
            "likelihood": "unknown",
            "entailed_schemas": [
                {
                    "entailed_schema": "trial_helps_diagnose_injury_of_intrathoracic_organ_now",
                    "conceptID": "733217006",
                    "term": "Injury of intrathoracic organ",
                    "relation": "ancestor",
                    "score": 3,
                    "reasoning": "Covers injuries to intrathoracic organs, which includes the heart, but is too broad and includes trauma, not specific to acute coronary syndrome or its diagnostic context."
                },
                ...
            ]
        },
        ...
    ],
    "secondary_goal": [...],
    "endpoint": [...],
    "beneficial_effect": [...],
    "adverse_effect": [...],
    "active_intervention": [...],
    "comparator_intervention": [...]
}
```

---

## 🚨 Troubleshooting

| Issue | Solution |
|-------|----------|
| Snowstorm not running | Ensure Docker is installed and running; follow https://github.com/IHTSDO/snowstorm/blob/master/docs/using-docker.md |
| LLM API errors during schematization | Check OPENAI_ENDPOINT and OPENAI_API_KEY environment variables are set correctly |
| Missing SNOMED data | Download and import SNOMED CT release via Snowstorm (see Quick Start step 2) |
