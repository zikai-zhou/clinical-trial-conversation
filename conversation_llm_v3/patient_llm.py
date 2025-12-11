class PatientLLM:
    def __init__(self, patient_desc, pref_schema_str, persona):
        self.patient_desc = patient_desc
        self.schema_str = pref_schema_str
        # 1. Format Lists for Readability
        self.core_values_str = ", ".join(persona.get('core_values', []))
        
        # 2. Extract All Fields with Defaults
        self.user_type_name = persona.get('user_type_name', 'Unknown Type')
        self.risk_tolerance = persona.get('risk_tolerance', 'Moderate')
        self.time_orientation = persona.get('time_orientation', 'Balanced')
        self.decision_style = persona.get('decision_style', 'Balanced')
        self.info_prefs = persona.get('information_preferences', 'Standard')
        self.intervention_prefs = persona.get('intervention_preferences', 'Neutral')
        self.trust_orientation = persona.get('trust_orientation', 'Neutral')
        with open("prompts/patient_llm.txt", "r") as f:
            self.prompt_template = f.read()

    def query(self, engine, formatted_history, question):
        """
        Simulates a patient response based on the current conversation state.
        
        Args:
            engine: The LLM inference engine object (must be callable).
            formatted_history (str): The dialogue transcript so far.
            question (str): The new question from the Coordinator.
        """
        
        # 1. Fill the Template
        # Note: Ensure these placeholders match exactly what is in your patient_llm.txt
        prompt = self.prompt_template\
            .replace("{patient_description}", self.patient_desc)\
            .replace("{patient_preference_entities}", self.schema_str)\
            .replace("{user_type_name}", self.user_type_name)\
            .replace("{core_values}", self.core_values_str)\
            .replace("{risk_tolerance}", self.risk_tolerance)\
            .replace("{time_orientation}", self.time_orientation)\
            .replace("{decision_style}", self.decision_style)\
            .replace("{information_preferences}", self.info_prefs)\
            .replace("{intervention_preferences}", self.intervention_prefs)\
            .replace("{trust_orientation}", self.trust_orientation)\
            .replace("{formatted_history}", formatted_history)\
            .replace("{question}", question)

        # 2. Call Inference Engine
        try:
            # Assuming engine(...) returns a list of choices/strings
            response = engine(prompt)[0]
            
            # 3. Clean up Response
            cleaned = response.strip().strip('"')
            
            # Remove common hallucinations if the LLM acts like a script
            for prefix in ["User:", "Patient:", "Me:", "Response:"]:
                if cleaned.startswith(prefix):
                    cleaned = cleaned.replace(prefix, "", 1).strip()
            
            return cleaned
            
        except Exception as e:
            print(f"Error in patient simulation: {e}")
            return "I'm sorry, I'm having trouble understanding. Could you say that again?"