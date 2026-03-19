import streamlit as st
import pandas as pd
import joblib
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Disease Predictor", page_icon="🏥", layout="centered")

# --- LOAD MODEL & SYMPTOMS ---
@st.cache_resource # This caches the model so it doesn't reload on every click
def load_data():
    model_path = os.path.join("saved_model", "disease_model_final.pkl")
    data_path = "Training.csv"

    try:
        # Load Model
        model = joblib.load(model_path)
        
        # Load Data to get Symptom Names
        df = pd.read_csv(data_path)
        if 'Unnamed: 133' in df.columns:
            df = df.drop('Unnamed: 133', axis=1)
        
        # Get exact symptom list from columns
        symptom_list = df.drop("prognosis", axis=1).columns.tolist()
        
        # Make symptoms readable (replace underscores with spaces)
        # We store a dictionary to map "Readable Name" -> "Column_Name"
        readable_symptom_map = {s.replace("_", " ").title(): s for s in symptom_list}
        
        return model, readable_symptom_map
        
    except Exception as e:
        st.error(f"Error loading files: {e}")
        return None, None

model, symptom_map = load_data()

# --- THE UI ---
st.title("🏥 AI Disease Predictor")
st.write("Select your symptoms below to get a diagnosis.")

if symptom_map:
    # Dropdown to select symptoms (Multi-select)
    selected_symptoms = st.multiselect(
        "What are your symptoms?",
        options=list(symptom_map.keys()), # Show readable names
        placeholder="Type to search symptoms..."
    )

    # Predict Button
    if st.button("Analyze Symptoms"):
        if not selected_symptoms:
            st.warning("Please select at least one symptom.")
        else:
            # 1. Create a zero-filled vector for all 132 symptoms
            # (We use the internal column names from our map)
            input_vector = {col: 0 for col in symptom_map.values()}
            
            # 2. Mark selected symptoms as 1
            for s in selected_symptoms:
                internal_name = symptom_map[s]
                input_vector[internal_name] = 1
            
            # 3. Convert to DataFrame
            # (We must use the values of the map to ensure correct column order)
            input_df = pd.DataFrame([input_vector])
            
            # 4. Predict
            try:
                prediction = model.predict(input_df)[0]
                probabilities = model.predict_proba(input_df)
                confidence = probabilities.max()

                # 5. Display Result
                st.success("Analysis Complete")
                st.subheader(f"Predicted Disease: **{prediction}**")
                st.write(f"Confidence Level: **{confidence * 100:.2f}%**")
                
                # Optional: Show a warning for low confidence
                if confidence < 0.5:
                    st.warning("⚠️ The confidence is low. Please consult a doctor for an accurate diagnosis.")
                else:
                    st.info("ℹ️ This is an AI prediction and not a substitute for professional medical advice.")
                    
            except Exception as e:
                st.error(f"Prediction Error: {e}")

else:
    st.error("Could not load symptoms. Please check if 'Training.csv' is in the folder.")