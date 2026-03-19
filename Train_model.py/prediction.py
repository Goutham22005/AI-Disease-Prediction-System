import pandas as pd
import joblib
import os
import warnings

# Suppress warnings for a cleaner interface
warnings.filterwarnings("ignore", category=UserWarning)

# --- CONFIGURATION ---
MODEL_PATH = os.path.join("saved_model", "disease_model_final.pkl")
TRAINING_DATA_PATH = "Training.csv" 
# ---------------------

def load_model_and_symptoms():
    """Loads the saved model and the list of symptom columns."""
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print(f"Error: Model file not found at {MODEL_PATH}")
        print("Please run 'train_model.py' first to create the model.")
        return None, None
    
    try:
        df = pd.read_csv(TRAINING_DATA_PATH)
        if 'Unnamed: 133' in df.columns:
            df = df.drop('Unnamed: 133', axis=1)
        symptom_columns = df.drop("prognosis", axis=1).columns.tolist()
    except FileNotFoundError:
        print(f"Error: {TRAINING_DATA_PATH} not found.")
        return None, None
        
    print("--- Disease Prediction Model Loaded ---")
    print(f"Model trained on {len(symptom_columns)} symptoms.")
    return model, symptom_columns

def print_all_symptoms(symptom_list):
    """Prints all available symptoms in a clean format."""
    print("\n--- Available Symptoms ---")
    # Replace underscores with spaces for readability
    readable_symptoms = [s.replace("_", " ") for s in symptom_list]
    
    # Print in 3 columns
    for i in range(0, len(readable_symptoms), 3):
        col1 = readable_symptoms[i]
        col2 = readable_symptoms[i+1] if (i+1) < len(readable_symptoms) else ""
        col3 = readable_symptoms[i+2] if (i+2) < len(readable_symptoms) else ""
        print(f"{col1:<30} | {col2:<30} | {col3}")
    print("--------------------------\n")

def get_symptoms_from_user(all_symptoms_list):
    """Asks the user to input their symptoms and returns the encoded vector."""
    
    patient_symptoms_vector = {symptom: 0 for symptom in all_symptoms_list}
    
    print("\nPlease enter your symptoms, one by one.")
    print("Type the symptom (e.g., 'cough' or 'joint pain') and press Enter.")
    print("Type 'list' to see all available symptoms.")
    print("When finished, just press Enter on an empty line.")
    
    while True:
        symptom = input("Symptom: ").strip().lower()
        
        if symptom == "":
            print("Finished collecting symptoms.")
            break
            
        # --- NEW FEATURE ---depre
        if symptom == "list":
            print_all_symptoms(all_symptoms_list)
            continue # Ask for a symptom again
        # -----------------
            
        cleaned_symptom = symptom.replace(" ", "_") 
        
        if cleaned_symptom in all_symptoms_list:
            patient_symptoms_vector[cleaned_symptom] = 1
            print(f"  > Added: {cleaned_symptom}")
        else:
            print(f"  > Warning: '{symptom}' (as '{cleaned_symptom}') is not a recognized symptom. It will be ignored.")
            
    patient_df = pd.DataFrame([patient_symptoms_vector])
    patient_df = patient_df[all_symptoms_list] 
    return patient_df

def main():
    model, all_symptoms = load_model_and_symptoms()
    if model is None:
        return 
    patient_vector = get_symptoms_from_user(all_symptoms)
    try:
        prediction = model.predict(patient_vector)
        probability = model.predict_proba(patient_vector)
        predicted_disease = prediction[0]
        confidence = probability.max()
        
        print("\n--- Prediction Result ---")
        print(f"Predicted Disease: {predicted_disease}")
        print(f"Confidence: {confidence * 100:.2f}%")
    except Exception as e:
        print(f"An error occurred during prediction: {e}")

if __name__ == "__main__":
    main()