import streamlit as st
import pandas as pd
import joblib
import os

# Import report explainer logic
from report_explainer.report_parser import extract_text, clean_text
from report_explainer.medical_explainer import analyze_text, generate_summary

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="PredictoAI", page_icon="🏥", layout="wide")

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

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("🏥 PredictoAI")
page = st.sidebar.radio("Go to", ["🦠 Disease Predictor", "📄 Medical Report Explainer"])

# ─────────────────────────────────────────────────────────
# PAGE 1: DISEASE PREDICTOR
# ─────────────────────────────────────────────────────────
if page == "🦠 Disease Predictor":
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

# ─────────────────────────────────────────────────────────
# PAGE 2: REPORT EXPLAINER
# ─────────────────────────────────────────────────────────
elif page == "📄 Medical Report Explainer":
    st.title("📄 AI Medical Report Explainer")
    st.write("Upload your blood test, lab report, or scan result. Our AI will extract the values and explain them in simple language.")

    uploaded_file = st.file_uploader("Upload Medical Report", type=["pdf", "png", "jpg", "jpeg"])

    if uploaded_file is not None:
        with st.spinner("Extracting and analyzing report..."):
            try:
                # 1. Extract Text
                file_bytes = uploaded_file.read()
                raw_text = extract_text(file_bytes, uploaded_file.name)
                clean_txt = clean_text(raw_text)
                
                # 2. Analyze Text
                results = analyze_text(clean_txt)
                summary = generate_summary(results)

                st.success("Analysis Complete!")

                # --- SUMMARY METRICS ---
                st.subheader("📊 Summary")
                col1, col2 = st.columns(2)
                col1.metric("Total Parameters Found", summary["total"])
                
                # Status logic for metrics
                abnormal_color = "normal" if summary["abnormal"] == 0 else "inverse"
                col2.metric("Abnormal Parameters", summary["abnormal"], delta_color=abnormal_color)

                if summary["overall_color"] == "success":
                    st.success(summary["overall"] + " - " + summary["message"])
                elif summary["overall_color"] == "warning":
                    st.warning(summary["overall"] + " - " + summary["message"])
                else:
                    st.error(summary["overall"] + " - " + summary["message"])

                st.divider()

                # --- PARAMETER BREAKDOWN ---
                st.subheader("🔍 Parameter Breakdown")
                
                if summary["total"] == 0:
                    st.info("No recognized medical parameters found in this document.")
                else:
                    for r in results:
                        with st.expander(f"{r['name']}: {r['value']} {r['unit']} ({r['status']})"):
                            st.write(f"**Normal Range:** {r['normal_range']} {r['unit']}")
                            
                            # Give a colored badge for status
                            if r['color'] == 'success':
                                st.success("Status: Normal")
                            elif r['color'] == 'warning':
                                st.warning("Status: Borderline")
                            elif r['color'] == 'danger':
                                st.error(f"Status: {r['status']}")
                            else:
                                st.info(f"Status: {r['status']}")
                                
                            st.write(f"**Explanation:** {r['explanation']}")
                            st.write(f"**Suggestion:** {r['suggestion']}")

            except Exception as e:
                st.error(f"An error occurred while processing the file: {e}")