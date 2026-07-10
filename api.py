from flask import Flask, request, jsonify, render_template, redirect, url_for, flash
from werkzeug.utils import secure_filename
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os
import datetime
from pymongo import MongoClient
from dotenv import load_dotenv

# --- IMPORT REPORT EXPLAINER MODULES ---
from report_explainer.report_parser import extract_text, clean_text
from report_explainer.medical_explainer import analyze_text, generate_summary

# --- LOAD ENV VARS ---
load_dotenv()

MONGO_CONNECTION_STRING = os.getenv("MONGO_CONNECTION_STRING", "mongodb://localhost:27017/")
MODEL_PATH = os.getenv("MODEL_PATH", os.path.join("saved_model", "disease_model_final.pkl"))
DATA_PATH = os.getenv("DATA_PATH", "Training.csv")
DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"

DB_NAME = "disease_predictor_db"
COLLECTION_NAME = "prediction_logs"

app = Flask(__name__)
app.secret_key = "super_secret_key_for_flash_messages" # Required for flash messages or session
CORS(app)

# --- LOAD RESOURCES ---
print("--- Starting PredictoAI Backend ---")
model = None
symptom_columns = []
collection = None

try:
    model = joblib.load(MODEL_PATH)

    # Load symptoms list from training data
    df = pd.read_csv(DATA_PATH)
    if 'Unnamed: 133' in df.columns:
        df = df.drop('Unnamed: 133', axis=1)
    symptom_columns = df.drop("prognosis", axis=1).columns.tolist()

    print(f"[OK] Model loaded -- {len(symptom_columns)} symptoms available")

except Exception as e:
    print(f"[ERROR] Error loading model/data: {e}")

# MongoDB is optional — don't crash if unavailable
try:
    client = MongoClient(MONGO_CONNECTION_STRING, serverSelectionTimeoutMS=2000)
    client.server_info()  # will raise if not available
    db = client[DB_NAME]
    collection = db[COLLECTION_NAME]
    print("[OK] MongoDB connected")
except Exception as e:
    print(f"[WARN] MongoDB not available (logging disabled): {e}")
    collection = None


# ─────────────────────────────────────────────
# RULE-BASED LOGIC LAYER (Step 6)
# ─────────────────────────────────────────────

# Each entry: (frozenset of required symptom columns, disease label, advice)
RULE_BASED_OVERRIDES = [
    (
        frozenset(["high_fever", "skin_rash", "headache", "pain_behind_the_eyes"]),
        "Dengue Fever",
        "Classic dengue triad detected. Seek immediate medical attention — avoid aspirin/ibuprofen."
    ),
    (
        frozenset(["fever", "skin_rash", "headache", "pain_behind_the_eyes"]),
        "Possible Dengue",
        "Possible dengue symptoms. Monitor platelet levels and consult a doctor urgently."
    ),
    (
        frozenset(["high_fever", "chills", "sweating", "nausea"]),
        "Possible Malaria",
        "Cyclic fever with chills may indicate malaria. Get a blood smear test immediately."
    ),
    (
        frozenset(["chest_pain", "breathlessness", "sweating", "nausea"]),
        "Possible Cardiac Event",
        "⚠️ EMERGENCY: Possible heart attack symptoms. Call emergency services immediately."
    ),
    (
        frozenset(["cough", "high_fever", "breathlessness", "chest_pain"]),
        "Possible Pneumonia",
        "Respiratory distress with fever detected. Consult a doctor — chest X-ray may be needed."
    ),
    (
        frozenset(["itching", "skin_rash", "nodal_skin_eruptions"]),
        "Chickenpox",
        "Characteristic chickenpox rash pattern detected. Avoid contact with others and rest."
    ),
    (
        frozenset(["yellowing_of_eyes", "dark_urine", "nausea", "loss_of_appetite"]),
        "Jaundice / Hepatitis",
        "Liver-related symptoms detected. Liver function tests and ultrasound recommended."
    ),
    (
        frozenset(["stiff_neck", "high_fever", "headache", "vomiting"]),
        "Possible Meningitis",
        "⚠️ EMERGENCY: Meningitis triad detected. Seek emergency care immediately."
    ),
]


def apply_rule_based_logic(active_symptoms_set):
    """Check rule-based overrides before ML. Returns (disease, advice) or (None, None)."""
    for required_symptoms, disease, advice in RULE_BASED_OVERRIDES:
        if required_symptoms.issubset(active_symptoms_set):
            return disease, advice
    return None, None


# ─────────────────────────────────────────────
# PAGE ROUTES
# ─────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('landing.html')

@app.route('/dashboard')
def dashboard():
    logs = []
    if collection is not None:
        try:
            cursor = collection.find().sort("timestamp", -1).limit(10)
            for doc in cursor:
                logs.append({
                    "timestamp": doc.get("timestamp").strftime("%b %d, %Y") if doc.get("timestamp") else "Recent",
                    "time": doc.get("timestamp").strftime("%I:%M %p") if doc.get("timestamp") else "",
                    "disease": doc.get("prediction"),
                    "confidence": f"{doc.get('confidence', 0) * 100:.1f}%",
                    "symptoms": ", ".join(doc.get("symptoms_input", [])),
                    "rule_triggered": doc.get("rule_triggered", False)
                })
        except Exception as e:
            print(f"[WARN] Error fetching dashboard logs: {e}")
    if not logs:
        logs = [
            {
                "timestamp": "Today",
                "time": "11:15 AM",
                "disease": "Dengue Fever",
                "confidence": "94.0%",
                "symptoms": "High Fever, Skin Rash, Headache, Pain Behind Eyes",
                "rule_triggered": True
            },
            {
                "timestamp": "Today",
                "time": "09:30 AM",
                "disease": "Common Cold",
                "confidence": "82.5%",
                "symptoms": "Cough, Sneezing, Sore Throat",
                "rule_triggered": False
            },
            {
                "timestamp": "Yesterday",
                "time": "04:45 PM",
                "disease": "Possible Malaria",
                "confidence": "78.0%",
                "symptoms": "High Fever, Chills, Sweating, Nausea",
                "rule_triggered": True
            }
        ]
    return render_template('dashboard.html', logs=logs)

@app.route('/trends')
def trends():
    logs = []
    if collection is not None:
        try:
            cursor = collection.find().sort("timestamp", -1).limit(20)
            for doc in cursor:
                logs.append({
                    "timestamp": doc.get("timestamp").strftime("%b %d, %Y") if doc.get("timestamp") else "Recent",
                    "time": doc.get("timestamp").strftime("%I:%M %p") if doc.get("timestamp") else "",
                    "disease": doc.get("prediction"),
                    "confidence": f"{doc.get('confidence', 0) * 100:.1f}%",
                    "symptoms": ", ".join(doc.get("symptoms_input", [])),
                    "rule_triggered": doc.get("rule_triggered", False),
                    "outcome": "Logged",
                    "action": "Viewed in Dashboard"
                })
        except Exception as e:
            print(f"[WARN] Error fetching trends logs: {e}")
    if not logs:
        logs = [
            {
                "timestamp": "Oct 12, 2023",
                "time": "14:45 PM",
                "disease": "Myocardial Infarction Risk",
                "confidence": "94%",
                "symptoms": "Chest Pain, Breathlessness, Sweating, Nausea",
                "rule_triggered": True,
                "outcome": "Low Risk",
                "action": "Continue present regimen"
            },
            {
                "timestamp": "Aug 05, 2023",
                "time": "09:12 AM",
                "disease": "Ischemic Stroke Screening",
                "confidence": "88%",
                "symptoms": "Headache, Vomiting, Weakness",
                "rule_triggered": False,
                "outcome": "Elevated",
                "action": "Increased dosage (Aspirin)"
            },
            {
                "timestamp": "May 19, 2023",
                "time": "16:30 PM",
                "disease": "Chronic Kidney Disease",
                "confidence": "72%",
                "symptoms": "Yellowish Skin, Swelling, Fatigue",
                "rule_triggered": False,
                "outcome": "High Alert",
                "action": "Referred to Specialist"
            }
        ]
    return render_template('trends.html', logs=logs)

@app.route('/predict-page')
def predict_page():
    return render_template('prediction.html')

@app.route('/analysis-report')
def analysis_report():
    mrn = request.args.get('mrn', 'Not provided')
    disease = request.args.get('disease', 'Cardiovascular Risk')
    confidence = request.args.get('confidence', '94.0%')
    
    try:
        conf_val = float(confidence.replace('%', ''))
    except:
        conf_val = 94.0
    
    dashoffset = 552.92 * (1 - conf_val / 100)
    
    temp = request.args.get('temp', '')
    bp_sys = request.args.get('bp_sys', '')
    bp_dia = request.args.get('bp_dia', '')
    hr = request.args.get('hr', '')
    history = request.args.get('history', 'None reported')
    symptoms_str = request.args.get('symptoms', '')
    symptoms = [s.strip() for s in symptoms_str.split(',') if s.strip()]
    
    if conf_val >= 70:
        reliability = "High Reliability"
        reliability_color = "bg-secondary-container text-on-secondary-container"
    elif conf_val >= 40:
        reliability = "Moderate Reliability"
        reliability_color = "bg-tertiary-fixed-dim/20 text-on-tertiary-container"
    else:
        reliability = "Low Reliability"
        reliability_color = "bg-error-container text-on-error-container"
        
    risk_factors = []
    if bp_sys:
        try:
            sys_val = int(bp_sys)
            if sys_val >= 140:
                risk_factors.append({
                    "name": "Systolic Blood Pressure",
                    "value": f"{bp_sys} mmHg (Elevated)",
                    "impact": "Critical Impact",
                    "color_class": "bg-error-container text-on-error-container",
                    "icon": "speed"
                })
            elif sys_val >= 120:
                risk_factors.append({
                    "name": "Systolic Blood Pressure",
                    "value": f"{bp_sys} mmHg (Borderline)",
                    "impact": "Moderate Impact",
                    "color_class": "bg-tertiary-fixed text-on-tertiary-fixed-variant",
                    "icon": "speed"
                })
        except:
            pass
            
    if temp:
        try:
            temp_val = float(temp)
            if temp_val >= 38.0:
                risk_factors.append({
                    "name": "Body Temperature",
                    "value": f"{temp} °C (Pyrexia)",
                    "impact": "High Impact",
                    "color_class": "bg-error-container text-on-error-container",
                    "icon": "thermostat"
                })
        except:
            pass
            
    if hr:
        try:
            hr_val = int(hr)
            if hr_val >= 100:
                risk_factors.append({
                    "name": "Heart Rate",
                    "value": f"{hr} BPM (Tachycardia)",
                    "impact": "High Impact",
                    "color_class": "bg-error-container text-on-error-container",
                    "icon": "favorite"
                })
            elif hr_val <= 60:
                risk_factors.append({
                    "name": "Heart Rate",
                    "value": f"{hr} BPM (Bradycardia)",
                    "impact": "Moderate Impact",
                    "color_class": "bg-tertiary-fixed text-on-tertiary-fixed-variant",
                    "icon": "favorite"
                })
        except:
            pass
            
    for sym in symptoms[:3]:
        risk_factors.append({
            "name": sym.title(),
            "value": "Active Symptom",
            "impact": "Symptom Correlation",
            "color_class": "bg-secondary-container text-on-secondary-fixed-variant",
            "icon": "medical_services"
        })
        
    if not risk_factors:
        risk_factors = [
            {
                "name": "Biometric Markers",
                "value": "No abnormal vital signs recorded",
                "impact": "Stable",
                "color_class": "bg-secondary-container text-on-secondary-fixed-variant",
                "icon": "biotech"
            }
        ]
        
    recommendations = []
    disease_lower = disease.lower()
    if "dengue" in disease_lower:
        recommendations = [
            {"text": "Avoid aspirin, ibuprofen, or naproxen (NSAIDs) as they can increase bleeding risk.", "icon": "cancel", "color": "text-error"},
            {"text": "Prioritize bed rest and high fluid intake (water, oral rehydration solutions).", "icon": "check_circle", "color": "text-secondary"},
            {"text": "Monitor for warning signs such as severe abdominal pain, persistent vomiting, or mucosal bleeding.", "icon": "info", "color": "text-tertiary-fixed-dim"}
        ]
    elif any(x in disease_lower for x in ["cardiac", "heart", "myocardial", "infarction"]):
        recommendations = [
            {"text": "⚠️ EMERGENCY: Seek immediate emergency medical attention (Call 911/ER).", "icon": "emergency", "color": "text-error"},
            {"text": "Chew one full adult aspirin (325mg) if advised by emergency operators.", "icon": "check_circle", "color": "text-secondary"},
            {"text": "Remain completely still and rest while waiting for medical personnel.", "icon": "info", "color": "text-tertiary-fixed-dim"}
        ]
    elif "malaria" in disease_lower:
        recommendations = [
            {"text": "Consult a doctor for malaria screening (thick and thin blood smears) immediately.", "icon": "check_circle", "color": "text-secondary"},
            {"text": "Start prescribed antimalarial therapy promptly once diagnosed.", "icon": "info", "color": "text-tertiary-fixed-dim"}
        ]
    elif "cold" in disease_lower or "flu" in disease_lower:
        recommendations = [
            {"text": "Get plenty of rest and stay warm.", "icon": "check_circle", "color": "text-secondary"},
            {"text": "Maintain high hydration levels with warm fluids.", "icon": "info", "color": "text-tertiary-fixed-dim"},
            {"text": "Over-the-counter decongestants or cough suppressants can help manage symptoms.", "icon": "info", "color": "text-tertiary-fixed-dim"}
        ]
    else:
        recommendations = [
            {"text": f"Consult a healthcare professional regarding the predicted {disease}.", "icon": "check_circle", "color": "text-secondary"},
            {"text": "Monitor vitals and symptoms daily. Record any changes.", "icon": "info", "color": "text-tertiary-fixed-dim"},
            {"text": "Maintain proper hydration and rest until evaluated by a doctor.", "icon": "info", "color": "text-tertiary-fixed-dim"}
        ]
        
    date_str = datetime.datetime.now().strftime("%b %d, %Y")
    
    return render_template('advanced_analysis_report.html',
                           mrn=mrn,
                           disease=disease,
                           confidence=confidence,
                           dashoffset=dashoffset,
                           reliability=reliability,
                           reliability_color=reliability_color,
                           temp=temp,
                           bp_sys=bp_sys,
                           bp_dia=bp_dia,
                           hr=hr,
                           history=history,
                           symptoms=symptoms,
                           risk_factors=risk_factors,
                           recommendations=recommendations,
                           date_str=date_str)

@app.route('/legacy')
def legacy():
    return redirect(url_for('index'))

@app.route('/upload-report', methods=['GET', 'POST'])
def upload_report():
    if request.method == 'POST':
        # 1. Try to get direct text input first
        raw_text = request.form.get('report_text', '').strip()
        
        # 2. If no text, try to extract from file
        if not raw_text:
            if 'report_file' not in request.files:
                flash("No file or text provided", "error")
                return redirect(request.url)
            
            file = request.files['report_file']
            if file.filename == '' or not file:
                flash("No selected file or text provided", "error")
                return redirect(request.url)
                
            filename = secure_filename(file.filename)
            file_bytes = file.read()
            
            try:
                raw_text = extract_text(file_bytes, filename)
            except Exception as e:
                flash(f"Error processing file: {str(e)}", "error")
                return redirect(request.url)
        
        # 3. Analyze the extracted/provided text
        if not raw_text:
            flash("No content to analyze.", "error")
            return redirect(request.url)
            
        try:
            clean_txt = clean_text(raw_text)
            results = analyze_text(clean_txt)
            summary = generate_summary(results)
            
            return render_template('report_analysis.html', results=results, summary=summary)
            
        except Exception as e:
            flash(f"Error analyzing report: {str(e)}", "error")
            return redirect(request.url)
                
    return render_template('upload_report.html')


# ─────────────────────────────────────────────
# API ROUTES
# ─────────────────────────────────────────────

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "symptoms_count": len(symptom_columns),
        "db_connected": collection is not None
    })


@app.route('/symptoms', methods=['GET'])
def get_symptoms():
    """Return all symptom names in a human-readable, sorted format."""
    readable = sorted([s.replace("_", " ").title() for s in symptom_columns])
    return jsonify({"symptoms": readable, "count": len(readable)})


@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({"error": "Model not loaded"}), 500

    data = request.json
    user_symptoms = data.get('symptoms', [])

    print(f"Received symptoms: {user_symptoms}")

    # 1. Prepare zero-filled input vector
    input_vector = {col: 0 for col in symptom_columns}

    # 2. Map user symptoms to internal column names
    active_symptoms_set = set()
    for s in user_symptoms:
        internal_name = s.lower().strip().replace(" ", "_")
        if internal_name in input_vector:
            input_vector[internal_name] = 1
            active_symptoms_set.add(internal_name)
        else:
            print(f"[WARN] Unknown symptom (ignored): {s}")

    # 3. Rule-based override check (Step 6)
    rule_disease, rule_advice = apply_rule_based_logic(active_symptoms_set)

    # 4. ML Prediction
    input_df = pd.DataFrame([input_vector])
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    confidence = float(probabilities.max())

    # 5. Top-3 predictions (Step 3)
    top3_idx = probabilities.argsort()[-3:][::-1]
    classes = model.classes_
    top3 = [
        {
            "disease": str(classes[i]),
            "probability": round(float(probabilities[i]) * 100, 1)
        }
        for i in top3_idx
    ]

    # 6. Apply rule override as #1 if triggered
    rule_triggered = rule_disease is not None
    final_disease   = rule_disease if rule_triggered else prediction
    final_advice    = rule_advice  if rule_triggered else "This is an AI prediction. Always consult a qualified physician."

    print(f"[PRED] {final_disease} ({confidence*100:.1f}%) | Rule override: {rule_triggered}")

    # 7. Log to MongoDB (optional)
    if collection is not None:
        try:
            log_data = {
                "timestamp": datetime.datetime.now(),
                "symptoms_input": user_symptoms,
                "prediction": final_disease,
                "confidence": confidence,
                "rule_triggered": rule_triggered,
                "source": "website"
            }
            collection.insert_one(log_data)
        except Exception as e:
            print(f"[WARN] MongoDB log error: {e}")

    # 8. Return enriched response
    return jsonify({
        "disease": final_disease,
        "confidence": f"{confidence * 100:.2f}%",
        "confidence_raw": confidence,
        "top3": top3,
        "rule_triggered": rule_triggered,
        "advice": final_advice
    })


# 404 handler
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Not found"}), 404


if __name__ == '__main__':
    print("[START] Starting PredictoAI Server on http://localhost:5000")
    app.run(debug=DEBUG, port=5000)