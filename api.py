from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib
import os
import datetime
from pymongo import MongoClient

app = Flask(__name__)
CORS(app)

# --- CONFIGURATION ---
# 👇 REPLACE THIS WITH YOUR REAL CONNECTION STRING 👇
MONGO_CONNECTION_STRING = "mongodb://localhost:27017/"

DB_NAME = "disease_predictor_db"
COLLECTION_NAME = "prediction_logs"

MODEL_PATH = os.path.join("saved_model", "disease_model_final.pkl")
DATA_PATH = "Training.csv"

# --- LOAD RESOURCES ---
print("--- Starting Backend ---")
try:
    model = joblib.load(MODEL_PATH)
    
    # Load symptoms list
    df = pd.read_csv(DATA_PATH)
    if 'Unnamed: 133' in df.columns:
        df = df.drop('Unnamed: 133', axis=1)
    symptom_columns = df.drop("prognosis", axis=1).columns.tolist()
    
    # Connect to MongoDB
    client = MongoClient(MONGO_CONNECTION_STRING)
    db = client[DB_NAME]
    collection = db[COLLECTION_NAME]
    
    print("✅ Model and Database loaded successfully!")
    
except Exception as e:
    print(f"❌ Error loading resources: {e}")
    model = None

# --- API ROUTE ---
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    user_symptoms = data.get('symptoms', [])
    
    print(f"Received symptoms: {user_symptoms}")

    if not model:
        return jsonify({"error": "Model not loaded"}), 500
        
    # 1. Prepare Input
    input_vector = {col: 0 for col in symptom_columns}
    
    # 2. Fill inputs
    for s in user_symptoms:
        internal_name = s.lower().strip().replace(" ", "_")
        if internal_name in input_vector:
            input_vector[internal_name] = 1
            
    # 3. Predict
    input_df = pd.DataFrame([input_vector])
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)
    confidence = float(probabilities.max())
    
    # 4. Log to MongoDB
    try:
        log_data = {
            "timestamp": datetime.datetime.now(),
            "symptoms_input": user_symptoms,
            "prediction": prediction,
            "confidence": confidence,
            "source": "website"
        }
        collection.insert_one(log_data)
        print("✅ Logged prediction to MongoDB")
    except Exception as e:
        print(f"⚠️ MongoDB Error: {e}")

    # 5. Send Answer
    return jsonify({
        "disease": prediction,
        "confidence": f"{confidence * 100:.2f}%"
    })

if __name__ == '__main__':
    print("🚀 Starting Server with Database...")
    app.run(debug=True, port=5000)