import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

print("--- Starting Model Training ---")

# --- 1. Load Training Data ---
try:
    train_df = pd.read_csv(r"C:\Users\darsh\Desktop\disease symptoms table\Train_model.py\Training.csv")
except Exception as e:
    print(f"Error: Could not read Training.csv.")
    print("Please make sure 'Training.csv' is in the same folder.")
    print(e)
    exit()

# --- THIS IS THE BUG FIX ---
# Drop the extra blank column if it exists to prevent errors
if 'Unnamed: 133' in train_df.columns:
    train_df = train_df.drop('Unnamed: 133', axis=1)
    print("Cleaned up an extra blank column from Training.csv")
# ----------------------------------------------------

# Separate features (X_train) and target (y_train)
X_train = train_df.drop("prognosis", axis=1)
y_train = train_df["prognosis"]

print(f"Loaded {X_train.shape[0]} training patients.")
print(f"Total symptoms: {X_train.shape[1]}")
print(f"Total unique diseases: {y_train.nunique()}")

# --- 2. Load Testing Data ---
try:
    test_df = pd.read_csv(r"C:\Users\darsh\Desktop\disease symptoms table\Train_model.py\Testing.csv")
except Exception as e:
    print(f"Error: Could not read Testing.csv.")
    print("Please make sure 'Testing.csv' is in the same folder.")
    print(e)
    exit()

# Separate features (X_test) and target (y_test)
X_test = test_df.drop("prognosis", axis=1)
y_test = test_df["prognosis"]

print(f"Loaded {X_test.shape[0]} testing patients.")

# --- 3. Train the RandomForest model ---
print("\nTraining the RandomForest model... (This may take a moment)")
model = RandomForestClassifier(n_estimators=100, random_state=42) 
model.fit(X_train, y_train) 
print("Model training complete.")

# --- 4. Evaluate the model ---
accuracy = model.score(X_test, y_test)
print(f"\n--- Model Evaluation ---")
print(f"ACCURACY ON TEST DATA: {accuracy * 100:.2f}%")

# --- 5. Save the trained model ---
output_dir = "saved_model"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

model_path = os.path.join(output_dir, "disease_model_final.pkl") 
joblib.dump(model, model_path)
print(f"\nModel saved successfully to {model_path}")