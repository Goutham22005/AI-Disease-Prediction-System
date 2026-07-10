import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import joblib
import os

print("=" * 60)
print("   PredictoAI -- Upgraded Model Training Script v2")
print("=" * 60)

# ----------------------------------------------------------------
# PATHS  (all resolved relative to this script's location)
# ----------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Training.csv and Testing.csv sit alongside this script
TRAIN_PATH = os.path.join(SCRIPT_DIR, "Training.csv")
TEST_PATH  = os.path.join(SCRIPT_DIR, "Testing.csv")

# saved_model/ is one level up (inside the main project folder)
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "..", "saved_model")
MODEL_FILE = os.path.join(OUTPUT_DIR, "disease_model_final.pkl")

# ----------------------------------------------------------------
# 1. LOAD TRAINING DATA
# ----------------------------------------------------------------
print("\n[1/5] Loading training data...")
try:
    train_df = pd.read_csv(TRAIN_PATH)
except FileNotFoundError:
    print("ERROR: Training.csv not found at:", TRAIN_PATH)
    exit(1)

if 'Unnamed: 133' in train_df.columns:
    train_df = train_df.drop('Unnamed: 133', axis=1)
    print("   Removed extra blank column.")

X_train = train_df.drop("prognosis", axis=1)
y_train = train_df["prognosis"]
print(f"   {X_train.shape[0]} training samples | "
      f"{X_train.shape[1]} symptom features | "
      f"{y_train.nunique()} unique diseases")

# ----------------------------------------------------------------
# 2. LOAD TEST DATA
# ----------------------------------------------------------------
print("\n[2/5] Loading test data...")
try:
    test_df = pd.read_csv(TEST_PATH)
except FileNotFoundError:
    print("ERROR: Testing.csv not found at:", TEST_PATH)
    exit(1)

if 'Unnamed: 133' in test_df.columns:
    test_df = test_df.drop('Unnamed: 133', axis=1)

X_test = test_df.drop("prognosis", axis=1)
y_test  = test_df["prognosis"]
print(f"   {X_test.shape[0]} test samples loaded.")

# ----------------------------------------------------------------
# 3. TRAIN MODEL  (Step 2: upgraded RF)
# ----------------------------------------------------------------
print("\n[3/5] Training RandomForest (200 trees, balanced weights)...")
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight='balanced',   # handles class imbalance
    n_jobs=-1                  # use all CPU cores
)
model.fit(X_train, y_train)
print("   Training complete.")

# ----------------------------------------------------------------
# 4. EVALUATE  (Steps 3 & 4: cross-val + Top-3 demo)
# ----------------------------------------------------------------
print("\n[4/5] Evaluating model...")

# 4a. Hold-out accuracy
test_accuracy = model.score(X_test, y_test)
print(f"\n   Hold-out Test Accuracy : {test_accuracy * 100:.2f}%")

# 4b. 5-fold cross-validation (Step 4)
print("   Running 5-fold cross-validation (may take a moment)...")
cv_scores = cross_val_score(model, X_train, y_train, cv=5, n_jobs=-1)
print(f"   CV Fold Scores : {[f'{s*100:.1f}%' for s in cv_scores]}")
print(f"   CV Mean Acc    : {cv_scores.mean()*100:.2f}% "
      f"+/- {cv_scores.std()*100:.2f}%")

# 4c. Top-3 demo on first test sample (Step 3)
sample_input = X_test.iloc[[0]]
true_label   = y_test.iloc[0]
probs        = model.predict_proba(sample_input)[0]
top3_idx     = probs.argsort()[-3:][::-1]
classes      = model.classes_

print(f"\n   Sample prediction (true label: '{true_label}'):")
for rank, idx in enumerate(top3_idx, 1):
    print(f"     #{rank}  {classes[idx]:<35}  {probs[idx]*100:.1f}%")

# ----------------------------------------------------------------
# 5. FEATURE IMPORTANCE  (Step 5)
# ----------------------------------------------------------------
print("\n[5/5] Top 20 most informative symptoms:")
importances = model.feature_importances_
feat_series = (
    pd.Series(importances, index=X_train.columns)
    .sort_values(ascending=False)
)

for i, (feat, score) in enumerate(feat_series.head(20).items(), 1):
    readable = feat.replace("_", " ").title()
    bar = "#" * int(score * 400)
    print(f"   {i:>2}. {readable:<30} {score:.4f}  {bar}")

low_imp = feat_series[feat_series < 0.001]
print(f"\n   NOTE: {len(low_imp)} symptoms have very low importance "
      f"(<0.1%) -- consider pruning them.")

# ----------------------------------------------------------------
# SAVE MODEL
# ----------------------------------------------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)
joblib.dump(model, MODEL_FILE)
print(f"\nDONE: Model saved --> {os.path.normpath(MODEL_FILE)}")
print("=" * 60)