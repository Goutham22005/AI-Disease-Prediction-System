import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib

# 1. Load your original files
features_df = pd.read_csv(r"C:\Users\darsh\OneDrive\Desktop\disease symptoms table\Train_model.py\X_features.csv", encoding='latin1')
# This is the only line that has changed 👇
target_df = pd.read_excel(r"C:\Users\darsh\OneDrive\Desktop\disease symptoms table\Train_model.py\y_target.xlsx") 

# 2. Combine them into a single DataFrame
combined_df = features_df.copy()
combined_df['target'] = target_df

# 3. Drop duplicate rows from the combined data
combined_df.drop_duplicates(inplace=True)
combined_df.dropna(inplace=True)
# 4. Separate them back into a clean, synchronized X and y
X = combined_df.drop('target', axis=1)
y = combined_df['target']


# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Train the model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Save the model
joblib.dump(model, "saved_model/disease_model.pk")

# Check the accuracy
accuracy = model.score(X_test, y_test)
print(f"Model trained successfully! Accuracy: {accuracy*100:.2f}%")