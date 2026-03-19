import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib

# Load binary features and target
X = pd.read_csv(r"C:\Users\darsh\OneDrive\Desktop\disease symptoms table\Train_model.py\X_features.csv")  # path from training folder to data folder
y = pd.read_csv(r"C:\Users\darsh\OneDrive\Desktop\disease symptoms table\Train_model.py\y_target.csv").squeeze()  # convert DataFrame to Series

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42
)

# Train the model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Save the trained model
joblib.dump(model, "saved_model/disease_model.pk")

# Optional: Print accuracy on test set
accuracy = model.score(X_test, y_test)
print(f"Model trained successfully! Accuracy: {accuracy*100:.2f}%")
