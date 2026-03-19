import pandas as pd

# Step 1: Load the dataset
df = pd.read_csv( r"C:\Users\darsh\OneDrive\Desktop\disease symptoms table\processed_dataset.csv")

# Step 2: Split into features (X) and target (y)
X = df.drop(columns=["Disease"])   # all columns except 'disease'
y = df["Disease"]                  # only the 'disease' column

# Step 3: Show some output
print("✅ Dataset Loaded Successfully")
print("X (Features):")
print(X.head())

print("\n y (Target):")
print(y.head())

# Step 4: Save them separately (optional, but useful for clarity)
X.to_csv("X_features.csv", index=False)
y.to_csv("y_target.csv", index=False)

print("\n✅ Features and target have been saved as X_features.csv and y_target.csv")
