import pandas as pd

# Load dataset again (if not already loaded)
filepath = r"C:\Users\darsh\OneDrive\Desktop\disease symptoms table\data\completed_symptoms part 1.csv"
df = pd.read_csv(filepath, encoding="latin1")

print("Original shape:", df.shape)

# Step 1: Rename the first column if needed (make sure it's 'Disease')
df.rename(columns={df.columns[0]: "Disease"}, inplace=True)

# Step 2: Fill NaN values with 0 (means no symptom present)
df = df.fillna(0)

# Step 3: Create a binary dataset (1 = symptom present, 0 = not present)
for col in df.columns[1:]:
    df[col] = df[col].apply(lambda x: 0 if x == 0 else 1)

print("Preprocessed shape:", df.shape)
print(df.head(10))  # show first 10 rows after preprocessing
df.to_csv("processed_dataset.csv",index=False)
