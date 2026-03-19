import pandas as pd

# Path to your file
filepath =r"C:\Users\darsh\OneDrive\Desktop\disease symptoms table\health_dataset.csv"

# Read CSV with correct encoding
df = pd.read_csv(filepath, encoding="latin1")

print("Data loaded successfully!")
print(df.head(5))   # show first 20 rows
print(df.shape)
