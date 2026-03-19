import pandas as pd
import os

# --- STEP 1: Load your source data into a DataFrame ---
# CORRECTED this line to be a simple, clean string
source_file_path =r"C:\Users\darsh\OneDrive\Desktop\disease symptoms table\data\completed_symptoms part 1.csv"
df = pd.read_csv(source_file_path)

# --- STEP 2: Define where you want to save the new file ---
folder_path = 'C:/Users/dranh/OneDrive/Desktop/disease symptoms/table/data'

# --- NEW LINE: Create the directory if it doesn't exist ---
# This is the main fix for your OSError
os.makedirs(folder_path, exist_ok=True)

file_path = os.path.join(folder_path, 'final_dataset.csv')

# --- STEP 3: Save the DataFrame to the new CSV file ---
df.to_csv(file_path, index=False)

print(f"Dataset saved successfully at: {file_path}")