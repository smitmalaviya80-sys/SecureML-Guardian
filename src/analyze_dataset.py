
import pandas as pd

# Load the real dataset
df = pd.read_csv("dataset/phishing_websites.csv")

print("========== DATASET ANALYSIS ==========")

# 1. Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# 2. Column names
print("\nColumns:")
print(df.columns.tolist())

# 3. Data types
print("\nData Types:")
print(df.dtypes)

# 4. Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 5. Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 6. Statistical information
print("\nStatistical Summary:")
print(df.describe())

# 7. Target column distribution
target_column = df.columns[-1]

print("\nTarget Column:")
print(target_column)

print("\nTarget Distribution:")
print(df[target_column].value_counts())

print("\nAnalysis Completed!")
