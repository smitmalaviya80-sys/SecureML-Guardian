
from ucimlrepo import fetch_ucirepo
import pandas as pd

print("Downloading Phishing Websites Dataset...")

# Fetch UCI dataset ID 327
phishing = fetch_ucirepo(id=327)

# Get input features
X = phishing.data.features

# Get target labels
y = phishing.data.targets

# Combine features and labels
df = pd.concat([X, y], axis=1)

# Save dataset
df.to_csv("dataset/phishing_websites.csv", index=False)

print("\nDataset downloaded successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst Five Rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nTarget Distribution:")
print(y.value_counts())
