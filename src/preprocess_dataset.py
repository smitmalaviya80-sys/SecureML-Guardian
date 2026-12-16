
import os
import pandas as pd

from sklearn.model_selection import train_test_split

print("SECUREML GUARDIAN - DATA PREPROCESSING")

# 1. Load original dataset
df = pd.read_csv("dataset/phishing_websites.csv")

print("\nActual Column Names:")
print(df.columns.tolist())

print("\nOriginal Dataset:", df.shape)

# 2. Identify target
target_column = "Result"

if target_column not in df.columns:
    raise ValueError("Target column Result not found!")

# 3. Check original labels
print("\nOriginal Labels:")
print(df[target_column].value_counts())

if set(df[target_column].dropna().unique()) != {-1, 1}:
    raise ValueError("Unexpected target labels. Inspect the dataset.")

# 4. Check missing values
print("\nMissing Values:", df.isnull().sum().sum())

if df.isnull().sum().sum() > 0:
    df = df.dropna()

# 5. Remove exact duplicate rows
df = df.drop_duplicates()

# 6. Check conflicting labels for identical features
feature_columns = [
    col for col in df.columns if col != target_column
]

conflicts = (
    df.groupby(feature_columns, dropna=False)[target_column]
    .nunique()
)

if (conflicts > 1).any():
    raise ValueError(
        "Identical features have conflicting labels. "
        "Review these records before training."
    )

# 7. Remove repeated feature combinations
df = df.drop_duplicates(subset=feature_columns)

# 8. Separate features and labels
X = df[feature_columns].copy()
y = df[target_column].map({1: 0, -1: 1})

if y.isnull().any():
    raise ValueError("Unexpected labels after conversion!")

# 9. Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 10. Save prepared dataset
os.makedirs("dataset/processed", exist_ok=True)

df_processed = X.copy()
df_processed["label"] = y

df_processed.to_csv(
    "dataset/processed/cleaned_dataset.csv",
    index=False
)

train_data = X_train.copy()
train_data["label"] = y_train

test_data = X_test.copy()
test_data["label"] = y_test

train_data.to_csv(
    "dataset/processed/train.csv",
    index=False
)

test_data.to_csv(
    "dataset/processed/test.csv",
    index=False
)

# 11. Display final results
print("\n========== PREPROCESSING RESULTS ==========")

print("Cleaned Dataset:", df_processed.shape)
print("Training Dataset:", X_train.shape)
print("Testing Dataset:", X_test.shape)

print("\nTraining Label Distribution:")
print(y_train.value_counts())

print("\nTesting Label Distribution:")
print(y_test.value_counts())

print("\nPreprocessing Completed Successfully!")
