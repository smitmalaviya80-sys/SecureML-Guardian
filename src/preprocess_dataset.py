
import pandas as pd
import os
from pathlib import Path
from sklearn.model_selection import train_test_split

print("=" * 55)
print("       SECUREML GUARDIAN - DATA PREPROCESSING")
print("=" * 55)

# 1. Define project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "dataset" / "phishing_websites.csv"
OUTPUT_DIR = PROJECT_DIR / "dataset" / "processed"

# 2. Create processed folder
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 3. Load original dataset
print("\n[1] Loading dataset...")

df = pd.read_csv(INPUT_FILE)

print("Original dataset shape:", df.shape)

# 4. Clean column names
df.columns = df.columns.astype(str).str.strip()

# 5. Identify target column
print("\n[2] Identifying target column...")

possible_targets = [
    "Result",
    "result",
    "class",
    "Class",
    "label",
    "Label",
    "target",
    "Target"
]

target_column = next(
    (col for col in possible_targets if col in df.columns),
    df.columns[-1]
)

print("Target column identified:", repr(target_column))
print("Target values:")
print(df[target_column].value_counts())

# 6. Check missing values
print("\n[3] Checking missing values...")

missing_values = df.isnull().sum().sum()

print("Total missing values:", missing_values)

if missing_values > 0:
    df = df.dropna()
    print("Rows with missing values removed.")

# 7. Remove exact duplicate rows
print("\n[4] Removing duplicate records...")

duplicates = df.duplicated().sum()

print("Duplicate rows found:", duplicates)

df = df.drop_duplicates()

print("Dataset shape after duplicate removal:", df.shape)

# 8. Check conflicting labels for identical features
print("\n[5] Checking conflicting labels...")

feature_columns = [
    col for col in df.columns if col != target_column
]

conflict_counts = (
    df.groupby(feature_columns, dropna=False)[target_column]
    .nunique()
)

conflicting_features = conflict_counts[
    conflict_counts > 1
].index

if len(conflicting_features) > 0:
    print("Conflicting feature combinations:", len(conflicting_features))

    feature_index = pd.MultiIndex.from_frame(
        df[feature_columns]
    )

    df = df.loc[
        ~feature_index.isin(conflicting_features)
    ].copy()

    print("Conflicting records removed.")
else:
    print("No conflicting labels found.")

# 9. Separate features and target
print("\n[6] Separating features and target...")

X = df.drop(columns=[target_column])
y = df[target_column]

# 10. Convert target labels
print("\n[7] Converting target labels...")

# UCI Phishing Websites dataset:
# -1 = Phishing
#  1 = Legitimate
label_mapping = {
    -1: 1,
    1: 0
}

unique_labels = set(y.unique())

if unique_labels == {-1, 1}:
    y = y.map(label_mapping)
    print("Labels converted: 0 = Legitimate, 1 = Phishing")

elif unique_labels == {0, 1}:
    print("Dataset already has binary labels (0 and 1).")
    print("Assuming 0 = Legitimate and 1 = Phishing.")

else:
    raise ValueError(
        f"Unexpected target labels: {unique_labels}. "
        "Check the dataset labels before mapping them."
    )

# 11. Create cleaned dataset
cleaned_df = X.copy()
cleaned_df[target_column] = y

# 12. Split training and testing data
print("\n[8] Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

train_df = X_train.copy()
train_df[target_column] = y_train

test_df = X_test.copy()
test_df[target_column] = y_test

# 13. Save all CSV files
print("\n[9] Saving processed datasets...")

cleaned_df.to_csv(
    OUTPUT_DIR / "cleaned_dataset.csv",
    index=False
)

train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)

# 14. Display final results
print("\n" + "=" * 55)
print("             PREPROCESSING COMPLETED")
print("=" * 55)

print("\nCleaned dataset:", cleaned_df.shape)
print("Training dataset:", train_df.shape)
print("Testing dataset:", test_df.shape)

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())

print("\nFiles saved successfully:")

print(OUTPUT_DIR / "cleaned_dataset.csv")
print(OUTPUT_DIR / "train.csv")
print(OUTPUT_DIR / "test.csv")

print("\nDay 3 preprocessing completed successfully!")
