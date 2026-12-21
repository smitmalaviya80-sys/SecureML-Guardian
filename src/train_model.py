
import pandas as pd
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


print("=" * 55)
print("       SECUREML GUARDIAN - MODEL TRAINING")
print("=" * 55)


# 1. Project paths

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_FILE = PROJECT_DIR / "dataset" / "processed" / "train.csv"
MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# 2. Load training dataset

print("\n[1] Loading training dataset...")

if not TRAIN_FILE.exists():
    raise FileNotFoundError(
        f"Training file not found: {TRAIN_FILE}"
    )

train_df = pd.read_csv(TRAIN_FILE)

print("Training dataset shape:", train_df.shape)


# 3. Identify target column

print("\n[2] Identifying target column...")

target_column = train_df.columns[-1]

print("Target column:", target_column)


# 4. Separate features and target

print("\n[3] Separating features and target...")

X_train = train_df.drop(columns=[target_column])
y_train = train_df[target_column]

print("Features shape:", X_train.shape)
print("Target shape:", y_train.shape)

print("\nTarget distribution:")
print(y_train.value_counts())


# 5. Validate training data

print("\n[4] Validating training data...")

if X_train.empty:
    raise ValueError("No training features found.")

if X_train.isnull().sum().sum() > 0:
    raise ValueError("Missing values found in training features.")

if y_train.isnull().sum() > 0:
    raise ValueError("Missing target values found.")

if not all(
    pd.api.types.is_numeric_dtype(dtype)
    for dtype in X_train.dtypes
):
    raise ValueError("All features must be numeric.")

if set(y_train.unique()) != {0, 1}:
    raise ValueError(
        f"Expected target labels 0 and 1, got {set(y_train.unique())}"
    )

print("Training data validation successful!")


# 6. Train Logistic Regression

print("\n[5] Training Logistic Regression...")

logistic_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)

logistic_path = MODEL_DIR / "logistic_regression.pkl"

joblib.dump(logistic_model, logistic_path)

print("Logistic Regression trained and saved!")


# 7. Train Random Forest

print("\n[6] Training Random Forest...")

random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(X_train, y_train)

random_forest_path = MODEL_DIR / "random_forest.pkl"

joblib.dump(random_forest_model, random_forest_path)

print("Random Forest trained and saved!")


# 8. Test sample predictions

print("\n[7] Testing sample predictions...")

sample_data = X_train.iloc[[0]]

logistic_prediction = logistic_model.predict(sample_data)[0]

random_forest_prediction = random_forest_model.predict(sample_data)[0]


def get_label(prediction):
    if prediction == 1:
        return "Phishing"
    return "Legitimate"


print(
    "Logistic Regression prediction:",
    get_label(logistic_prediction)
)

print(
    "Random Forest prediction:",
    get_label(random_forest_prediction)
)


# 9. Training completion

print("\n" + "=" * 55)
print("             TRAINING COMPLETED")
print("=" * 55)

print("\nSaved models:")

print(logistic_path)
print(random_forest_path)

print("\nDay 4 model training completed successfully!")
s