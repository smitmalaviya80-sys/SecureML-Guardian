
import joblib
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

logistic_path = MODEL_DIR / "logistic_regression.pkl"
forest_path = MODEL_DIR / "random_forest.pkl"

logistic_model = joblib.load(logistic_path)
forest_model = joblib.load(forest_path)

print("Logistic Regression model loaded successfully!")
print("Random Forest model loaded successfully!")

print("\nBoth models are ready to use.")
