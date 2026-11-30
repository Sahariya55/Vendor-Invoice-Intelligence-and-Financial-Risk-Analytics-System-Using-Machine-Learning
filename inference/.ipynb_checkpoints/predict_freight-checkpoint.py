import joblib
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT / "models" / "predict_freight_model.pkl"
)


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Freight model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_freight_cost(input_data):

    model = load_model()

    input_df = pd.DataFrame(input_data)

    input_df = input_df[["Dollars"]]

    input_df["Predicted_Freight"] = model.predict(input_df)

    return input_df