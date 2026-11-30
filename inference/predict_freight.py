import joblib
import pandas as pd
from pathlib import Path


# Project root folder
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "freight_cost_prediction"
    / "models"
    / "predict_freight_model.pkl"
)


def load_model(model_path=MODEL_PATH):
    """
    Load the trained freight prediction model.
    """
    model = joblib.load(model_path)
    return model


def predict_freight_cost(input_data):
    """
    Predict freight cost for new invoice data.
    """

    model = load_model()

    input_df = pd.DataFrame(input_data)

    input_df["Predicted_Freight"] = model.predict(input_df)

    return input_df