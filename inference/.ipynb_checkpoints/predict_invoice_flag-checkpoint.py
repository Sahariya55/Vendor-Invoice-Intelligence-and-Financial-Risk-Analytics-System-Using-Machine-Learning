import joblib
import pandas as pd
from pathlib import Path


# Get project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "invoice_flagging"
    / "models"
    / "predict_flag_invoice.pkl"
)

SCALER_PATH = (
    BASE_DIR
    / "invoice_flagging"
    / "models"
    / "scaler.pkl"
)


def load_model():
    """Load trained Random Forest model."""
    return joblib.load(MODEL_PATH)


def load_scaler():
    """Load trained scaler."""
    return joblib.load(SCALER_PATH)


def predict_invoice_flag(input_data):

    model = load_model()
    scaler = load_scaler()

    input_df = pd.DataFrame(input_data)

    # Same features and same order used during training
    features = [
        "invoice_quantity",
        "invoice_dollars",
        "Freight",
        "total_item_quantity",
        "total_item_dollars"
    ]

    X = input_df[features]

    # Apply same scaling used during training
    X_scaled = scaler.transform(X)

    # Predict
    input_df["Predicted_Invoice_Flag"] = model.predict(X_scaled)

    return input_df


if __name__ == "__main__":

    sample_data = [
        {
            "invoice_quantity": 1000,
            "invoice_dollars": 50000,
            "Freight": 500,
            "total_item_quantity": 1000,
            "total_item_dollars": 40000
        }
    ]

    prediction = predict_invoice_flag(sample_data)

    print("\nInvoice Flag Prediction:")
    print(prediction)