import joblib
from pathlib import Path

from data_preprocessing import (
    load_invoice_data,
    apply_labels,
    split_data,
    scale_features
)

from modeling_evaluation import (
    train_random_forest_classifier,
    evaluate_classifier
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars"
]

TARGET = "flag_invoice"


def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_invoice_data()
    df = apply_labels(df)

    # Remove incomplete rows before model training
    df = df.dropna(subset=FEATURES + [TARGET])

    X_train, X_test, y_train, y_test = split_data(
        df, FEATURES, TARGET
    )

    scaler_path = MODEL_DIR / "scaler.pkl"

    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train,
        X_test,
        scaler_path
    )

    grid_search = train_random_forest_classifier(
        X_train_scaled,
        y_train
    )

    evaluate_classifier(
        grid_search.best_estimator_,
        X_test_scaled,
        y_test,
        "Random Forest Classifier"
    )

    joblib.dump(
        grid_search.best_estimator_,
        MODEL_DIR / "predict_flag_invoice.pkl"
    )

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print("\nBest CV F1 Score:")
    print(grid_search.best_score_)

    print("\nModel and scaler saved successfully!")


if __name__ == "__main__":
    main()