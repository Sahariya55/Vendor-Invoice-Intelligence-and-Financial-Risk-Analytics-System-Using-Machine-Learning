import joblib
from pathlib import Path

from data_preprocessing import (
    load_vendor_invoice_data,
    prepare_features,
    split_data
)

from model_evaluation import (
    train_linear_regression,
    train_decision_tree,
    train_random_forest,
    evaluate_model
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():

    db_path = PROJECT_ROOT / "data" / "inventory.db"

    model_dir = PROJECT_ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    df = load_vendor_invoice_data(db_path)

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    lr_model = train_linear_regression(X_train, y_train)
    dt_model = train_decision_tree(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)

    results = [
        evaluate_model(
            lr_model, X_test, y_test,
            "Linear Regression"
        ),
        evaluate_model(
            dt_model, X_test, y_test,
            "Decision Tree Regression"
        ),
        evaluate_model(
            rf_model, X_test, y_test,
            "Random Forest Regression"
        )
    ]

    best_model_info = min(results, key=lambda x: x["mae"])

    best_model = {
        "Linear Regression": lr_model,
        "Decision Tree Regression": dt_model,
        "Random Forest Regression": rf_model
    }[best_model_info["model_name"]]

    model_path = model_dir / "predict_freight_model.pkl"

    joblib.dump(best_model, model_path)

    print("\nBest Model:", best_model_info["model_name"])
    print("Model saved:", model_path)


if __name__ == "__main__":
    main()