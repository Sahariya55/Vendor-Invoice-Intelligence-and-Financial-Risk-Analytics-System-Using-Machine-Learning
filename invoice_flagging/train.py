import os
import joblib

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


FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars"
]

TARGET = "flag_invoice"


def main():

    # 1. Create models directory
    os.makedirs("models", exist_ok=True)

    # 2. Load data
    df = load_invoice_data()

    # 3. Create invoice risk labels
    df = apply_labels(df)

    # 4. Split data
    X_train, X_test, y_train, y_test = split_data(
        df,
        FEATURES,
        TARGET
    )

    # 5. Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train,
        X_test,
        "models/scaler.pkl"
    )

    # 6. Train Random Forest
    grid_search = train_random_forest_classifier(
        X_train_scaled,
        y_train
    )

    # 7. Evaluate model
    evaluate_classifier(
        grid_search.best_estimator_,
        X_test_scaled,
        y_test,
        "Random Forest Classifier"
    )

    # 8. Save best model
    joblib.dump(
        grid_search.best_estimator_,
        "models/predict_flag_invoice.pkl"
    )

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print("\nBest CV F1 Score:")
    print(grid_search.best_score_)

    print("\nBest model saved successfully!")
    print("Path: models/predict_flag_invoice.pkl")


if __name__ == "__main__":
    main()