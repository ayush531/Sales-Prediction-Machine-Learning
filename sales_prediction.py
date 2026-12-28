"""
Sales Prediction Using Machine Learning and Python
-------------------------------------------------
Example regression workflow using a user-provided CSV dataset.

Default expected columns:
    Advertising_Spend, Sales

Edit FEATURE_COLUMNS and TARGET_COLUMN to match your own dataset.
This script does not contain fabricated model scores; it calculates metrics
from the dataset supplied by the user.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("sales_data.csv")
FEATURE_COLUMNS = ["Advertising_Spend"]
TARGET_COLUMN = "Sales"
TEST_SIZE = 0.20
RANDOM_STATE = 42
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path.resolve()}. Add sales_data.csv "
            "or update DATA_PATH in this script."
        )
    return pd.read_csv(path)


def main() -> None:
    df = load_dataset(DATA_PATH)

    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns: {missing}. Update FEATURE_COLUMNS and "
            "TARGET_COLUMN to match your dataset."
        )

    data = df[required].copy()
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=[TARGET_COLUMN])

    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]

    if len(data) < 5:
        raise ValueError("At least 5 valid rows are recommended for this demo.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    model = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "MSE": mean_squared_error(y_test, predictions),
        "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
        "R2": r2_score(y_test, predictions),
    }
    metrics_df = pd.DataFrame(
        [{"Metric": key, "Value": value} for key, value in metrics.items()]
    )
    metrics_df.to_csv(OUTPUT_DIR / "model_evaluation_metrics.csv", index=False)

    predictions_df = pd.DataFrame({
        "Actual_Sales": y_test.to_numpy(),
        "Predicted_Sales": predictions,
    })
    predictions_df.to_csv(OUTPUT_DIR / "actual_vs_predicted.csv", index=False)

    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, predictions)
    low = min(y_test.min(), predictions.min())
    high = max(y_test.max(), predictions.max())
    plt.plot([low, high], [low, high], linestyle="--")
    plt.xlabel("Actual Sales")
    plt.ylabel("Predicted Sales")
    plt.title("Actual vs Predicted Sales")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    print("\nModel evaluation metrics:")
    print(metrics_df.to_string(index=False))
    print(f"\nOutputs saved to: {OUTPUT_DIR.resolve()}")
    print(
        "\nInterpretation: evaluate these metrics in the context of the "
        "target scale and a suitable baseline. R-squared may be negative "
        "on test data and does not establish causality."
    )


if __name__ == "__main__":
    main()
