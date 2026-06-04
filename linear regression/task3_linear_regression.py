import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_dataset():
    csv_path = os.path.join(os.path.dirname(__file__), "house_price.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"Loaded dataset from {csv_path}")
    else:
        print("No house_price.csv found. Generating a sample dataset.")
        df = pd.DataFrame(
            {
                "Area": [1000, 1500, 2000, 1200, 1800, 2200, 1600, 1400, 1250, 1900, 2100, 1700],
                "Bedrooms": [2, 3, 4, 2, 3, 4, 3, 3, 2, 4, 4, 3],
                "Age": [5, 10, 3, 12, 7, 4, 9, 8, 15, 2, 6, 11],
                "Price": [250000, 320000, 400000, 270000, 360000, 430000, 340000, 310000, 280000, 390000, 415000, 335000],
            }
        )
    return df


def evaluate_model(model, X_test, y_test, label="Model"):
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"\n{label} evaluation")
    print(f"MAE: {mae:.2f}")
    print(f"MSE: {mse:.2f}")
    print(f"R2 Score: {r2:.4f}")
    return y_pred


def print_coefficients(model, features):
    print("Intercept:", model.intercept_)
    print("Coefficients:")
    for feature, coef in zip(features, model.coef_):
        print(f"  {feature}: {coef:.4f}")


def plot_simple_regression(X_test, y_test, y_pred):
    plt.figure(figsize=(8, 5))
    plt.scatter(X_test, y_test, color="blue", label="Actual Price")
    plt.plot(X_test, y_pred, color="red", linewidth=2, label="Predicted Price")
    plt.title("Simple Linear Regression: Area vs Price")
    plt.xlabel("Area")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    output_path = os.path.join(os.path.dirname(__file__), "simple_regression.png")
    plt.savefig(output_path)
    plt.close()
    print(f"Saved simple regression plot to {output_path}")


def plot_prediction_comparison(y_test, y_pred, title, filename):
    plt.figure(figsize=(8, 5))
    indices = np.arange(len(y_test))
    plt.plot(indices, y_test, marker="o", label="Actual")
    plt.plot(indices, y_pred, marker="x", label="Predicted")
    plt.title(title)
    plt.xlabel("Test Sample")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    output_path = os.path.join(os.path.dirname(__file__), filename)
    plt.savefig(output_path)
    plt.close()
    print(f"Saved plot to {output_path}")


def main():
    df = load_dataset()
    print("\nDataset sample:")
    print(df.head())
    print("\nDataset info:")
    print(df.info())

    print("\nMissing values by column:")
    print(df.isnull().sum())
    df = df.dropna()

    # Simple linear regression using only Area
    X_simple = df[["Area"]]
    y = df["Price"]
    X_train_s, X_test_s, y_train, y_test = train_test_split(
        X_simple, y, test_size=0.2, random_state=42
    )
    simple_model = LinearRegression()
    simple_model.fit(X_train_s, y_train)
    y_pred_simple = evaluate_model(simple_model, X_test_s, y_test, label="Simple linear regression")
    print_coefficients(simple_model, X_simple.columns)
    plot_simple_regression(X_test_s, y_test, y_pred_simple)
    plot_prediction_comparison(y_test.values, y_pred_simple, "Simple Regression: Actual vs Predicted", "simple_comparison.png")

    # Multiple linear regression using Area, Bedrooms, Age
    X_multi = df[["Area", "Bedrooms", "Age"]]
    X_train_m, X_test_m, _, _ = train_test_split(
        X_multi, y, test_size=0.2, random_state=42
    )
    multi_model = LinearRegression()
    multi_model.fit(X_train_m, y_train)
    y_pred_multi = evaluate_model(multi_model, X_test_m, y_test, label="Multiple linear regression")
    print_coefficients(multi_model, X_multi.columns)
    plot_prediction_comparison(y_test.values, y_pred_multi, "Multiple Regression: Actual vs Predicted", "multiple_comparison.png")

    print("\nDone. If you have a real dataset, place it in the same folder as 'house_price.csv' and rerun this script.")


if __name__ == "__main__":
    main()
