
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------------------------
# PATH SETTINGS
# -------------------------------------------------

ROOT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

MODEL_PATH = os.path.join(
    ROOT_DIR,
    "model", "random_forest", "random_forest.joblib"
)

TEST_FILE = os.path.join(
    ROOT_DIR,
    "data", "processed", "test.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT_DIR,
    "model", "random_forest", "outputs"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET = "Units_Sold"

NON_FEATURES = [
    "Units_Sold",
    "Date",
    "Transaction_ID",
    "Product_ID",
    "Inventory_Level"
]


# -------------------------------------------------
# LOAD MODEL AND TEST DATA
# -------------------------------------------------

def load_data():

    print("Loading tuned Random Forest model...")

    model = joblib.load(MODEL_PATH)

    print("Loading test data...")

    test_df = pd.read_csv(TEST_FILE)

    X_test = test_df.drop(columns=NON_FEATURES)
    y_test = test_df[TARGET]

    return model, test_df, X_test, y_test


# -------------------------------------------------
# ACTUAL VS PREDICTED PLOT
# -------------------------------------------------

def plot_actual_vs_predicted(y_test, predictions):

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.5
    )

    # Perfect prediction reference line
    min_value = min(y_test.min(), predictions.min())
    max_value = max(y_test.max(), predictions.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        label="Perfect Prediction"
    )

    plt.xlabel("Actual Units Sold")
    plt.ylabel("Predicted Units Sold")
    plt.title("Random Forest - Actual vs Predicted")

    plt.legend()
    plt.tight_layout()

    path = os.path.join(
        OUTPUT_DIR,
        "random_forest_actual_vs_predicted.png"
    )

    plt.savefig(path, dpi=300)
    plt.close()

    print("Actual vs Predicted plot saved:", path)


# -------------------------------------------------
# RESIDUAL ANALYSIS
# -------------------------------------------------

def plot_residual_analysis(y_test, predictions):

    residuals = y_test - predictions

    # Residual vs Predicted
    plt.figure(figsize=(8, 6))

    plt.scatter(
        predictions,
        residuals,
        alpha=0.5
    )

    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.xlabel("Predicted Units Sold")
    plt.ylabel("Residuals (Actual - Predicted)")
    plt.title("Random Forest - Residual Plot")

    plt.tight_layout()

    residual_path = os.path.join(
        OUTPUT_DIR,
        "random_forest_residual_plot.png"
    )

    plt.savefig(residual_path, dpi=300)
    plt.close()

    # Residual distribution
    plt.figure(figsize=(8, 6))

    plt.hist(
        residuals,
        bins=30,
        edgecolor="black"
    )

    plt.axvline(
        x=0,
        linestyle="--"
    )

    plt.xlabel("Residuals")
    plt.ylabel("Frequency")
    plt.title("Random Forest - Residual Distribution")

    plt.tight_layout()

    histogram_path = os.path.join(
        OUTPUT_DIR,
        "random_forest_residual_distribution.png"
    )

    plt.savefig(histogram_path, dpi=300)
    plt.close()

    print("Residual plot saved:", residual_path)
    print("Residual distribution saved:", histogram_path)

    return residuals


# -------------------------------------------------
# SAVE PREDICTION RESULTS
# -------------------------------------------------

def save_prediction_results(test_df, y_test, predictions, residuals):

    results_df = pd.DataFrame({
        "Date": test_df["Date"],
        "Actual_Units_Sold": y_test,
        "Predicted_Units_Sold": predictions,
        "Residual": residuals,
        "Absolute_Error": abs(residuals)
    })

    csv_path = os.path.join(
        OUTPUT_DIR,
        "random_forest_prediction_results.csv"
    )

    results_df.to_csv(csv_path, index=False)

    print("Prediction results saved:", csv_path)

    print("\nResidual Summary:")
    print(results_df["Residual"].describe())

    print("\nMean Residual:", round(results_df["Residual"].mean(), 4))


# -------------------------------------------------
# MAIN
# -------------------------------------------------

def main():

    model, test_df, X_test, y_test = load_data()

    print("\nGenerating predictions...")

    predictions = model.predict(X_test)

    print("\nGenerating Actual vs Predicted Plot...")

    plot_actual_vs_predicted(y_test, predictions)

    print("\nGenerating Residual Analysis...")

    residuals = plot_residual_analysis(
        y_test,
        predictions
    )

    save_prediction_results(
        test_df,
        y_test,
        predictions,
        residuals
    )

    print("\nPrediction and Residual Analysis completed.")


if __name__ == "__main__":
    main()
