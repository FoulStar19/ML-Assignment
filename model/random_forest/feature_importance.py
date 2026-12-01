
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
    "model",
    "random_forest",
    "random_forest.joblib"
)

TRAIN_FILE = os.path.join(
    ROOT_DIR, "data", "processed", "train.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT_DIR,
    "model",
    "random_forest",
    "outputs"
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
# FEATURE IMPORTANCE ANALYSIS
# -------------------------------------------------

def main():

    print("Loading tuned Random Forest model...")

    model = joblib.load(MODEL_PATH)

    print("Loading training data...")

    train_df = pd.read_csv(TRAIN_FILE)

    X_train = train_df.drop(columns=NON_FEATURES)

    # Extract feature importance
    importance_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": model.feature_importances_
    })

    # Sort features by importance
    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    # Save results
    csv_path = os.path.join(
        OUTPUT_DIR,
        "random_forest_feature_importance.csv"
    )

    importance_df.to_csv(csv_path, index=False)

    print("\nTop 10 Important Features:")
    print(importance_df.head(10).to_string(index=False))

    # Plot top 10 features
    top_features = importance_df.head(10).sort_values(
        by="Importance",
        ascending=True
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    plt.xlabel("Feature Importance")
    plt.ylabel("Features")
    plt.title("Random Forest - Top 10 Feature Importance")

    plt.tight_layout()

    plot_path = os.path.join(
        OUTPUT_DIR,
        "random_forest_feature_importance.png"
    )

    plt.savefig(plot_path, dpi=300)
    plt.close()

    print("\nFeature Importance Analysis completed.")
    print("CSV saved:", csv_path)
    print("Plot saved:", plot_path)


if __name__ == "__main__":
    main()
