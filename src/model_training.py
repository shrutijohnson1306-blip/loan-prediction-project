import os
import sys
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ✅ Ensure root path is recognized when running directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_cleaning import clean_data
from src.features import encode_and_scale


def train_model(X, y):
    """
    Trains a RandomForest model and evaluates accuracy.
    Returns the trained model and accuracy score.
    """
    # Split into train-test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Define Random Forest model
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=4,
        random_state=42,
        class_weight="balanced"
    )

    # Train model
    model.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"✅ Model trained successfully! Accuracy: {accuracy:.4f}")
    return model, accuracy


if __name__ == "__main__":
    # Load dataset
    data_path = os.path.join("data", "raw", "train.csv")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"❌ Dataset not found at {data_path}")

    df = pd.read_csv(data_path)

    # Clean dataset
    df = clean_data(df)

    # Split into X (features) and y (target)
    if "Loan_Status" not in df.columns:
        raise KeyError("❌ Column 'Loan_Status' not found in dataset.")
    
    y = df["Loan_Status"]
    X = df.drop(columns=["Loan_Status"])

    # Encode and scale features
    X = encode_and_scale(X)

    # Train the model
    model, acc = train_model(X, y)

    # Save artifacts
    os.makedirs("artifacts", exist_ok=True)

    model_path = os.path.join("artifacts", "loan_model.pkl")
    feature_names_path = os.path.join("artifacts", "feature_names.pkl")

    # Save model and feature list
    joblib.dump(model, model_path)
    joblib.dump(X.columns.tolist(), feature_names_path)

    print("💾 Model and feature names saved successfully!")
    print(f"📁 Model path: {model_path}")
    print(f"📄 Feature names path: {feature_names_path}")


