import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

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

    # Define Random Forest with tuned parameters
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=4,
        random_state=42,
        class_weight='balanced'
    )

    # Train model
    model.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"✅ Model trained successfully! Accuracy: {accuracy:.4f}")
    return model, accuracy


if __name__ == "__main__":
    # Load raw dataset
    data_path = os.path.join("data", "raw", "train.csv")
    df = pd.read_csv(data_path)

    # Clean the data
    df = clean_data(df)

    # Separate target column before encoding/scaling
    y = df["Loan_Status"]
    X = df.drop(columns=["Loan_Status"])

    # Encode and scale only feature columns
    X = encode_and_scale(X)

    # Train the model
    model, acc = train_model(X, y)

    # Save the trained model
    os.makedirs("artifacts", exist_ok=True)
    model_path = os.path.join("artifacts", "loan_model.pkl")
    joblib.dump(model, model_path)

    print(f"💾 Model saved to: {model_path}")
