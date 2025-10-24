import os
import pandas as pd
from src.model_training import train_model
from src.data_cleaning import clean_data
from src.features import encode_and_scale

# ✅ Define the minimum acceptable accuracy
ACCURACY_THRESHOLD = 0.75  # 75% accuracy baseline

def test_model_accuracy_above_threshold():
    """
    Regression Test:
    Ensures the trained model's accuracy stays above a baseline threshold.
    """

    # Load your dataset (adjust path if needed)
    data_path = os.path.join("data", "raw", "train.csv")
    assert os.path.exists(data_path), "Dataset file not found!"

    df = pd.read_csv(data_path)

    # Clean and prepare data
    df = clean_data(df)
    df = encode_and_scale(df)

    # Separate features and target
    X = df.drop(columns=["Loan_Status"])
    y = df["Loan_Status"]
    
    X = encode_and_scale(X)

    # Train model
    model, accuracy = train_model(X, y)

    print(f"✅ Model accuracy from regression test: {accuracy:.4f}")

    # Regression test: accuracy should not fall below the threshold
    assert accuracy >= ACCURACY_THRESHOLD, (
        f"❌ Regression test failed: accuracy {accuracy:.4f} < {ACCURACY_THRESHOLD}"
    )
