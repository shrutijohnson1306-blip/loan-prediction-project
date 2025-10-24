import pandas as pd
from src.data_cleaning import clean_data
from src.features import encode_and_scale
from src.model_training import train_model

def test_full_pipeline_runs_successfully():
    df = pd.read_csv("data/raw/train.csv")
    df = clean_data(df)

    y = df["Loan_Status"]
    X = df.drop(columns=["Loan_Status"])
    X = encode_and_scale(X)

    model, acc = train_model(X, y)
    assert acc > 0.6
