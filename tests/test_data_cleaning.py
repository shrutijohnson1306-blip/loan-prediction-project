import pandas as pd
from src.data_cleaning import clean_data

def test_clean_data_handles_missing_and_encoding():
    # tiny dummy DataFrame
    df = pd.DataFrame({
        "Loan_ID": ["L1", "L2"],
        "Gender": ["Male", None],
        "Married": ["Yes", "No"],
        "Education": ["Graduate", None],
        "Self_Employed": [None, "No"],
        "ApplicantIncome": [5000, 3000],
        "Loan_Status": ["Y", "N"],
        "Dependents": ["0", "3+"],
        "Property_Area": ["Urban", None]
    })

    cleaned = clean_data(df)
    assert cleaned.isnull().sum().sum() == 0
    assert "Loan_ID" not in cleaned.columns
    assert set(cleaned["Loan_Status"].unique()) <= {0, 1}
