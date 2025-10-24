import pandas as pd
from src.features import encode_and_scale

def test_encode_and_scale_creates_numeric_data():
    df = pd.DataFrame({
        "Gender": ["Male", "Female"],
        "ApplicantIncome": [5000, 2000],
        "Property_Area": ["Urban", "Rural"]
    })

    encoded = encode_and_scale(df)
    # all numeric
    assert encoded.select_dtypes(exclude=["number"]).empty
    # no NaNs
    assert encoded.isnull().sum().sum() == 0
