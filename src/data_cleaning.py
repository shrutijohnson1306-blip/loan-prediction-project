import pandas as pd

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans and preprocesses the loan dataset.
    - Handles missing values
    - Converts categorical variables
    - Ensures correct datatypes
    """
    # Drop Loan_ID since it's not useful for prediction
    if "Loan_ID" in df.columns:
        df = df.drop(columns=["Loan_ID"])

    # Fill missing categorical values with mode
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Fill missing numerical values with median
    num_cols = df.select_dtypes(exclude=["object"]).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # Encode categorical variables using label mapping (basic approach)
    df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
    df["Married"] = df["Married"].map({"Yes": 1, "No": 0})
    df["Education"] = df["Education"].map({"Graduate": 1, "Not Graduate": 0})
    df["Self_Employed"] = df["Self_Employed"].map({"Yes": 1, "No": 0})
    df["Property_Area"] = df["Property_Area"].map({"Urban": 2, "Semiurban": 1, "Rural": 0})
    df["Dependents"] = df["Dependents"].replace("3+", 3).astype(int)
    df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})

    return df


if __name__ == "__main__":
    # Load and clean the data to test the function
    df = pd.read_csv("data/raw/train.csv")
    cleaned_df = clean_data(df)
    print("✅ Data cleaned successfully!")
    print(cleaned_df.head())
