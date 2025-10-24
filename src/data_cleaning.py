import pandas as pd

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans and preprocesses the loan dataset.
    - Handles missing values
    - Converts categorical variables
    - Ensures correct datatypes
    ✅ Works safely for both training (with Loan_Status) and prediction (without it)
    """

    df = df.copy()

    # 🔹 Drop Loan_ID if present
    if "Loan_ID" in df.columns:
        df.drop(columns=["Loan_ID"], inplace=True)

    # 🔹 Handle missing categorical values
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)

    # 🔹 Handle missing numerical values
    num_cols = df.select_dtypes(exclude=["object"]).columns
    for col in num_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    # 🔹 Safe categorical encodings
    mappings = {
        "Gender": {"Male": 1, "Female": 0},
        "Married": {"Yes": 1, "No": 0},
        "Education": {"Graduate": 1, "Not Graduate": 0},
        "Self_Employed": {"Yes": 1, "No": 0},
        "Property_Area": {"Urban": 2, "Semiurban": 1, "Rural": 0}
    }

    for col, mapping in mappings.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)

    # 🔹 Dependents column cleanup
    if "Dependents" in df.columns:
        df["Dependents"] = df["Dependents"].replace("3+", 3)
        df["Dependents"] = pd.to_numeric(df["Dependents"], errors="coerce").fillna(0).astype(int)

    # 🔹 Target variable (only if training)
    if "Loan_Status" in df.columns:
        df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})

    # 🔹 Final sanity check — ensure all numeric
    df = df.apply(pd.to_numeric, errors="ignore")

    return df


if __name__ == "__main__":
    # ✅ Test run
    df = pd.read_csv("data/raw/train.csv")
    cleaned_df = clean_data(df)
    print("✅ Data cleaned successfully!")
    print(cleaned_df.info())
    print(cleaned_df.head())


