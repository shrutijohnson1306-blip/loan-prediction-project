import pandas as pd
from sklearn.preprocessing import StandardScaler

def encode_and_scale(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encodes categorical features and scales numerical ones.
    Ensures all columns are numeric and scaled appropriately,
    but DOES NOT modify the target column 'Loan_Status'.
    """

    df = df.copy()

    # 🔹 0️⃣ Separate the target column (if it exists)
    target_col = None
    if "Loan_Status" in df.columns:
        target_col = df["Loan_Status"]
        df = df.drop(columns=["Loan_Status"])

    # 1️⃣ Identify numerical & categorical columns
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()

    # 2️⃣ One-hot encode categorical columns
    if len(cat_cols) > 0:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # 🔹 Convert boolean columns (True/False) → integers (0/1)
    bool_cols = df.select_dtypes(include=['bool']).columns
    if len(bool_cols) > 0:
        df[bool_cols] = df[bool_cols].astype(int)

    # 3️⃣ Scale numeric columns
    if len(num_cols) > 0:
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])

    # 4️⃣ Reattach the target column (unscaled)
    if target_col is not None:
        df["Loan_Status"] = target_col

    return df


if __name__ == "__main__":
    from src.data_cleaning import clean_data  # ✅ fixed relative import

    # Load dataset
    df = pd.read_csv("data/raw/train.csv")

    # Clean + encode
    df_cleaned = clean_data(df)
    df_encoded = encode_and_scale(df_cleaned)

    print("✅ Feature engineering completed successfully!")
    print(df_encoded.head())


