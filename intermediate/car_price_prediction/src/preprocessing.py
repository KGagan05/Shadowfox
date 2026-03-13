import pandas as pd

def load_data(path):

    df = pd.read_csv(path)

    return df


def preprocess_data(df):

    # Create car age
    df["Car_Age"] = 2024 - df["Year"]

    # Drop unnecessary columns
    df.drop(["Year","Car_Name"], axis=1, inplace=True)

    # One Hot Encoding
    df = pd.get_dummies(df, drop_first=True)

    return df


def split_features_target(df):

    X = df.drop("Selling_Price", axis=1)
    y = df["Selling_Price"]

    return X, y