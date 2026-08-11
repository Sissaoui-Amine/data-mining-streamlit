import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

def handle_missing(df):
    numeric = df.select_dtypes(include=np.number)
    df[numeric.columns] = numeric.fillna(numeric.mean())
    return df

def normalize_data(df, method):
    numeric = df.select_dtypes(include=np.number)

    if method == "MinMax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()

    df[numeric.columns] = scaler.fit_transform(numeric)
    return df