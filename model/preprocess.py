"""Feature engineering + preprocessing shared by the notebook and the Streamlit app."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# The CarDekho data was collected in 2020, so car age is measured from that year
CURRENT_YEAR = 2020

CATEGORICAL_FEATURES = ["brand", "car_model", "fuel", "seller_type", "transmission", "owner"]
NUMERICAL_FEATURES = ["car_age", "log_km_driven"]
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

# brands whose name is more than one word in the dataset
BRAND_FIXES = {"Land": "Land Rover", "OpelCorsa": "Opel"}


def extract_brand(name: str) -> str:
    brand = str(name).strip().split()[0]
    return BRAND_FIXES.get(brand, brand)


def extract_car_model(name: str) -> str:
    """First two words of the name, e.g. 'Maruti Swift Dzire VDI' -> 'Maruti Swift'."""
    return " ".join(str(name).strip().split()[:2])


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw car attributes into model features.

    Expects columns: name, year, km_driven, fuel, seller_type, transmission, owner.
    """
    out = df.copy()
    out["brand"] = out["name"].apply(extract_brand)
    out["car_model"] = out["name"].apply(extract_car_model)
    out["car_age"] = CURRENT_YEAR - out["year"]
    out["log_km_driven"] = np.log1p(out["km_driven"])
    return out[FEATURES]


def build_preprocessor(min_frequency: int = 5) -> ColumnTransformer:
    """One-hot encode categoricals (categories seen < min_frequency times are grouped
    into one 'infrequent' column) and scale numericals."""
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=min_frequency,
                              sparse_output=False), CATEGORICAL_FEATURES),
        ("num", StandardScaler(), NUMERICAL_FEATURES),
    ])
