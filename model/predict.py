"""Loads the exported model and runs predictions."""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from model.preprocess import prepare_input

MODEL_PATH = Path(__file__).parent / "car_price_model.pkl"


@lru_cache(maxsize=1)
def load_artifact() -> dict:
    """Pipeline + metadata saved by the notebook (loaded once)."""
    return joblib.load(MODEL_PATH)


def inference(data):
    """Predict used car prices in INR.

    `data`: a dict (one car), a list of dicts or a DataFrame with columns
    car_model (or name), year, km_driven, fuel, seller_type, transmission, owner.

    Returns a list of dicts with the predicted price and an expected range based on
    the model's median percentage error on the test set.
    """
    artifact = load_artifact()
    features = prepare_input(data)
    prices = np.expm1(artifact["model"].predict(features))
    err = artifact["median_pct_error"] / 100

    return [
        {"price": float(p), "low": float(p * (1 - err)), "high": float(p * (1 + err))}
        for p in prices
    ]
