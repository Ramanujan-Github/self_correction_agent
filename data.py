"""
data.py: loads the California Housing dataset.

Tries scikit-learn's copy first. If that download fails (some networks block
it), it rebuilds the same 8 features from the public GitHub copy of the
original census file. That copy has 207 blank 'total_bedrooms' values, so
those rows are dropped and 20,433 complete rows remain.
"""
import os

import pandas as pd

GITHUB_URL = ("https://raw.githubusercontent.com/ageron/handson-ml2/master/"
              "datasets/housing/housing.csv")
COLUMNS = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population",
           "AveOccup", "Latitude", "Longitude", "MedHouseVal"]


CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "california_housing.csv")


def load_california():
    """Returns the dataset, downloading it once and caching it next to this file."""
    if os.path.exists(CACHE):
        return pd.read_csv(CACHE)
    df = _download()
    df.to_csv(CACHE, index=False)
    return df


def _download():
    try:
        from sklearn.datasets import fetch_california_housing
        return fetch_california_housing(as_frame=True).frame[COLUMNS]
    except Exception:
        raw = pd.read_csv(GITHUB_URL).dropna().reset_index(drop=True)
        hh = raw["households"]
        return pd.DataFrame({
            "MedInc": raw["median_income"],
            "HouseAge": raw["housing_median_age"],
            "AveRooms": raw["total_rooms"] / hh,
            "AveBedrms": raw["total_bedrooms"] / hh,
            "Population": raw["population"],
            "AveOccup": raw["population"] / hh,
            "Latitude": raw["latitude"],
            "Longitude": raw["longitude"],
            "MedHouseVal": raw["median_house_value"] / 100_000,
        })[COLUMNS]
