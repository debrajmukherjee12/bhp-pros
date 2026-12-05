import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

NUM_COLS = ["total_sqft", "bath", "balcony", "bhk"]


def convert_sqft(x):
    parts = str(x).split("-")
    try:
        nums = [float(p) for p in parts]
        return sum(nums) / len(nums)
    except ValueError:
        return np.nan


def load(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df.drop(columns=["society"], inplace=True)
    df.dropna(subset=["location", "size"], inplace=True)
    df["location"] = df["location"].str.strip()
    df["bhk"] = df["size"].str.extract(r"(\d+)").astype(int)
    df.drop(columns=["size"], inplace=True)
    df["total_sqft"] = df["total_sqft"].apply(convert_sqft)
    df.dropna(subset=["total_sqft"], inplace=True)
    df["ready_to_move"] = np.where(df["availability"].str.strip() == "Ready To Move", "Yes", "No")
    df.drop(columns=["availability"], inplace=True)
    df = df[df["total_sqft"] / df["bhk"] >= 300]
    df = df[df["bath"] <= df["bhk"] + 2]
    pps = df["price"] * 100000 / df["total_sqft"]
    low, high = pps.quantile([0.01, 0.99])
    return df[(pps >= low) & (pps <= high)]


def build_pipeline():
    transformer = ColumnTransformer(transformers=[
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUM_COLS),
        ("tnf2", OrdinalEncoder(categories=[["No", "Yes"]]), ["ready_to_move"]),
        ("tnf3", OneHotEncoder(handle_unknown="infrequent_if_exist",
                               min_frequency=10, sparse_output=False),
         ["area_type", "location"]),
    ])
    return make_pipeline(transformer, LinearRegression())
