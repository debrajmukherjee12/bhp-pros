"""Train the model and export it to docs/model.json for the website.

Usage: python export_model.py [Bengaluru_House_Data.csv]
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from train import build_pipeline, load


def main():
    csv = sys.argv[1] if len(sys.argv) > 1 else "Bengaluru_House_Data.csv"
    df = load(csv)
    X, y = df.drop(columns=["price"]), df["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = build_pipeline().fit(X_train, y_train)
    pred = pipe.predict(X_test)

    prep, lr = pipe[0], pipe[-1]
    num = prep.named_transformers_["num"]
    scaler, imputer = num.named_steps["scale"], num.named_steps["impute"]
    names = [str(n) for n in prep.get_feature_names_out()]
    ohe = prep.named_transformers_["tnf3"]
    area_cats, loc_cats = ohe.categories_
    infreq = set(ohe.infrequent_categories_[1] if ohe.infrequent_categories_[1] is not None else [])
    infreq_area = set(ohe.infrequent_categories_[0] if ohe.infrequent_categories_[0] is not None else [])

    out = {
        "intercept": float(lr.intercept_),
        "coef": {n: float(c) for n, c in zip(names, lr.coef_)},
        "numeric": {c: {"mean": float(m), "scale": float(s), "median": float(med)}
                    for c, m, s, med in zip(["total_sqft", "bath", "balcony", "bhk"],
                                            scaler.mean_, scaler.scale_, imputer.statistics_)},
        "area_types": [a for a in area_cats if a not in infreq_area],
        "locations": sorted(l for l in loc_cats if l not in infreq),
        "metrics": {
            "r2": round(r2_score(y_test, pred), 3),
            "mae": round(mean_absolute_error(y_test, pred), 1),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 1),
            "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        },
    }
    Path("docs").mkdir(exist_ok=True)
    Path("docs/model.json").write_text(json.dumps(out))
    print("Wrote docs/model.json", out["metrics"], len(out["locations"]), "locations")


if __name__ == "__main__":
    main()
