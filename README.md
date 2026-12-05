# Bengaluru House Price Predictor

A small web app that estimates the price of a house in Bengaluru (in lakhs of rupees). The Linear Regression model runs entirely in the browser, so the site is static and needs no server.

**Live demo:** https://debrajmukherjee12.github.io/bhp-pros/
## About the model
- Data: Bengaluru House Data, 13,320 listings (12,197 after cleaning)
- Cleaning: converted `total_sqft` ranges and units to numbers, extracted bedroom counts from `size`, dropped `society` (41% missing), removed unrealistic outliers
- Pipeline: median imputation, scaling, ordinal and one-hot encoding, then Linear Regression
- Test set results: R² 0.73, average error about 28 lakhs
- Known limitation: it tends to underestimate very expensive houses

## Run locally
```bash
pip install pandas numpy scikit-learn
python export_model.py          # retrains and rewrites docs/model.json
cd docs && python -m http.server 8000
```
Then open http://localhost:8000

## Files
- `train.py`: cleaning and scikit-learn pipeline
- `export_model.py`: trains the model and exports its weights to `docs/model.json`
- `docs/index.html`: the website
- `docs/model.json`: the trained model
- `Bengaluru_House_Data.csv`: dataset
