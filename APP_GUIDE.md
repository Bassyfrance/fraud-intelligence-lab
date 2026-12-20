# Fraud Intelligence Lab — dashboard

A four-page Streamlit research demonstration using the shipped native XGBoost
model and approved aggregate figures and tables. No model refit, original
data loading, holdout evaluation, account data or new predictor construction.

## Start locally

From repository root in a fresh Python 3.13 virtual environment (or the
previously validated Windows environment):

    python -m pip install -r app/requirements.txt
    python -m pip check
    python -m unittest discover -s tests -p "test_dashboard.py" -v
    python -m streamlit run app/streamlit_app.py

The original research environment and its root requirements file remain
unchanged. The dashboard environment pins the XGBoost version required by
the frozen model contract. Deployment environment compatibility must be tested.

Use the artificial CSV template on the assessment page. Inputs are limited to
0–100M simulation units, 2,000 rows and 256 KiB; only type and amount are
accepted. Uploads are session-local in application memory and not written to
disk by application code. Never submit real financial or customer data.

## What-if scope
The public reports contain the frozen operating point but no full validation
threshold curve. The slider intentionally counts alerts among the published
artificial regression examples. It does NOT compute precision, recall or
population alert volume at hypothetical thresholds. Observed workload at the
frozen operating point is displayed separately. The inference threshold is
unchanged. The score-versus-amount chart is an artificial grid of predictions.

## Deploy (after local validation)
Use Streamlit Community Cloud with the GitHub repository, main branch, and
entry point app/streamlit_app.py. Select Python 3.13 if offered. The app-specific
app/requirements.txt and root .streamlit/config.toml are included. Confirm
the exact installed XGBoost version, successful model loading, all pages,
and single/batch inference. Do not relax the model version or fingerprint
contract to make installation succeed. Add the actual deployment URL to the
README only after the deployed app has been verified.

The model uses synthetic PaySim data and only two predictors. Its scores
are not calibrated fraud probabilities and no real-bank generalisation,
production readiness or economic impact is demonstrated.
