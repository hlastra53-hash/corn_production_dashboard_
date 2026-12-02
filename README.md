# Corn Production Decision Support Dashboard

This Streamlit prototype is aligned with the Capstone 1 proposal:

**Corn Production Time-Series Forecasting and Anomaly Detection in Agusan del Sur: An Interactive Decision Support Dashboard for Agricultural Planning**

## Included modules
- Dashboard Overview
- Data Exploration
- Forecasting Analysis
- Anomaly Detection
- Insights & Decision Support
- Reports
- Demo login and sidebar user profile

## Dataset
Place the cleaned PSA CSV in the same folder as `app.py` using this exact filename:

`clean_corn_agusan_del_sur_2010_2025.csv`

Expected columns:
- Province
- Croptype
- Year
- Quarter
- Production_MT

The app accepts quarter values such as `Q1`, `Q2`, `Q3`, `Q4` or `1`, `2`, `3`, `4`. It also includes a sidebar uploader if you do not want to place the CSV beside the app.

**Important:** use the actual cleaned PSA dataset. Do not substitute illustrative or invented values.

## Run locally
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Demo login
- Username: `admin`
- Password: `corn1234`

This is a basic academic demonstration login, not production-grade authentication. Change the credentials using Streamlit secrets before sharing the app publicly.

Example `.streamlit/secrets.toml`:
```toml
APP_USERNAME = "your_username"
APP_PASSWORD = "your_strong_password"
```

Do not commit your real `secrets.toml` to a public GitHub repository.

## Deployment
Upload `app.py`, `requirements.txt`, `README.md`, and your cleaned CSV to your GitHub repository. Deploy `app.py` through Streamlit Community Cloud.
