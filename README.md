
# NHANES Diabetes Risk Screening System

This is the clean NHANES version of your diabetes risk screening system.

## What this contains

- `train_nhanes_models.py`  
  Downloads NHANES 2017-March 2020 pre-pandemic files, merges them, creates a diabetes target, trains models and saves artefacts.

- `api.py`  
  FastAPI backend for prediction, SHAP explanation, global feature importance and SQLite logging.

- `streamlit_app.py`  
  Streamlit UI you can run locally.

- `requirements.txt`  
  Required Python packages.

- `models/`  
  Created after training.

- `database.db`  
  Created automatically when the API runs.

## Important

This system is for academic/demo decision support only. It is not a medical diagnosis tool.

The target is created as:

- Diabetes = doctor diagnosis OR fasting glucose >= 126 mg/dL OR HbA1c >= 6.5%
- Non-diabetes = no diagnosis AND glucose < 100 mg/dL AND HbA1c < 5.7%
- Ambiguous/prediabetes cases are removed

By default, glucose and HbA1c are **not** included as input predictors because they are already used to create the target. This reduces target leakage and makes the app closer to a real risk screening system.

## How to run in VS Code

Open the extracted folder in VS Code.

### 1. Create virtual environment

Mac/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train NHANES models

```bash
python train_nhanes_models.py
```

This may take a few minutes because it downloads multiple NHANES XPT files and trains models.

When it finishes, you should see a `models/` folder.

### 4. Start the FastAPI backend

```bash
uvicorn api:app --reload --port 8000
```

Open this in your browser to test:

```text
http://127.0.0.1:8000/docs
```

### 5. Start Streamlit

Open a second VS Code terminal, activate the venv again, then run:

```bash
streamlit run streamlit_app.py
```

Open:

```text
http://localhost:8501
```

## If you get a 500 error

Check the terminal where FastAPI is running. That terminal shows the real backend error.

## If `train_nhanes_models.py` cannot download NHANES

Check your internet connection. The script downloads from:

```text
https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/
```

If your network blocks CDC downloads, try a different network or run the training in Google Colab, then copy the generated `models/` folder back into this project.

## Files created after training

Inside `models/`:

- `random_forest_model.joblib`
- `xgboost_model.joblib`
- `logistic_regression_model.joblib`
- `preprocessor.joblib`
- `raw_feature_names.joblib`
- `processed_feature_names.joblib`
- `feature_schema.joblib`
- `global_shap_importance.joblib`
- `metadata.json`
- `model_metrics.csv`
- `nhanes_model_dataset.csv`
