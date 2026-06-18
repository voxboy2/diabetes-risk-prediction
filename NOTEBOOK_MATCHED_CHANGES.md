# Notebook-Matched Prototype Changes

This version is intentionally aligned with `diabetes-final-machine-the-2026-b.ipynb`, not the later slide-only three-stage feature-selection wording.

## What was changed back to match the notebook

1. **Target logic matched to the notebook**
   - `diagnosed_diabetes = 1 if DIQ010 == 1 else 0`
   - Non-diabetic cases are `diagnosed_diabetes == 0` AND normal glucose AND normal HbA1c.

2. **Missingness threshold matched to the notebook**
   - Uses `<= 0.30` missingness threshold.

3. **Final model training matched to the notebook**
   - Uses the full processed feature matrix after preprocessing.
   - Does **not** apply RFECV/SHAP-selected features to final model training, because the uploaded notebook computes feature selection but then trains final models using `X_train_processed_dense`.

4. **Model hyperparameters matched to the notebook**
   - Logistic Regression: `max_iter=2000`
   - Random Forest: `n_estimators=300`
   - XGBoost: `n_estimators=200`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`

5. **API prediction matched to the notebook**
   - The live API uses only the saved preprocessor before prediction, matching the notebook-trained model input.

## Important note for Viva

If asked why this version does not apply RFECV/SHAP feature-selection in the live prediction path, say:

> The final prototype was aligned to the final notebook output. Although feature selection was analysed in the notebook, the final trained models in the notebook used the full processed feature matrix after preprocessing and SMOTE. Therefore, the prototype uses the same final training and prediction path for consistency.
