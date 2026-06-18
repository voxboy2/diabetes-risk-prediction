
"""
Streamlit front end for NHANES Diabetes Risk Screening System.

Run:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import os
import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("DIABETES_API_URL", "http://localhost:8000")


def api_get(path: str):
    response = requests.get(API_URL + path, timeout=30)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict):
    response = requests.post(API_URL + path, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=30)
def get_schema():
    return api_get("/schema")


def render_input(name: str, config: dict):
    label = config.get("label", name)
    help_text = config.get("help", "")
    input_type = config.get("type", "number")

    if input_type == "select":
        options = config.get("options", [])
        default = config.get("default", options[0] if options else None)
        index = options.index(default) if default in options else 0
        return st.selectbox(label, options=options, index=index, help=help_text)

    return st.number_input(
        label,
        min_value=float(config.get("min", 0.0)),
        max_value=float(config.get("max", 999999.0)),
        value=float(config.get("default", 0.0)),
        step=float(config.get("step", 1.0)),
        help=help_text,
    )


def main():
    st.set_page_config(page_title="NHANES Diabetes Risk Screening", layout="wide")

    st.title("NHANES Diabetes Risk Screening System")
    st.caption("Decision-support prototype only. This is not a medical diagnosis tool.")

    try:
        schema_response = get_schema()
    except Exception as exc:
        st.error(f"Could not connect to API at {API_URL}. Start the backend first with: uvicorn api:app --reload --port 8000")
        st.exception(exc)
        st.stop()

    feature_schema = schema_response["features"]
    raw_feature_names = schema_response["raw_feature_names"]
    model_options = schema_response["models"]
    metadata = schema_response.get("metadata", {})

    with st.sidebar:
        st.header("Configuration")
        model = st.selectbox("Select model", model_options, index=model_options.index("xgboost") if "xgboost" in model_options else 0)
        show_global = st.checkbox("Show global feature importance", value=True)
        show_history = st.checkbox("Show past predictions", value=False)

        st.divider()
        st.subheader("Model info")
        if metadata:
            st.write(f"Dataset rows: {metadata.get('n_rows_model_dataset', 'N/A')}")
            st.write(f"Raw features: {metadata.get('n_features_raw', 'N/A')}")
            st.write(f"Lab target features included: {metadata.get('include_lab_target_features', False)}")

    st.markdown("### Patient / Participant Information")

    with st.form("prediction_form"):
        cols = st.columns(3)
        features = {}

        for idx, feature_name in enumerate(raw_feature_names):
            config = feature_schema.get(feature_name, {"label": feature_name, "type": "number", "default": 0.0})
            with cols[idx % 3]:
                features[feature_name] = render_input(feature_name, config)

        submitted = st.form_submit_button("Predict Risk")

    if submitted:
        payload = {"model": model, "features": features}

        try:
            with st.spinner("Calculating prediction..."):
                result = api_post("/predict", payload)

            probability = result["probability"]
            classification = result["classification"]
            risk_label = result.get("risk_label", "High risk" if classification else "Low risk")

            st.markdown("## Prediction Result")

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Predicted diabetes probability", f"{probability:.1%}")
            with col2:
                st.metric("Risk label", risk_label)

            if classification == 1:
                st.warning("This participant is flagged as higher risk. Recommend confirmatory clinical screening.")
            else:
                st.success("This participant is flagged as lower risk based on the model inputs.")

            contributions = result.get("contributions", {})
            if contributions:
                contrib_df = pd.DataFrame({
                    "Feature": list(contributions.keys()),
                    "Contribution": list(contributions.values()),
                })
                contrib_df["Absolute Contribution"] = contrib_df["Contribution"].abs()
                contrib_df = contrib_df.sort_values("Absolute Contribution", ascending=False).head(20)

                st.markdown("### Local SHAP Feature Contributions")
                st.dataframe(contrib_df, use_container_width=True)
                st.bar_chart(contrib_df.set_index("Feature")["Contribution"])

        except Exception as exc:
            st.error("Prediction failed. Check the FastAPI terminal for the full backend error.")
            st.exception(exc)

    if show_global:
        st.markdown("## Global Feature Importance")
        if model in ["random_forest", "xgboost"]:
            try:
                importance = api_get(f"/feature-importance/{model}")["importance"]
                fi_df = pd.DataFrame({
                    "Feature": list(importance.keys()),
                    "Importance": list(importance.values()),
                }).sort_values("Importance", ascending=False).head(20)
                st.dataframe(fi_df, use_container_width=True)
                st.bar_chart(fi_df.set_index("Feature")["Importance"])
            except Exception as exc:
                st.info("Global importance is not available for this model.")
        else:
            st.info("Global SHAP importance is currently available for Random Forest and XGBoost only.")

    if show_history:
        st.markdown("## Past Predictions")
        try:
            history = api_get("/predictions")["predictions"]
            if history:
                hist_df = pd.DataFrame(history)
                st.dataframe(hist_df, use_container_width=True)
            else:
                st.info("No predictions saved yet.")
        except Exception as exc:
            st.error("Could not load prediction history.")
            st.exception(exc)


if __name__ == "__main__":
    main()
