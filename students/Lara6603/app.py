"""Customer Personality Data Studio — Data preparation and visualization, no ML training."""

import hashlib
import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from engine import quality_report, iqr_outliers, run_pipeline


st.set_page_config(page_title="Customer Personality Data Studio", page_icon="📊", layout="wide")
st.title("Customer Personality Data Studio")
st.caption("Explore • Clean • Engineer Features • Encode & Scale • Visualize • Log")
st.info("This project prepares customer data. It does not train a Machine Learning model.")

DATA_FILE = Path(__file__).parent / "data" / "marketing_campaign.csv"

with st.sidebar:
    st.header("Dataset")
    st.write("Customer Personality Analysis — Kaggle")
    st.markdown("[Original dataset source](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis)")
    uploaded_file = st.file_uploader("Upload original marketing_campaign.csv", type=["csv"])
    st.caption("The original Kaggle CSV uses Tab separators.")
    st.divider()
    scaling = st.radio("Feature scaling", ["standard", "minmax"], format_func=lambda x: "StandardScaler" if x == "standard" else "MinMaxScaler")
    st.caption("The preprocessing pipeline fits on training data only.")

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    dataset_name = uploaded_file.name
elif DATA_FILE.exists():
    file_bytes = DATA_FILE.read_bytes()
    dataset_name = DATA_FILE.name
else:
    st.warning("Upload marketing_campaign.csv on the left, or put it in the data/ folder on GitHub.")
    st.stop()

try:
    df = pd.read_csv(io.BytesIO(file_bytes), sep="\t")
    if len(df.columns) == 1:
        raise ValueError("Only one column was detected. Use the original Tab-separated Kaggle file.")
    if df.empty:
        raise ValueError("The uploaded dataset is empty.")
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

signature = hashlib.sha256(file_bytes).hexdigest()
if st.session_state.get("dataset_signature") != signature:
    st.session_state["dataset_signature"] = signature
    st.session_state.pop("prepared_result", None)
    st.session_state.pop("result_scaling", None)

st.caption(f"Current dataset: **{dataset_name}**")
explore_tab, prep_tab, results_tab, about_tab = st.tabs([
    "01 · Explore & Visualize",
    "02 · Cleaning & Pipeline",
    "03 · Results & Logging",
    "04 · About & Publish",
])

with explore_tab:
    st.subheader("Explore original customer data")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing cells", int(df.isna().sum().sum()))
    col4.metric("Duplicate rows", int(df.duplicated().sum()))

    st.markdown("**Dataset preview**")
    st.dataframe(df.head(25), use_container_width=True)

    with st.expander("Column types and data quality report", expanded=True):
        st.dataframe(quality_report(df), use_container_width=True, hide_index=True)
        st.markdown("**Numerical summary**")
        st.dataframe(df.describe(), use_container_width=True)
        st.markdown("**Categorical summary**")
        st.dataframe(df.describe(include="object"), use_container_width=True)

    st.markdown("**Explore charts**")
    numbers = [col for col in df.select_dtypes(include="number").columns if col != "ID"]
    if numbers:
        selected_number = st.selectbox("Numerical feature", numbers, index=numbers.index("Income") if "Income" in numbers else 0)
        left, right = st.columns(2)
        with left:
            fig = px.histogram(df, x=selected_number, nbins=30, title=f"{selected_number} distribution")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = px.box(df, y=selected_number, title=f"{selected_number} box plot")
            st.plotly_chart(fig, use_container_width=True)
    categories = [c for c in ["Education", "Marital_Status"] if c in df.columns]
    if categories:
        selected_category = st.selectbox("Categorical feature", categories)
        category_counts = df[selected_category].fillna("Missing").value_counts().reset_index()
        category_counts.columns = [selected_category, "Count"]
        fig = px.bar(category_counts, x=selected_category, y="Count", title=f"{selected_category} counts")
        st.plotly_chart(fig, use_container_width=True)

with prep_tab:
    st.subheader("Run reusable preprocessing pipeline")
    st.write("The engine checks data quality, handles missing and invalid values, creates useful features, then performs encoding and scaling. It does not automatically delete IQR outliers.")
    st.markdown("**Methods used**")
    st.write("- Missing numerical values → median imputation based on training data")
    st.write("- Education → ordinal encoding; marital status → one-hot encoding")
    st.write("- Scale numerical features → StandardScaler or MinMaxScaler")
    st.write("- Train/test split → 80%/20% before data-dependent transformations")
    st.write("- IQR outliers → detected and flagged for review, not automatically removed")
    st.caption("Education order is an explicit project assumption. Unusual birth years are flagged instead of automatically removed.")

    if st.button("Run preprocessing and capture logs", type="primary", use_container_width=True):
        try:
            with st.spinner("Running preprocessing..."):
                st.session_state["prepared_result"] = run_pipeline(df, scaling=scaling)
                st.session_state["result_scaling"] = scaling
        except Exception as exc:
            st.session_state.pop("prepared_result", None)
            st.error(f"Preprocessing failed: {exc}")
        else:
            st.success("Preprocessing completed successfully. Open '03 · Results & Logging'.")

    result_preview = st.session_state.get("prepared_result")
    if result_preview is not None:
        st.write(f"Last completed run: **{st.session_state.get('result_scaling', '')}** scaling")
        with st.expander("Cleaning decisions and audit", expanded=True):
            audit_df = pd.DataFrame([{"Check": k.replace("_", " ").capitalize(), "Result": v} for k, v in result_preview["audit"].items()])
            st.dataframe(audit_df, hide_index=True, use_container_width=True)

with results_tab:
    result = st.session_state.get("prepared_result")
    if result is None:
        st.warning("First click 'Run preprocessing and capture logs' in tab 02.")
    else:
        cleaned = result["cleaned"]
        train_matrix = result["train_matrix"]
        test_matrix = result["test_matrix"]
        st.subheader("Data preparation results")
        a, b, c, d = st.columns(4)
        a.metric("Cleaned rows", f"{len(cleaned):,}")
        b.metric("Training rows", train_matrix.shape[0])
        c.metric("Testing rows", test_matrix.shape[0])
        d.metric("Generated features", train_matrix.shape[1])

        st.markdown("**Data quality before and after**")
        before_missing = int(df.isna().sum().sum())
        after_missing = int(cleaned.isna().sum().sum())
        checks = pd.DataFrame({
            "Stage": ["Original", "Cleaned"],
            "Rows": [len(df), len(cleaned)],
            "Missing cells": [before_missing, after_missing],
            "Exact duplicates": [int(df.duplicated().sum()), int(cleaned.duplicated().sum())],
        })
        st.dataframe(checks, hide_index=True, use_container_width=True)
        st.plotly_chart(px.bar(checks, x="Stage", y="Missing cells", title="Missing cells: before vs after"), use_container_width=True)

        st.markdown("**Outlier review (Income)**")
        flags = result["outlier_flags"]
        lower, upper = result["outlier_bounds"][3:5]
        st.write(f"IQR flagged **{int(flags.sum())}** potential outliers. They were **kept** for review, not automatically removed.")
        if pd.notna(lower) and pd.notna(upper):
            st.caption(f"IQR boundaries: {lower:,.2f} to {upper:,.2f}")
        if flags.any():
            st.dataframe(result["cleaned_before_imputation"].loc[flags, ["ID", "Income"]], use_container_width=True)

        st.markdown("**New features created**")
        new_cols = [c for c in ["Customer_Year", "Customer_Month", "Age_at_Enrollment", "Total_Spending", "Total_Purchases", "Children_Home"] if c in result["engineered"].columns]
        if new_cols:
            st.dataframe(result["engineered"][new_cols].head(10), use_container_width=True)

        st.markdown("**Encoded and scaled feature matrix preview**")
        show_rows = min(8, train_matrix.shape[0])
        show_cols = min(12, train_matrix.shape[1])
        feature_preview = pd.DataFrame(train_matrix[:show_rows, :show_cols], columns=result["features"][:show_cols])
        st.dataframe(feature_preview.round(3), hide_index=True, use_container_width=True)
        st.caption("Only a small preview is displayed. The complete matrix is generated by the engine.")

        st.subheader("Python execution logs")
        st.code(result["logs"], language="text")

        left, right = st.columns(2)
        left.download_button(
            "Download cleaned CSV",
            cleaned.to_csv(index=False).encode("utf-8-sig"),
            file_name="marketing_campaign_cleaned_final.csv", mime="text/csv",
            use_container_width=True,
        )
        right.download_button(
            "Download logs",
            result["logs"], file_name="preprocessing.log", mime="text/plain",
            use_container_width=True,
        )

with about_tab:
    st.subheader("Project overview")
    st.write("This application explores and prepares customer data for future analysis. It demonstrates Pandas EDA, cleaning, IQR outlier detection, feature engineering, encoding, scaling, and Python logging.")
    st.write("**Files:** app.py contains the interactive interface; engine.py contains reusable preprocessing functions.")
    st.markdown("**Dataset:** [Customer Personality Analysis on Kaggle](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis)")
    st.subheader("Publish to Streamlit Community Cloud")
    st.write("1. Upload app.py, engine.py, requirements.txt, README.md, and data/marketing_campaign.csv to a public GitHub repository.")
    st.write("2. Open https://share.streamlit.io and sign in using GitHub.")
    st.write("3. Select the repository, main branch, and app.py; then deploy.")
    st.write("4. Open the public URL to verify the application works.")
    st.caption("This application is not a prediction model. No Machine Learning model is trained.")
