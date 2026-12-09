# -*- coding: utf-8 -*-
"""
Created on Sat Dec  5 01:45:48 2026

@author: lenovo
"""


import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import logging
import re

from io import StringIO
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NYC Airbnb Data Preparation",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 NYC Airbnb Data Preparation")
st.write(
    "An interactive application for data exploration, "
    "cleaning, preprocessing, and visualization."
)


# ==========================================
# 2. LOGGING CONFIGURATION
# ==========================================

log_stream = StringIO()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(log_stream)
    ],
    force=True
)

logger = logging.getLogger("airbnb_project")
logger.setLevel(logging.INFO)

logger.info("Streamlit application started successfully.")

# ==========================================
# 3. LOAD DATASET
# ==========================================

@st.cache_data
def load_data(file_path):
    return pd.read_csv(file_path)


data_path = Path(__file__).resolve().parent / "AB_NYC_2019.csv"

if not data_path.exists():
    st.error(
        "Dataset not found! Please put AB_NYC_2019.csv "
        "in the same folder as app.py."
    )
    st.stop()

try:
    logger.info("Loading Airbnb dataset...")

    raw_df = load_data(data_path)

    logger.info("Dataset loaded successfully.")
    logger.info("Original dataset shape: %s", raw_df.shape)

except Exception as error:
    logger.exception("Error loading dataset.")
    st.error(f"Error loading dataset: {error}")
    st.stop()


# ==========================================
# 4. DATA CLEANING
# ==========================================

def clean_data(data):

    logger.info("Starting data cleaning...")

    df = data.copy()

    # Remove duplicate records
    duplicates = df.duplicated().sum()
    df = df.drop_duplicates()

    logger.info("Duplicate records removed: %s", duplicates)

    # Remove invalid prices
    if "price" in df.columns:

        invalid_prices = (df["price"] <= 0).sum()

        df = df[df["price"] > 0].copy()

        logger.info(
            "Invalid price records removed: %s",
            invalid_prices
        )

    # Fill missing reviews per month
    if "number_of_reviews" in df.columns:

        mask = (
            (df["number_of_reviews"] == 0) &
            (df["reviews_per_month"].isna())
        )

        df.loc[mask, "reviews_per_month"] = 0

    # Fill missing names
    for column in ["name", "host_name"]:

        if column in df.columns:

            missing_count = df[column].isna().sum()

            df[column] = df[column].fillna("Unknown")

            logger.info(
                "Filled missing values in %s: %s",
                column,
                missing_count
            )

    logger.info("Data cleaning completed.")

    return df



def validate_data(data):

    logger.info("Starting data validation...")

    checks = {
        "Invalid Price": data["price"] <= 0,
        "Invalid Minimum Nights": data["minimum_nights"] < 1,
        "Invalid Number of Reviews": data["number_of_reviews"] < 0,
        "Invalid Availability": (
            (data["availability_365"] < 0) |
            (data["availability_365"] > 365)
        ),
        "Invalid Latitude": (
            (data["latitude"] < -90) |
            (data["latitude"] > 90)
        ),
        "Invalid Longitude": (
            (data["longitude"] < -180) |
            (data["longitude"] > 180)
        )
    }

    results = []

    for check_name, condition in checks.items():

        invalid_count = int(condition.sum())

        status = "Passed" if invalid_count == 0 else "Warning"

        results.append({
            "Validation Check": check_name,
            "Invalid Records": invalid_count,
            "Status": status
        })

        if invalid_count > 0:
            logger.warning(
                "%s: %s invalid records found.",
                check_name,
                invalid_count
            )
        else:
            logger.info("%s passed.", check_name)

    validation_df = pd.DataFrame(results)

    logger.info("Data validation completed.")

    return validation_df
# ==========================================
# 5. FEATURE ENGINEERING
# ==========================================

def engineer_features(data):

    logger.info("Starting feature engineering...")

    df = data.copy()

    # Convert last_review to datetime
    df["last_review"] = pd.to_datetime(
        df["last_review"],
        errors="coerce"
    )

    # Extract year and month
    df["review_year"] = df["last_review"].dt.year
    df["review_month"] = df["last_review"].dt.month

    # Create availability category
    def categorize_availability(days):

        if days == 0:
            return "Not Available"

        elif days <= 180:
            return "Partially Available"

        else:
            return "Highly Available"

    df["availability_category"] = (
        df["availability_365"].apply(categorize_availability)
    )

    # Create price category
    def categorize_price(price):

        if price < 100:
            return "Budget"

        elif price <= 200:
            return "Mid-Range"

        else:
            return "Expensive"

    df["price_category"] = df["price"].apply(categorize_price)

    logger.info("Feature engineering completed.")

    return df


# ==========================================
# 6. ENCODING
# ==========================================

def encode_data(data):

    logger.info("Starting categorical encoding...")

    df = data.copy()

    columns_to_encode = [
        "room_type",
        "neighbourhood_group",
        "availability_category",
        "price_category"
    ]

    encoded_data = pd.get_dummies(
        df[columns_to_encode],
        dtype=int
    )

    df = pd.concat(
        [df, encoded_data],
        axis=1
    )

    logger.info("One-Hot Encoding completed.")
    logger.info("Created encoded columns: %s", encoded_data.shape[1])

    return df


# ==========================================
# 7. SCALING
# ==========================================

def scale_data(data):

    logger.info("Starting numerical scaling...")

    numerical_columns = [
        "latitude",
        "longitude",
        "price",
        "minimum_nights",
        "number_of_reviews",
        "reviews_per_month",
        "calculated_host_listings_count",
        "availability_365"
    ]

    numeric_data = data[numerical_columns].copy()

    numeric_data = numeric_data.fillna(
        numeric_data.median()
    )

    scaler = StandardScaler()

    scaled_values = scaler.fit_transform(numeric_data)

    scaled_df = pd.DataFrame(
        scaled_values,
        columns=[
            column + "_scaled"
            for column in numerical_columns
        ],
        index=data.index
    )

    logger.info("StandardScaler completed.")

    return scaled_df


# ==========================================
# 8. NLP PREPROCESSING
# ==========================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"[^a-z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


def process_text(data):

    logger.info("Starting NLP preprocessing...")

    cleaned_text = data["name"].apply(clean_text)

    vectorizer = TfidfVectorizer(
        max_features=100
    )

    tfidf_matrix = vectorizer.fit_transform(cleaned_text)

    logger.info("Text cleaning completed.")
    logger.info("TF-IDF matrix shape: %s", tfidf_matrix.shape)

    return cleaned_text, tfidf_matrix


# ==========================================
# 9. PREPROCESSING PIPELINE
# ==========================================

def run_preprocessing_pipeline(data):

    logger.info("Preprocessing pipeline started.")

    cleaned_df = clean_data(data)
    validation_df = validate_data(cleaned_df)

    engineered_df = engineer_features(cleaned_df)

    encoded_df = encode_data(engineered_df)

    scaled_df = scale_data(engineered_df)

    cleaned_text, tfidf_matrix = process_text(engineered_df)

    final_df = encoded_df.copy()

    final_df["clean_name"] = cleaned_text

    logger.info("Preprocessing pipeline completed.")
    logger.info("Final dataset shape: %s", final_df.shape)

    return (
        cleaned_df,
        validation_df,
        engineered_df,
        final_df,
        scaled_df,
        tfidf_matrix
    )

try:
    (
        cleaned_df,
        validation_df,
        engineered_df,
        final_df,
        scaled_df,
        tfidf_matrix
    ) = run_preprocessing_pipeline(raw_df)

except Exception as error:

    logger.exception("Preprocessing pipeline failed.")

    st.error(f"Preprocessing error: {error}")

    st.stop()


# ==========================================
# 10. SIDEBAR FILTERS
# ==========================================

st.sidebar.header("Dataset Filters")

selected_neighbourhoods = st.sidebar.multiselect(
    "Select Neighbourhood Group",
    options=sorted(final_df["neighbourhood_group"].unique()),
    default=sorted(final_df["neighbourhood_group"].unique())
)

selected_room_types = st.sidebar.multiselect(
    "Select Room Type",
    options=sorted(final_df["room_type"].unique()),
    default=sorted(final_df["room_type"].unique())
)

filtered_df = final_df[
    (final_df["neighbourhood_group"].isin(selected_neighbourhoods)) &
    (final_df["room_type"].isin(selected_room_types))
]


# ==========================================
# 11. APPLICATION TABS
# ==========================================

overview_tab, quality_tab, charts_tab, prep_tab, logs_tab = st.tabs(
    [
        "Dataset Overview",
        "Data Quality",
        "Visualizations",
        "Preprocessing Results",
        "Execution Logs"
    ]
)


# ==========================================
# TAB 1: DATASET OVERVIEW
# ==========================================

with overview_tab:

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Original Rows",
        f"{raw_df.shape[0]:,}"
    )

    col2.metric(
        "Processed Rows",
        f"{final_df.shape[0]:,}"
    )

    col3.metric(
        "Processed Columns",
        f"{final_df.shape[1]:,}"
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        filtered_df.head(10),
        use_container_width=True
    )

    st.subheader("Dataset Information")

    column_info = pd.DataFrame({
        "Column Name": final_df.columns,
        "Data Type": final_df.dtypes.astype(str).values
    })

    st.dataframe(
        column_info,
        use_container_width=True
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        cleaned_df.describe(),
        use_container_width=True
    )


# ==========================================
# TAB 2: DATA QUALITY
# ==========================================

with quality_tab:

    st.header("Data Cleaning & Validation")
    st.subheader("Data Validation Results")

    st.dataframe(
        validation_df,
        use_container_width=True,
        hide_index=True
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Missing Values Before Cleaning",
        f"{raw_df.isnull().sum().sum():,}"
    )

    col2.metric(
        "Missing Values After Cleaning",
        f"{cleaned_df.isnull().sum().sum():,}"
    )

    st.subheader("Missing Values After Cleaning")

    missing_values = cleaned_df.isnull().sum()

    missing_df = pd.DataFrame({
        "Column": missing_values.index,
        "Missing Values": missing_values.values
    })

    missing_df = missing_df[
        missing_df["Missing Values"] > 0
    ]

    if not missing_df.empty:

        st.dataframe(
            missing_df,
            use_container_width=True
        )

    else:

        st.success("No missing values found!")

    st.subheader("Duplicate Records")

    st.write(
        "Original duplicates:",
        int(raw_df.duplicated().sum())
    )

    st.write(
        "Duplicates after cleaning:",
        int(cleaned_df.duplicated().sum())
    )

    st.subheader("Cleaning Decisions")

    st.markdown("""
    - Removed records with zero or negative prices.
    - Removed duplicate records.
    - Filled missing name and host_name values with Unknown.
    - Filled reviews_per_month with 0 when the listing has no reviews.
    - Kept missing last_review dates because no review date exists.
    """)


# ==========================================
# TAB 3: VISUALIZATIONS
# ==========================================

with charts_tab:

    st.header("Interactive Data Visualizations")

    if filtered_df.empty:

        st.warning("No data matches the selected filters.")

    else:

        col1, col2 = st.columns(2)

        # Chart 1: Price Distribution
        with col1:

            st.subheader("1. Price Distribution")

            fig = px.histogram(
                filtered_df,
                x="price",
                nbins=50,
                title="Distribution of Airbnb Prices",
                labels={
                    "price": "Price (USD)",
                    "count": "Number of Listings"
                },
                color_discrete_sequence=["#8B5CF6"]
            )

            fig.update_layout(
                template="plotly_white",
                height=420
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # Chart 2: Room Type Distribution
        with col2:

            st.subheader("2. Room Type Distribution")

            fig = px.histogram(
                filtered_df,
                x="room_type",
                color="room_type",
                title="Listings by Room Type",
                labels={
                    "room_type": "Room Type"
                }
            )

            fig.update_layout(
                template="plotly_white",
                height=420,
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        col1, col2 = st.columns(2)

        # Chart 3: Average Price by Area
        with col1:

            st.subheader("3. Average Price by Neighbourhood")

            avg_price = (
                filtered_df.groupby("neighbourhood_group")["price"]
                .mean()
                .reset_index()
            )

            fig = px.bar(
                avg_price,
                x="neighbourhood_group",
                y="price",
                color="price",
                title="Average Price Across NYC Areas",
                labels={
                    "neighbourhood_group": "Area",
                    "price": "Average Price (USD)"
                },
                color_continuous_scale="Viridis"
            )

            fig.update_layout(
                template="plotly_white",
                height=420
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # Chart 4: Availability Distribution
        with col2:

            st.subheader("4. Availability Distribution")

            fig = px.histogram(
                filtered_df,
                x="availability_365",
                nbins=30,
                title="Availability During the Year",
                labels={
                    "availability_365": "Available Days"
                },
                color_discrete_sequence=["#06B6D4"]
            )

            fig.update_layout(
                template="plotly_white",
                height=420
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # Chart 5: Reviews Distribution
        st.subheader("5. Reviews Distribution")

        fig = px.histogram(
            filtered_df,
            x="number_of_reviews",
            nbins=50,
            title="Distribution of Airbnb Reviews",
            labels={
                "number_of_reviews": "Number of Reviews"
            },
            color_discrete_sequence=["#F59E0B"]
        )

        fig.update_layout(
            template="plotly_white",
            height=420
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Listings with zero available days are not necessarily booked; "
            "hosts may have blocked their calendars."
        )
        st.subheader("Key Insights")

        highest_price_area = (
            filtered_df.groupby("neighbourhood_group")["price"]
            .mean()
            .idxmax()
        )

average_price = filtered_df["price"].mean()
median_price = filtered_df["price"].median()

most_common_room = filtered_df["room_type"].mode()[0]

col1, col2, col3 = st.columns(3)

col1.metric(
    "Average Price",
    f"${average_price:.2f}"
)

col2.metric(
    "Median Price",
    f"${median_price:.2f}"
)

col3.metric(
    "Most Common Room Type",
    most_common_room
)

st.write(
    f"The neighbourhood group with the highest average price "
    f"is **{highest_price_area}**."
)


# ==========================================
# TAB 4: PREPROCESSING RESULTS
# ==========================================

with prep_tab:

    st.header("Preprocessing Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Final Dataset Rows",
        f"{final_df.shape[0]:,}"
    )

    col2.metric(
        "Scaled Features",
        scaled_df.shape[1]
    )

    col3.metric(
        "TF-IDF Features",
        tfidf_matrix.shape[1]
    )

    st.subheader("Feature Engineering")

    st.write("""
    New features created:
    - review_year
    - review_month
    - availability_category
    - price_category
    """)

    st.subheader("Encoded Dataset")

    st.dataframe(
        final_df.head(10),
        use_container_width=True
    )

    st.subheader("Scaled Numerical Features")

    st.dataframe(
        scaled_df.head(10),
        use_container_width=True
    )

    st.subheader("NLP Text Preprocessing")

    text_preview = pd.DataFrame({
        "Original Name": cleaned_df["name"].head(10),
        "Cleaned Name": final_df["clean_name"].head(10)
    })

    st.dataframe(
        text_preview,
        use_container_width=True
    )

    st.write(
        "TF-IDF Matrix Shape:",
        tfidf_matrix.shape
    )

    st.download_button(
        label="Download Processed Dataset",
        data=final_df.to_csv(index=False).encode("utf-8"),
        file_name="AB_NYC_2019_Preprocessed.csv",
        mime="text/csv"
    )


# ==========================================
# TAB 5: EXECUTION LOGS
# ==========================================

with logs_tab:

    st.header("Execution Logs")

    logger.info("Application displayed successfully.")

    logs = log_stream.getvalue()

    st.code(
        logs,
        language="text"
    )

    st.download_button(
        label="Download Execution Logs",
        data=logs,
        file_name="airbnb_execution_logs.txt",
        mime="text/plain"
    )


# ==========================================
# END OF APPLICATION
# ==========================================

logger.info("Application execution completed.")
