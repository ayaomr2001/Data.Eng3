import io
import hashlib
import pandas as pd
import plotly.express as px
import streamlit as st
from engine import quality_report, run_pipeline, transform_new_batch
st.set_page_config( page_title="Airline Passenger Satisfaction", page_icon="✈️",layout="wide")
st.markdown("""
<style>
/* ============================================
   MIDNIGHT AVIATION — STREAMLIT DESIGN SYSTEM
   ============================================ */
/* 01 — Color system */
:root {
    --navy-950: #080F1D;
    --navy-900: #101D35;
    --navy-850: #14243E;
    --navy-800: #172B49;
    --navy-700: #233B5D;
    --navy-600: #304E77;
    --navy-500: #52729B;
    --navy-300: #A9BCD7;
    --navy-200: #DCE7F7;
    --white: #F5F8FF;
    --border: #2A3E5B;}
/* 02 — App background */
.stApp,
[data-testid="stAppViewContainer"] {
    background: var(--navy-950);
    color: var(--white);}

[data-testid="stHeader"] {
    background: transparent;}
.block-container {
    max-width: 1480px;
    padding-top: 2.2rem;
    padding-bottom: 4rem;}
/* 03 — Typography */
html, body, [class*="css"] {
    font-family: "Segoe UI", Arial, sans-serif;
}h1, h2, h3 {
    color: var(--white) !important;
    letter-spacing: -0.035em;}
h1 {font-size: clamp(2rem, 4vw, 3.25rem) !important;
    font-weight: 800 !important;
    line-height: 1.15 !important;}
h2 {font-weight: 750 !important;}
h3 {font-weight: 700 !important;}
[data-testid="stMarkdownContainer"] p,
[data-testid="stText"] { color: var(--navy-200);}
[data-testid="stCaptionContainer"] p {
    color: var(--navy-300) !important;}
/* 04 — Sidebar */
[data-testid="stSidebar"] { background: var(--navy-900); border-right: 1px solid var(--border);}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: var(--white) !important;}
[data-testid="stSidebar"] hr {
    border-color: var(--border);}
/* 05 — Metric cards */
[data-testid="stMetric"] {
    background: var(--navy-850);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px 20px;
    box-shadow: 0 12px 28px rgba(0, 0, 0, .14);
    transition: border-color .2s ease,
                transform .2s ease;}
[data-testid="stMetric"]:hover {
    border-color: var(--navy-500);
    transform: translateY(-2px);}
[data-testid="stMetricLabel"] p {
    color: var(--navy-300) !important;
    font-size: .83rem;
    font-weight: 600;
    letter-spacing: .025em;}
[data-testid="stMetricValue"] {
    color: var(--white) !important;
    font-weight: 800;
    letter-spacing: -.04em;}
/* 06 — Navigation tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: var(--navy-900);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 7px;
    flex-wrap: wrap;}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 9px;
    padding: 11px 17px;
    color: var(--navy-300);
    font-weight: 600;
    transition: background .2s ease;}
.stTabs [data-baseweb="tab"]:hover {
    background: var(--navy-800);
    color: var(--white);}
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background: var(--navy-600) !important;
    color: var(--white) !important;}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none;}
/* 07 — Buttons */
.stButton > button,
.stDownloadButton > button {
    border-radius: 10px;
    font-weight: 650;
    transition: all .2s ease;}
.stButton > button[kind="primary"] {
    background: var(--navy-600);
    color: var(--white);
    border: 1px solid var(--navy-500);
    padding: .65rem 1.3rem;}
.stButton > button[kind="primary"]:hover {
    background: var(--navy-500);
    border-color: var(--navy-300);
    color: var(--white);}
.stDownloadButton > button {
    background: var(--navy-800);
    color: var(--white);
    border: 1px solid var(--border);}
.stDownloadButton > button:hover {
    background: var(--navy-700);
    border-color: var(--navy-500);
    color: var(--white);}
/* 08 — Inputs */
[data-baseweb="input"] > div,
[data-baseweb="select"] > div {
    background: var(--navy-850);
    border-color: var(--border);
    color: var(--white);
    border-radius: 10px;}
input { color: var(--white) !important;}
/* 09 — Data tables */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

/* 10 — Code and logs */
[data-testid="stCode"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

/* 11 — Dividers */
hr {
    border: none;
    border-top: 1px solid var(--border);
    margin: 1.5rem 0;
}

/* 12 — Alerts */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* 13 — File uploader */
[data-testid="stFileUploaderDropzone"] {
    background: var(--navy-850);
    border: 1px dashed var(--navy-500);
    border-radius: 12px;
}

/* 14 — Responsive */
@media (max-width: 768px) {
    .block-container {
        padding-top: 1.25rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }

    h1 {
        font-size: 2rem !important;
    }

    [data-testid="stMetric"] {
        padding: 16px;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 9px 11px;
        font-size: .82rem;
    }
}

/* 15 — Reduced motion accessibility */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        transition-duration: 0.01ms !important;
        animation-duration: 0.01ms !important;
    }
}

/* MIDNIGHT AVIATION — FINISHING FIXES */

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #101D35 !important;
    border: 1px solid #2A3E5B !important;
    border-radius: 14px !important;
    padding: 8px !important;
    gap: 8px !important;
}

.stTabs button[data-baseweb="tab"] {
    color: #A9BCD7 !important;
    background: transparent !important;
    border-radius: 9px !important;
    border: none !important;
}

.stTabs button[data-baseweb="tab"][aria-selected="true"] {
    background: #304E77 !important;
    color: #F5F8FF !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background: transparent !important;
}

/* Metric values — prevent truncation */
[data-testid="stMetricValue"] {
    width: 100% !important;
}

[data-testid="stMetricValue"] > div {
    font-size: clamp(1.5rem, 2.5vw, 2.5rem) !important;
    white-space: nowrap !important;
    overflow: visible !important;
    text-overflow: clip !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    min-width: 0;
    background: #14243E !important;
    border: 1px solid #304E77 !important;
    border-radius: 14px !important;
    box-shadow: none !important;
}

/* Section titles */
h2, h3 {
    font-weight: 700 !important;
    letter-spacing: -0.025em !important;
}

/* Focus styling */
button:focus-visible {
    outline: 2px solid #A9BCD7 !important;
    outline-offset: 2px;
}
</style>
""", unsafe_allow_html=True)

st.title("✈️ Airline Passenger Satisfaction")

st.write(
    "Interactive Data Preparation & Engineering Studio"
)

st.caption(
    "EDA • Data Quality • Feature Engineering • "
    "Pipelines • Visualization • Logging"
)


# ---------------------------------
# Load dataset
# ---------------------------------
@st.cache_data
def load_default_data():
    return pd.read_csv("train.csv")


with st.sidebar:
    st.header("📂 Dataset Source")
    uploaded = st.file_uploader(
        "Upload airline CSV",
        type=["csv"]
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        signature = hashlib.sha256(raw_bytes).hexdigest()
        try:
            raw_df = pd.read_csv(io.BytesIO(raw_bytes))
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            st.stop()
        st.success("Uploaded dataset loaded!")
        st.caption(uploaded.name)
        st.caption("Uploaded CSV is treated as the input dataset.")
    else:
        try:
            raw_df = load_default_data()
        except Exception as exc:
            st.error(f"Could not load bundled dataset: {exc}")
            st.stop()

        signature = "bundled-airline-features"
        st.success("Bundled dataset loaded!")
       

    st.caption(
        "The original airline passenger dataset (train.csv) is loaded by default. "
        "You can also upload your own CSV file."
    )

    st.divider()
    st.info(
        "This project prepares and visualizes data. "
        "No machine learning model is trained."
    )


# Reset old results when the dataset changes
if st.session_state.get("dataset_signature") != signature:
    st.session_state["dataset_signature"] = signature
    st.session_state.pop("pipeline_result", None)

# Keep original data separate from engineered data
df = raw_df.copy()

# Remove export index from analysis, not from raw preview
index_cols = [
    c for c in df.columns
    if c.startswith("Unnamed:")
]
df = df.drop(columns=index_cols, errors="ignore")

# Feature engineering
delay_columns = [
    "Departure Delay in Minutes",
    "Arrival Delay in Minutes"
]

if all(c in df.columns for c in delay_columns):
    departure = pd.to_numeric(
        df["Departure Delay in Minutes"],
        errors="coerce"
    )
    arrival = pd.to_numeric(
        df["Arrival Delay in Minutes"],
        errors="coerce"
    )
    df["Total Delay"] = departure + arrival

# ---------------------------------
# Main tabs
# ---------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "01 · Explore & Visualize",
    "02 · Pipeline Builder",
    "03 · Results & Logging",
    "04 · About & Publish"
])

# ---------------------------------
# Tab 1: EDA
# ---------------------------------
with tab1:
    st.header("Exploratory Data Analysis")

    a, b, c, d = st.columns(4)

    a.metric("Passengers", f"{len(raw_df):,}")
    b.metric("Raw Columns", raw_df.shape[1])
    c.metric(
        "Missing Cells",
        f"{int(raw_df.isna().sum().sum()):,}"
    )
    d.metric(
        "Duplicate Rows",
        f"{int(raw_df.duplicated().sum()):,}"
    )

    st.subheader("Raw Dataset Preview")
    st.dataframe(
        raw_df.head(20),
        use_container_width=True
    )

    st.subheader("Data Quality Report")
    report = quality_report(raw_df)
    st.dataframe(report, use_container_width=True)

    
    st.subheader("Missing Values by Column")

    missing = (
        raw_df.isna()
        .sum()
        .reset_index()
    )
    missing.columns = ["Column", "Missing"]

    # Show only columns that contain missing values
    missing = missing[missing["Missing"] > 0]

    if not missing.empty:
        fig_missing = px.bar(
            missing,
            x="Column",
            y="Missing",
            title="Missing Values",
            text="Missing"
        )
        fig_missing.update_traces(
            textposition="outside"
        )
        st.plotly_chart(
            fig_missing,
            use_container_width=True
        )
    else:
        st.success("No missing values found in the dataset.")


    if "satisfaction" in df.columns:
        st.subheader("Passenger Satisfaction")

        counts = (
            df["satisfaction"]
            .value_counts()
            .reset_index()
        )
        counts.columns = [
            "Satisfaction",
            "Passengers"
        ]

        fig_sat = px.bar(
            counts,
            x="Satisfaction",
            y="Passengers",
            color="Satisfaction"
        )
        st.plotly_chart(
            fig_sat,
            use_container_width=True
        )

    if "Class" in df.columns:
        st.subheader("Travel Class Distribution")

        class_counts = (
            df["Class"]
            .value_counts()
            .reset_index()
        )
        class_counts.columns = [
            "Class",
            "Passengers"
        ]

        fig_class = px.bar(
            class_counts,
            x="Class",
            y="Passengers",
            color="Class"
        )
        st.plotly_chart(
            fig_class,
            use_container_width=True
        )

    if "Age" in df.columns:
        st.subheader("Age Distribution")

        age_values = pd.to_numeric(
            df["Age"], errors="coerce"
        ).dropna()

        age_counts = pd.cut(
            age_values,
            bins=20
        ).value_counts().sort_index()

        age_chart = pd.DataFrame({
            "Age Range": age_counts.index.astype(str),
            "Passengers": age_counts.values
        })

        fig_age = px.bar(
            age_chart,
            x="Age Range",
            y="Passengers",
            title="Passenger Age Distribution"
        )
        st.plotly_chart(
            fig_age,
            use_container_width=True
        )

    if (
        "satisfaction" in df.columns
        and "Class" in df.columns
    ):
        st.subheader("Satisfaction by Travel Class")

        comparison = pd.crosstab(
            df["Class"],
            df["satisfaction"],
            normalize="index"
        ) * 100

        fig_compare = px.bar(
            comparison.reset_index().melt(
                id_vars="Class",
                var_name="Satisfaction",
                value_name="Percentage"
            ),
            x="Class",
            y="Percentage",
            color="Satisfaction",
            barmode="group",
            title="Satisfaction Percentage by Class"
        )

        st.plotly_chart(
            fig_compare,
            use_container_width=True
        )

# ---------------------------------
# Tab 2: Pipeline Builder
# ---------------------------------
with tab2:
    st.header("Configure Preprocessing")

    st.write(
        "Choose the numerical and categorical columns "
        "that will enter the preprocessing pipeline."
    )

    available = list(df.columns)

    default_numeric = [
        c for c in [
            "Age",
            "Flight Distance",
            "Departure Delay in Minutes",
            "Arrival Delay in Minutes",
            "Total Delay"
        ]
        if c in available
    ]

    default_categorical = [
        c for c in [
            "Gender",
            "Customer Type",
            "Type of Travel",
            "Class"
        ]
        if c in available
    ]

    numeric_cols = st.multiselect(
        "🔢 Numerical Features",
        available,
        default=default_numeric
    )

    categorical_cols = st.multiselect(
        "🏷️ Categorical Features",
        available,
        default=default_categorical
    )

    selected = numeric_cols + categorical_cols

    if len(selected) != len(set(selected)):
        st.error(
            "A column cannot be both numerical "
            "and categorical."
        )

    elif not selected:
        st.warning(
            "Please select at least one feature."
        )

    else:
        st.subheader("Pipeline Structure")

        left, right = st.columns(2)

        with left:
            st.info(
                "**Numerical Pipeline**\n\n"
                "Median Imputation → StandardScaler"
            )

        with right:
            st.info(
                "**Categorical Pipeline**\n\n"
                "Fill Unknown → OneHotEncoder"
            )

        st.subheader("Feature Engineering")

        if "Total Delay" in df.columns:
            st.write(
                "Total Delay = Departure Delay + Arrival Delay"
            )
            st.dataframe(
                df[[
                    "Departure Delay in Minutes",
                    "Arrival Delay in Minutes",
                    "Total Delay"
                ]].head(8),
                use_container_width=True
            )

        if st.button(
            "▶ Run Preprocessing & Capture Logs",
            type="primary"
        ):
            try:
                with st.spinner(
                    "Running preprocessing pipeline..."
                ):
                    result = run_pipeline(
                        df,
                        numeric_cols,
                        categorical_cols,
                        None
                    )

                st.session_state[
                    "pipeline_result"
                ] = result

                st.success(
                    "Pipeline completed successfully! "
                    "Open Results & Logging."
                )

            except Exception as exc:
                st.session_state.pop(
                    "pipeline_result", None
                )
                st.error(
                    f"Preprocessing failed: {exc}"
                )

# ---------------------------------
# Tab 3: Results and Logging
# ---------------------------------
with tab3:
    st.header("Processing Results & Logs")

    result = st.session_state.get(
        "pipeline_result"
    )

    if result is None:
        st.warning(
            "Run the preprocessing pipeline first "
            "from the Pipeline Builder tab."
        )

    else:
        matrix = result["matrix"]

        a, b, c, d = st.columns(4)

        a.metric(
            "Processed Rows",
            f"{matrix.shape[0]:,}"
        )
        b.metric(
            "Generated Features",
            matrix.shape[1]
        )
        c.metric(
            "Missing Before",
            result["missing_before"]
        )
       
        d.metric(
            "Execution Time",
            f"{result['seconds']:.2f}s"
        )
       
        
        st.info(
            f"The original dataset contains "
            f"{int(raw_df.isna().sum().sum()):,} missing cells. "
            f"The selected features contain "
            f"{result['missing_before']:,} missing cells "
            f"before preprocessing. Derived features such as "
            f"'Total Delay' may also contain missing values "
            f"when their source columns are incomplete. "
            f"The preprocessing pipeline handles missing "
            f"numerical values using median imputation."
        )


       

        st.subheader("Before vs After Processing")

        before = result["missing_before"]

        comparison = pd.DataFrame({
            "Stage": [
                "Selected Raw Features",
                "Processed Feature Matrix"
            ],
            "Missing Values": [before, 0]
        })

        fig = px.bar(
            comparison,
            x="Stage",
            y="Missing Values",
            color="Stage"
        )
        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Numeric missing values are imputed inside "
            "the Pipeline. The readable cleaned table "
            "may still contain NaN."
        )

        st.subheader("Processed Feature Matrix Preview")

        rows = min(8, matrix.shape[0])
        cols = min(12, matrix.shape[1])

        sample = matrix[:rows, :cols]

        if hasattr(sample, "toarray"):
            sample = sample.toarray()

        preview = pd.DataFrame(
            sample,
            columns=result["features"][:cols]
        )

        st.dataframe(
            preview.round(3),
            use_container_width=True
        )

        st.subheader("📋 Execution Logs")

        st.code(
            result["logs"],
            language="text"
        )

        st.caption(
            "INFO = processing step | "
            "WARNING = data quality concern"
        )

        left, right = st.columns(2)

        with left:
            st.download_button(
                "⬇ Download Prepared CSV",
                result["cleaned"].to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name="prepared_airline_data.csv",
                mime="text/csv"
            )

        with right:
            st.download_button(
                "⬇ Download Logs",
                result["logs"],
                file_name="airline_pipeline.log",
                mime="text/plain"
            )

        st.subheader("Transform New Data")

        st.caption(
            "Upload a new CSV with the same feature "
            "columns to apply the fitted pipeline."
        )

        batch_file = st.file_uploader(
            "Upload New Batch",
            type=["csv"],
            key="new_batch"
        )

        if batch_file is not None:
            if st.button("Transform New Batch"):
                try:
                    batch = pd.read_csv(batch_file)

                    if (
                        "Total Delay"
                        in result["roles"][0]
                        and "Total Delay"
                        not in batch.columns
                        and all(
                            c in batch.columns
                            for c in delay_columns
                        )
                    ):
                        batch["Total Delay"] = (
                            pd.to_numeric(
                                batch[delay_columns[0]],
                                errors="coerce"
                            )
                            +
                            pd.to_numeric(
                                batch[delay_columns[1]],
                                errors="coerce"
                            )
                        )

                    new_matrix = transform_new_batch(
                        result["pipeline"],
                        batch,
                        *result["roles"]
                    )

                    st.success(
                        f"Transformed {new_matrix.shape[0]} "
                        f"rows into {new_matrix.shape[1]} features."
                    )

                except Exception as exc:
                    st.error(str(exc))

# ---------------------------------
# Tab 4: About
# ---------------------------------
with tab4:
    st.header("About This Project")

    st.write("""
    **Project:** Airline Passenger Satisfaction

    **Course:** Data Preparation & Engineering
    for Machine Learning

    **Objective:** Explore passenger data,
    investigate data quality, engineer useful
    features, apply preprocessing pipelines,
    and visualize the results.

    **Tools:** Python, Pandas, Scikit-learn,
    Plotly, Streamlit and Python Logging.

    **Feature Engineering:** Total Delay is
    calculated by adding departure and arrival delays.

    **Numerical Preprocessing:**
    Median Imputation and StandardScaler.

    **Categorical Preprocessing:**
    Missing Category Handling and One-Hot Encoding.

    **Important:** This application performs
    data preparation only. It does not train
    or evaluate a machine learning model.
    """)

    
    st.info(
        "The application loads the original airline passenger "
        "dataset (train.csv) by default. Users can also upload "
        "their own CSV files to explore data quality and run "
        "the preprocessing pipeline."
    )

