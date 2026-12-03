"""Customer Personality Analysis: reusable preparation engine.

Data source: https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis
No machine-learning model is trained in this project.
"""
import io
import logging
import uuid

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

EDUCATION_ORDER = ["Basic", "2n Cycle", "Graduation", "Master", "PhD"]
SPENDING_COLS = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts",
                 "MntSweetProducts", "MntGoldProds"]
PURCHASE_COLS = ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]
REQUIRED_COLS = ["ID", "Year_Birth", "Education", "Marital_Status", "Income",
                 "Dt_Customer", "Response"]


def quality_report(df):
    """Describe each column before/after cleaning."""
    return pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing": df.isna().sum().values,
        "Missing %": (df.isna().mean() * 100).round(2).values,
        "Unique": df.nunique(dropna=True).values,
    })


def iqr_outliers(series):
    """Return outlier rows according to the 1.5*IQR rule; do not delete them."""
    values = pd.to_numeric(series, errors="coerce")
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    if pd.isna(iqr) or iqr == 0:
        return pd.Series(False, index=series.index), (q1, q3, iqr, np.nan, np.nan)
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flags = (values < lower) | (values > upper)
    return flags.fillna(False), (q1, q3, iqr, lower, upper)


def clean_customer_data(df, logger=None):
    """Safe cleaning: no automatic outlier/age deletion; original is unchanged."""
    missing_columns = sorted(set(REQUIRED_COLS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Required columns missing: {missing_columns}")
    cleaned = df.copy()
    original_rows = len(cleaned)
    duplicates = int(cleaned.duplicated().sum())
    if duplicates:
        cleaned = cleaned.drop_duplicates().copy()
    cleaned = cleaned.reset_index(drop=True)

    # Normalize string formatting, not meanings.
    for col in ("Education", "Marital_Status"):
        cleaned[col] = cleaned[col].astype("string").str.strip().replace("", pd.NA)
    # Use ordinary numpy.nan so scikit-learn imputers can handle missing categories.
    for col in ("Education", "Marital_Status"):
        cleaned[col] = cleaned[col].astype(object).where(cleaned[col].notna(), np.nan)
    # Clearly inappropriate labels become Unknown; Alone is kept for review.
    bad_labels = cleaned["Marital_Status"].isin(["Absurd", "YOLO"])
    unusual_categories = int(bad_labels.sum())
    cleaned.loc[bad_labels, "Marital_Status"] = "Unknown"

    cleaned["Income"] = pd.to_numeric(cleaned["Income"], errors="coerce")
    invalid_income = int((cleaned["Income"] < 0).sum())
    cleaned.loc[cleaned["Income"] < 0, "Income"] = np.nan

    cleaned["Year_Birth"] = pd.to_numeric(cleaned["Year_Birth"], errors="coerce")
    cleaned["Dt_Customer"] = pd.to_datetime(
        cleaned["Dt_Customer"], format="%d-%m-%Y", errors="coerce")
    invalid_dates = int(cleaned["Dt_Customer"].isna().sum())

    # Dataset reflects roughly 2012-2014; ages outside 18-100 at 2014 need review.
    unusual_birth = (cleaned["Year_Birth"] < 1914) | (cleaned["Year_Birth"] > 1996)
    unusual_birth_count = int(unusual_birth.sum())

    audit = {
        "rows_before": original_rows,
        "rows_after": len(cleaned),
        "exact_duplicates_removed": duplicates,
        "invalid_marital_labels_changed": unusual_categories,
        "negative_incomes_changed_to_missing": invalid_income,
        "dates_needing_review": invalid_dates,
        "birth_years_needing_review": unusual_birth_count,
        "missing_income_before_imputation": int(cleaned["Income"].isna().sum()),
    }
    if logger is not None:
        logger.info("Cleaning completed: %d → %d rows", original_rows, len(cleaned))
        logger.info("Exact duplicates removed: %d", duplicates)
        logger.info("Invalid marital labels set to Unknown: %d", unusual_categories)
        if invalid_income or invalid_dates or unusual_birth_count:
            logger.warning("Needs review: negative income=%d, invalid dates=%d, unusual birth years=%d",
                           invalid_income, invalid_dates, unusual_birth_count)
        logger.info("Missing Income values will use a TRAINING-only median")
    return cleaned, audit


def engineer_features(cleaned):
    """Create interpretable features from each customer's own row."""
    features = cleaned.copy()
    features["Customer_Year"] = features["Dt_Customer"].dt.year
    features["Customer_Month"] = features["Dt_Customer"].dt.month
    # Approximate age at registration; exact birthday is unavailable.
    features["Age_at_Enrollment"] = features["Customer_Year"] - features["Year_Birth"]
    available_spend = [c for c in SPENDING_COLS if c in features]
    available_purchase = [c for c in PURCHASE_COLS if c in features]
    if available_spend:
        features["Total_Spending"] = features[available_spend].sum(axis=1, min_count=1)
    if available_purchase:
        features["Total_Purchases"] = features[available_purchase].sum(axis=1, min_count=1)
    if {"Kidhome", "Teenhome"}.issubset(features.columns):
        features["Children_Home"] = features["Kidhome"] + features["Teenhome"]
    return features


def build_pipeline(x_train, scaling="standard"):
    """Use train data to select feature roles and create fitted transformers."""
    if scaling not in ("standard", "minmax"):
        raise ValueError("Scaling must be 'standard' or 'minmax'")
    categorical = [c for c in ["Marital_Status"] if c in x_train.columns]
    ordinal = [c for c in ["Education"] if c in x_train.columns]
    numbers = x_train.select_dtypes(include="number").columns.tolist()
    numeric = [c for c in numbers if x_train[c].nunique(dropna=True) > 2]
    binary = [c for c in numbers if 1 < x_train[c].nunique(dropna=True) <= 2]
    # Binary features stay at 0/1. Constant columns are intentionally dropped.
    scaler = StandardScaler() if scaling == "standard" else MinMaxScaler()
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler),
        ]), numeric))
    if binary:
        transformers.append(("binary", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]), binary))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    if ordinal:
        transformers.append(("education", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(categories=[EDUCATION_ORDER],
                                        handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), ordinal))
    if not transformers:
        raise ValueError("No features available to preprocess")
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0), {
        "numerical": numeric, "binary": binary,
        "categorical": categorical, "ordinal": ordinal,
    }


def run_pipeline(raw, scaling="standard"):
    """Fit on train only, transform test; collect logs for future Streamlit app."""
    stream = io.StringIO()
    logger = logging.getLogger("customer_final." + uuid.uuid4().hex)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
    logger.addHandler(handler)
    try:
        logger.info("STEP 1: Reading %d rows and %d columns", *raw.shape)
        cleaned, audit = clean_customer_data(raw, logger=logger)
        logger.info("STEP 2: Checking possible Income outliers using IQR")
        flags, bounds = iqr_outliers(cleaned["Income"])
        logger.warning("IQR flagged %d Income values; kept for review (not automatically deleted)",
                       int(flags.sum()))
        logger.info("STEP 3: Engineering customer features")
        enriched = engineer_features(cleaned)
        target = "Response"
        if enriched[target].isna().any():
            raise ValueError("Response must not have missing values")
        # Exclude identifiers, target, redundant date/year, and dataset constants.
        exclude = ["ID", "Response", "Dt_Customer", "Year_Birth", "Z_CostContact", "Z_Revenue"]
        x = enriched.drop(columns=exclude, errors="ignore")
        y = enriched[target]
        logger.info("STEP 4: Splitting train/test 80%%/20%% before learned transformations")
        can_stratify = y.value_counts().min() >= 2 and y.nunique() > 1
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=42,
            stratify=y if can_stratify else None)
        logger.info("STEP 5: Fitting %s preprocessing on TRAIN only", scaling)
        pipeline, roles = build_pipeline(x_train, scaling=scaling)
        train_matrix = pipeline.fit_transform(x_train)
        test_matrix = pipeline.transform(x_test)
        if not np.isfinite(train_matrix).all() or not np.isfinite(test_matrix).all():
            raise ValueError("Output matrix contains missing or infinite values")
        # The complete readable cleaned CSV uses a median learned on TRAIN only.
        median_income = x_train["Income"].median()
        if pd.isna(median_income):
            raise ValueError("Training Income has no valid values for imputation")
        cleaned_complete = cleaned.copy()
        cleaned_complete["Income"] = cleaned_complete["Income"].fillna(median_income)
        audit["income_imputation_training_median"] = float(median_income)
        logger.info("Income missing values filled for cleaned CSV using training median %.2f", median_income)
        logger.info("STEP 6: Validation complete: train %s, test %s", train_matrix.shape, test_matrix.shape)
        return {
            "cleaned": cleaned_complete,
            "cleaned_before_imputation": cleaned,
            "engineered": enriched,
            "audit": audit,
            "roles": roles,
            "train_matrix": train_matrix,
            "test_matrix": test_matrix,
            "features": pipeline.get_feature_names_out().tolist(),
            "pipeline": pipeline,
            "X_train": x_train,
            "X_test": x_test,
            "y_train": y_train,
            "y_test": y_test,
            "outlier_flags": flags,
            "outlier_bounds": bounds,
            "logs": stream.getvalue(),
        }
    except Exception:
        logger.exception("Processing failed")
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()
