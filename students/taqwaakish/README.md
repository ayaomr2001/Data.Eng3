# 🍽️ Recipe DataForge Studio

### Intelligent Data Preparation & Visualization Platform

\<p align="center">
&#x20; An interactive data preparation platform built with Python and Streamlit.
&#x20; Designed to clean, transform, analyze, and prepare recipe review data
&#x20; through an integrated and user-friendly interface.
\</p>

---

## 📌 Overview

Recipe DataForge Studio is an interactive data engineering and preparation
application developed to simplify the process of preparing raw datasets
for further analysis and machine learning workflows.

The platform provides a structured workflow for exploring data,
identifying quality issues, applying preprocessing techniques,
transforming features, monitoring execution, and exporting processed results.

The project uses a real-world Recipe Reviews and User Feedback dataset.

## 🎯 Project Objectives

- Explore and understand raw datasets.
- Identify data quality issues.
- Handle missing values and duplicate records.
- Detect and treat numerical outliers.
- Prepare numerical, categorical, and text features.
- Generate numerical representations of text.
- Monitor data preparation operations.
- Export cleaned and transformed datasets.

## 📊 Dataset Information

**Dataset:** Recipe Reviews and User Feedback Dataset

| Attribute        |  Value |
| ---------------- | -----: |
| Original Rows    | 18,182 |
| Original Columns |     15 |
| Missing Values   |      2 |
| Duplicate Rows   |      0 |
| Unique Recipes   |    100 |

The dataset contains recipe information, user feedback,
ratings, engagement metrics, and textual reviews.

## ✨ Main Features

### 1. Overview

Provides a general summary of the dataset and the platform.

### 2. Data Explorer

- Dataset preview.
- Column information and data types.
- Descriptive statistics.
- Interactive data visualizations.

### 3. Data Quality

- Missing value analysis.
- Duplicate detection.
- Data quality indicators.
- Column-level quality reports.

### 4. Pipeline Studio

An integrated data preparation workflow that includes:

- Data validation.
- Text cleaning.
- Missing value imputation.
- Duplicate removal.
- Outlier detection and treatment using IQR.
- Numerical feature scaling using StandardScaler.
- Categorical feature encoding using OneHotEncoder.
- Text vectorization using TF-IDF.

### 5. Results & Monitor

- Processing results.
- Generated feature information.
- Execution logs.
- Before-and-after comparisons.
- Processing time monitoring.

### 6. Export Center

Allows users to export:

- Cleaned dataset.
- Generated feature names.
- Processed feature matrix in NPZ format.

## ⚙️ Technologies & Libraries

| Technology   | Purpose                                    |
| ------------ | ------------------------------------------ |
| Python       | Core programming language                  |
| Streamlit    | Interactive web application                |
| Pandas       | Data manipulation                          |
| NumPy        | Numerical operations                       |
| Scikit-learn | Data preprocessing and feature engineering |
| Plotly       | Interactive visualizations                 |
| SciPy        | Sparse matrix export                       |

## 🏗️ Project Structure

```text
Recipe_DataForge_Studio/
│
├── app.py
├── engine.py
├── requirements.txt
├── README.md
├── .gitignore
├── Recipe Reviews and User Feedback Dataset.csv
```

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
```

### 2. Navigate to the Project Directory

```bash
cd Recipe_DataForge_Studio
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 🔄 Data Preparation Workflow

```text
Raw Dataset
     |
     v
Data Exploration
     |
     v
Data Quality Assessment
     |
     v
Data Cleaning
     |
     v
Feature Engineering
     |
     v
Validation & Monitoring
     |
     v
Export Processed Data
```

## 📈 Processing Results

The following results represent the latest successful pipeline execution
using the selected numerical, categorical, and text features.

| Metric                 | Result |
| ---------------------- | -----: |
| Original Rows          | 18,182 |
| Original Columns       |     15 |
| Processed Rows         | 18,182 |
| Generated Features     |  1,106 |
| Duplicate Rows Removed |      0 |

**Note:** The generated feature count includes numerical features,
categorical encoded features, and TF-IDF text features.
The number of generated features may vary depending on the selected columns
and the text vocabulary.

Missing values in selected features are handled through the pipeline's
imputation steps. The processed feature matrix is validated to ensure
it does not contain NaN or infinite values.

## 👩‍💻 Author

**Taqwa Faisal Akish**

Data Science and Artificial Intelligence

---

## 📄 License

This project was developed for academic and educational purposes.
