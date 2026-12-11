# ✈️ Airline Passenger Satisfaction
### Data Preparation & Engineering Application
An interactive data preparation application developed using Python and Streamlit to explore, clean, transform, and visualize airline passenger satisfaction data.
The project focuses on preparing a real-world dataset for further analysis and potential machine learning applications. It provides a simple interface for examining data quality, applying preprocessing techniques, and reviewing the results.

**This project focuses on data preparation. No machine learning model is trained.**
---

## 📌 Project Overview

Airline Passenger Satisfaction is a data preparation and engineering project that demonstrates how raw passenger data can be processed through an organized workflow.
The application allows users to explore the dataset, identify missing values and duplicate records, examine numerical outliers, and apply preprocessing operations to numerical and categorical features.
It also includes interactive visualizations, a configurable preprocessing pipeline, and execution logs to help users understand the steps performed during data preparation.

## 🎯 Project Objectives

The main objectives of this project are to:

- Explore and understand the original dataset.
- Identify missing values and duplicate records.
- Examine numerical outliers using the IQR method.
- Handle missing numerical and categorical values.
- Apply feature scaling and categorical encoding.
- Create an additional feature from existing delay information.
- Build reusable preprocessing pipelines.
- Visualize passenger characteristics and satisfaction patterns.
- Monitor preprocessing operations and execution time.
- Prepare structured data for further analysis.

## 📊 Dataset Information

**Dataset:** Airline Passenger Satisfaction
**Source Link:**[https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction]

The project uses the airline passenger satisfaction training dataset (`train.csv`).

| Attribute | Value |
|---|---|
| Original Records | 103,904 |
| Original Columns | 25 |
| Missing Values | 310 |
| Duplicate Rows | 0 |
| Target Column | satisfaction |

The dataset contains information about passengers, travel characteristics, flight delays, service ratings, and overall satisfaction.

Some of the main attributes include:

- Gender
- Customer Type
- Age
- Type of Travel
- Class
- Flight Distance
- Departure Delay in Minutes
- Arrival Delay in Minutes
- Satisfaction

The original dataset contains missing values in the arrival delay column. These values are handled during preprocessing.

## ✨ Application Features

### 1. Explore & Visualize

This section allows users to examine the dataset before applying preprocessing operations.

It includes:

- Dataset preview.
- Dataset dimensions.
- Column names and data types.
- Descriptive statistics.
- Interactive data visualizations.

### 2. Pipeline Builder

This section provides the main data preparation workflow.

The preprocessing operations include:

- Missing value handling.
- Duplicate detection.
- IQR-based outlier detection.
- Numerical feature scaling.
- Categorical feature encoding.
- Feature engineering.

Users can configure the preprocessing workflow through the Streamlit interface.

### 3. Results & Logging

This section displays information about preprocessing execution and its results.

It helps users review:

- Processing results.
- Data preparation operations.
- Execution logs.
- Warnings and errors.
- Processing time.

### 4. About & Publish

This section provides general information about the application, its purpose, and the project.

## 🔄 Data Preparation Techniques

### Missing Value Handling

Missing numerical values are handled using median imputation.

Categorical missing values are handled by assigning a missing category before encoding.

### Duplicate Detection

The application checks for duplicate records as part of the data quality assessment.

### Outlier Detection

The Interquartile Range (IQR) method is used to identify numerical outliers.

### Numerical Scaling

`StandardScaler` is used to standardize selected numerical features.

### Categorical Encoding

`OneHotEncoder` converts categorical values into numerical representations suitable for further analysis.

### Feature Engineering

A new feature, **Total Delay**, is created using departure and arrival delay information.

This feature provides a combined measure of flight delay duration.

## ⚙️ Preprocessing Pipeline

The project uses Scikit-learn pipelines to organize preprocessing operations.

Numerical features are processed using:

- `SimpleImputer`
- `StandardScaler`

Categorical features are processed using:

- Missing-category handling
- `OneHotEncoder`

The preprocessing steps are combined using `ColumnTransformer`.

This approach helps keep the data preparation process organized and reusable.

## 📈 Data Exploration Results

The initial dataset exploration identified the following:

| Metric | Result |
|---|---|
| Total Records | 103,904 |
| Total Columns | 25 |
| Missing Values | 310 |
| Duplicate Records | 0 |
| Satisfied Passengers | 45,025 |
| Neutral or Dissatisfied Passengers | 58,879 |

These results describe the original training dataset before preprocessing.

## 🏗️ Project Structure

```text
airline-passenger-satisfaction/
│
├── app.py
├── engine.py
├── requirements.txt
├── README.md
├── train.csv
└── airline_features.csv
```

**File descriptions:**

- `app.py` — Streamlit user interface.
- `engine.py` — Data preparation and preprocessing functions.
- `requirements.txt` — Required Python libraries.
- `README.md` — Project documentation.
- `train.csv` — Original airline passenger satisfaction dataset.
- `airline_features.csv` — Prepared dataset.

## 💻 Technologies & Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive application interface |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing and feature engineering |
| Plotly | Interactive data visualizations |
| Logging | Monitoring operations and errors |

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ayaomr2001/airline-passenger-satisfaction.git
```

### 2. Open the Project Folder

```bash
cd airline-passenger-satisfaction
```

### 3. Install the Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in a web browser.

## 🔄 Data Preparation Workflow

```text
Raw Airline Dataset
        |
        v
Data Exploration
        |
        v
Data Quality Assessment
        |
        v
Missing Value Handling
        |
        v
Outlier Detection
        |
        v
Feature Engineering
        |
        v
Numerical and Categorical Preprocessing
        |
        v
Results and Logging
        |
        v
Prepared Data
```

## 🌐 Live Application

[Airline Passenger Satisfaction — Streamlit](https://ayaomr2001-airline-passenger-satisfaction-app-pud1b5.streamlit.app)

## 📂 GitHub Repository

[Airline Passenger Satisfaction — GitHub](https://github.com/ayaomr2001/airline-passenger-satisfaction)

## 👩‍💻 Author

**Aya Omar**

Data Preparation & Engineering for Machine Learning

## 📄 Conclusion

This project demonstrates the main stages of data preparation using a real-world airline passenger satisfaction dataset.

By combining data exploration, cleaning, feature engineering, preprocessing pipelines, visualization, and logging in one interactive application, the project provides a practical example of how raw data can be prepared for further analysis.

The main focus is on building an organized and reusable data preparation workflow rather than training a machine learning model.

---

*Developed for academic and educational purposes.*
