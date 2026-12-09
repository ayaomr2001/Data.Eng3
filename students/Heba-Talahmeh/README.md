
# NYC Airbnb Data Preparation and Visualization

## Project Overview

This project is an interactive data preparation and visualization application built using Python and Streamlit.

The application uses the NYC Airbnb 2019 dataset to explore raw data, identify data quality issues, clean and preprocess the data, and create meaningful visualizations.

It also includes data validation, feature engineering, text preprocessing using TF-IDF, and execution logging.



## Dataset Description

The project uses the NYC Airbnb Open Data dataset from Kaggle.

Dataset Source:
https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data

The original dataset contains 48,895 rows and 16 columns.

It includes information about:
- Airbnb listings.
- Host information.
- Neighbourhoods and locations.
- Room types.
- Prices and minimum nights.
- Number of reviews.
- Availability throughout the year.

The dataset was selected to demonstrate data cleaning, preprocessing, feature engineering, and data visualization techniques.



## Project Features

- Dataset overview and exploration.
- Data cleaning and handling missing values.
- Duplicate detection and data validation.
- Feature engineering.
- Categorical data encoding using One-Hot Encoding.
- Numerical data scaling using StandardScaler.
- Text preprocessing using Regular Expressions.
- Text vectorization using TF-IDF.
- Interactive data visualizations.
- Dynamic filters for neighbourhood groups and room types.
- Execution logs using Python logging.



## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Regular Expressions (re)
- Python Logging
- TF-IDF
- Git and GitHub



## Installation and Run

1. Clone or download the project from GitHub.
2. Open the project folder.
3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Make sure the dataset file `AB_NYC_2019.csv` is in the project folder.
5. Run the Streamlit application:

```bash
streamlit run app.py
```

## Project Structure

```text
Airbnb_Data_Preparation/
│
├── app.py
├── AB_NYC_2019.csv
├── AB_NYC_2019_Preprocessed.csv
├── requirements.txt
└── README.md
```

### Files Description

- `app.py`: Contains the Streamlit application and data preparation pipeline.
- `AB_NYC_2019.csv`: The original dataset.
- `AB_NYC_2019_Preprocessed.csv`: The cleaned and preprocessed dataset.
- `requirements.txt`: Lists the required Python libraries.
- `README.md`: Provides project information and instructions.



## Data Preparation Workflow

The application follows these main steps:

1. Load the original Airbnb dataset.
2. Explore the dataset and identify data quality issues.
3. Handle missing values based on their meaning and remove invalid records.
4. Validate the data.
5. Apply feature engineering and categorical encoding.
6. Scale numerical features.
7. Clean listing names and apply TF-IDF text vectorization.
8. Display visualizations, preprocessing results, and execution logs.


## Live Demo

You can access the deployed application here:

https://nyc-airbnb-data-preparation-v5m58sweouvcxymgda2pjj.streamlit.app/
