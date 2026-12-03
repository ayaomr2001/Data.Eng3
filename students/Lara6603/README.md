# Customer Personality Data Studio

An interactive data preparation and visualization project built with Python and Streamlit for **Data Preparation & Engineering for Machine Learning**.

## Dataset

[Customer Personality Analysis — Kaggle](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis)

Use the **original** `marketing_campaign.csv` file from Kaggle. Its values are separated by tabs (`sep="\t"`). Place that file in `data/marketing_campaign.csv` or upload it in the app sidebar.

## What the app does

- EDA: dataset preview, numerical/categorical summaries, missing values, duplicates
- Visualizations: histogram, box plot, and category counts
- Cleaning: data type corrections, missing income, duplicate removal, invalid-category handling, unusual-year flags
- IQR: flags potential income outliers without automatically removing them
- Feature engineering: registration year/month, approximate age, spending/purchase totals
- Encoding: one-hot for marital status, ordinal for education
- Scaling: StandardScaler or MinMaxScaler using train-only fitted transformations
- Logs: Python `logging` shown inside Streamlit with downloadable text log
- Downloads: cleaned CSV (before encoding/scaling)

**No Machine Learning model training is required or performed.**

## Files

- `app.py`: user interface and charts
- `engine.py`: reusable data preparation, pipeline, and logging functions
- `requirements.txt`: Python dependencies
- `data/marketing_campaign.csv`: original dataset (add the original downloaded file)

## Run locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy

Upload this folder to a **public** GitHub repository. Deploy through [Streamlit Community Cloud](https://share.streamlit.io/) with `app.py` as the main file. Verify the published app using the original dataset.

## Notes on data quality

The application reviews possible IQR outliers and unusually old birth years rather than deleting them without verification. Exact duplicate rows are removed if found. Missing numeric values are imputed using a median learned on training data. Encoding and scaling are learned on training data and applied to the test split to avoid data leakage.

The `Education` category order is an explicit modeling assumption and may require additional domain justification, particularly for `2n Cycle`.
