# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 01:12:17 2026

@author: VICTUS
"""


import streamlit as st
import pandas as pd
import os

from sklearn.feature_extraction.text import (
    CountVectorizer,
    ENGLISH_STOP_WORDS
)


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="Women Clothing Reviews",
    page_icon="👗",
    layout="wide"
)


# ==========================================
# 2. Load Dataset
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv("cleaned_dataset.csv")


try:
    df = load_data()
except FileNotFoundError:
    st.error("Dataset file not found. Please check the file location.")
    st.stop()


# ==========================================
# 3. Project Title
# ==========================================

st.title("👗 Women Clothing Reviews Analysis")

st.write(
    """
    Welcome to the Women Clothing Reviews Analysis Dashboard!

    This application explores customer reviews, ratings,
    recommendations, and customer feedback using
    Data Engineering and Natural Language Processing.
    """
)

st.divider()


# ==========================================
# 4. Create Tabs
# ==========================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "💬 Customer Reviews",
    "🔍 NLP Analysis",
    "💡 Insights"
])


# ==========================================
# TAB 1: OVERVIEW
# ==========================================

with tab1:

    st.header("Project Overview")

    st.info(
        "This dashboard helps understand customer satisfaction "
        "and identify common issues in women's clothing reviews."
    )

    # Key Performance Indicators

    st.subheader("Key Performance Indicators")

    col1, col2, col3, col4 = st.columns(4)

    total_reviews = len(df)

    average_rating = df["Rating"].mean()

    recommendation_rate = (
        df["Recommended IND"].mean() * 100
    )

    positive_percentage = (
        df["Rating"].isin([4, 5]).mean() * 100
    )

    with col1:
        st.metric("Total Reviews", f"{total_reviews:,}")

    with col2:
        st.metric("Average Rating", f"{average_rating:.2f} / 5")

    with col3:
        st.metric(
            "Recommendation Rate",
            f"{recommendation_rate:.1f}%"
        )

    with col4:
        st.metric(
            "Positive Reviews",
            f"{positive_percentage:.1f}%"
        )

    st.divider()

    # Rating Distribution

    st.subheader("Distribution of Customer Ratings")

    rating_counts = (
        df["Rating"]
        .value_counts()
        .sort_index()
    )

    st.bar_chart(
        rating_counts,
        horizontal=True
    )

    # Recommendation Distribution

    st.subheader("Customer Recommendation Analysis")

    recommendation_counts = (
        df["Recommended IND"]
        .value_counts()
        .rename(
            index={
                0: "Not Recommended",
                1: "Recommended"
            }
        )
    )

    st.bar_chart(recommendation_counts)

    # Average Rating by Department

    st.subheader("Average Rating by Department")

    department_columns = [
        col for col in df.columns
        if col.startswith("Department Name_")
        and col != "Department Name_Unknown"
    ]

    department_rating = {}

    for col in department_columns:

        department_name = col.replace(
            "Department Name_", ""
        )

        department_rating[department_name] = (
            df.loc[df[col] == 1, "Rating"].mean()
        )

    department_rating = (
        pd.Series(department_rating)
        .dropna()
        .sort_values()
    )

    if not department_rating.empty:
        st.bar_chart(
            department_rating,
            horizontal=True
        )
    else:
        st.warning("Department information is not available.")


# ==========================================
# TAB 2: CUSTOMER REVIEWS
# ==========================================

with tab2:

    st.header("Customer Reviews Explorer")

    st.write(
        "Search and filter customer reviews "
        "to explore customer feedback."
    )

    # Search

    search_text = st.text_input(
        "Search Reviews",
        placeholder="Enter a keyword..."
    )

    # Rating Filter

    available_ratings = sorted(
        df["Rating"].dropna().unique().tolist()
    )

    selected_rating = st.multiselect(
        "Filter by Rating",
        options=available_ratings,
        default=available_ratings
    )

    # Department Filter

    department_columns = [
        col for col in df.columns
        if col.startswith("Department Name_")
        and col != "Department Name_Unknown"
    ]

    department_options = [
        col.replace("Department Name_", "")
        for col in department_columns
    ]

    selected_department = st.multiselect(
        "Filter by Department",
        options=department_options,
        default=department_options
    )

    # Apply Filters

    filtered_df = df.copy()

    filtered_df = filtered_df[
        filtered_df["Rating"].isin(selected_rating)
    ]

    if selected_department:

        selected_department_columns = [
            "Department Name_" + dept
            for dept in selected_department
        ]

        filtered_df = filtered_df[
            filtered_df[selected_department_columns]
            .eq(1)
            .any(axis=1)
        ]

    else:
        filtered_df = filtered_df.iloc[0:0]

    if search_text:

        filtered_df = filtered_df[
            filtered_df["Review Text"]
            .fillna("")
            .str.contains(
                search_text,
                case=False,
                na=False
            )
        ]

    # Display Results

    st.divider()

    st.subheader("Filtered Customer Reviews")

    st.write(
        f"Number of matching reviews: {len(filtered_df):,}"
    )

    display_columns = [
        col for col in [
            "Age",
            "Title",
            "Review Text",
            "Rating",
            "Recommended IND",
            "Positive Feedback Count"
        ]
        if col in filtered_df.columns
    ]

    st.dataframe(
        filtered_df[display_columns],
        use_container_width=True
    )


# ==========================================
# TAB 3: NLP ANALYSIS
# ==========================================

with tab3:

    st.header("Natural Language Processing Analysis")

    st.write(
        """
        This section analyzes customer review text
        to identify frequently used words in positive
        and negative rating groups.
        """
    )

    # Select Text Column

    if "Processed Review" in df.columns:
        text_column = "Processed Review"

    elif "Cleaned Review" in df.columns:
        text_column = "Cleaned Review"

    else:
        text_column = "Review Text"

    if text_column not in df.columns:

        st.warning("Review text column is not available.")

    else:

        # Separate Reviews Based on Ratings

        positive_reviews = (
            df.loc[
                df["Rating"].isin([4, 5]),
                text_column
            ]
            .dropna()
            .astype(str)
        )

        negative_reviews = (
            df.loc[
                df["Rating"].isin([1, 2]),
                text_column
            ]
            .dropna()
            .astype(str)
        )

        positive_reviews = positive_reviews[
            positive_reviews.str.strip().ne("")
        ]

        negative_reviews = negative_reviews[
            negative_reviews.str.strip().ne("")
        ]

        # Display Review Counts

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Positive Reviews",
                f"{len(positive_reviews):,}"
            )

        with col2:
            st.metric(
                "Negative Reviews",
                f"{len(negative_reviews):,}"
            )

        st.divider()

        # Prepare Stop Words

        custom_stop_words = list(
            set(ENGLISH_STOP_WORDS) - {
                "not", "no", "nor"
            }
        )

        # Function to Extract Frequent Words

        def get_top_words(reviews, top_n=10):

            if len(reviews) == 0:
                return pd.Series(dtype="int64")

            vectorizer = CountVectorizer(
                stop_words=custom_stop_words,
                max_features=1000
            )

            try:

                word_matrix = vectorizer.fit_transform(
                    reviews
                )

                word_counts = (
                    word_matrix.sum(axis=0).A1
                )

                words = (
                    vectorizer.get_feature_names_out()
                )

                top_words = pd.Series(
                    word_counts,
                    index=words
                ).sort_values(
                    ascending=False
                ).head(top_n)

                return top_words.sort_values()

            except ValueError:
                return pd.Series(dtype="int64")

        # Extract Top Words

        positive_top_words = get_top_words(
            positive_reviews
        )

        negative_top_words = get_top_words(
            negative_reviews
        )

        # Display Charts

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Positive Reviews")

            if not positive_top_words.empty:

                st.bar_chart(
                    positive_top_words,
                    horizontal=True
                )

            else:
                st.info("No positive review words available.")

        with col2:

            st.subheader("Negative Reviews")

            if not negative_top_words.empty:

                st.bar_chart(
                    negative_top_words,
                    horizontal=True
                )

            else:
                st.info("No negative review words available.")

        st.caption(
            "Positive reviews: ratings 4–5. "
            "Negative reviews: ratings 1–2. "
            "Rating 3 is excluded from this comparison.")
            
# ==========================================
# Review Length Analysis
# ==========================================

        st.divider()
        
        st.subheader("Review Length Analysis")
        
        st.write(
            "Compare the average review length across different ratings."
        )
        
        # Use original review text for length analysis
        length_column = (
            "Review Text"
            if "Review Text" in df.columns
            else text_column
        )
        
        length_data = df[["Rating", length_column]].dropna().copy()
        
        # Count words in each review
        length_data["Word Count"] = (
            length_data[length_column]
            .astype(str)
            .str.split()
            .str.len()
        )
        
        # Calculate average review length for each rating
        avg_length = (
            length_data.groupby("Rating")["Word Count"]
            .mean()
            .sort_index()
        )
        
        st.write("Average Number of Words per Rating")
        
        st.bar_chart(avg_length, horizontal=True)
        
         
# ==========================================
# Most Frequent Words by Rating
# ==========================================

        st.divider()
        
        st.subheader("Most Frequent Words by Rating")
        
        st.write(
            "Explore the most frequently used words "
            "for each customer rating."
        )
        
        selected_nlp_rating = st.selectbox(
            "Select Customer Rating",
            options=sorted(df["Rating"].dropna().unique())
        )
        
        rating_reviews = (
            df.loc[
                df["Rating"] == selected_nlp_rating,
                text_column
            ]
            .dropna()
            .astype(str)
        )
        
        rating_top_words = get_top_words(
            rating_reviews,
            top_n=10
        )
        
        if not rating_top_words.empty:
        
            st.write(
                f"Most frequent words for Rating {selected_nlp_rating}"
            )
        
            st.bar_chart(
                rating_top_words,
                horizontal=True
            )
        
        else:
            st.info("No review words available for this rating.")
       

# ==========================================
# TAB 4: INSIGHTS
# ==========================================

with tab4:

    st.header("Project Insights")

    st.write(
        "Key observations based on customer ratings "
        "and recommendations."
    )

    # Average Rating Insight

    if average_rating >= 4:

        st.success(
            f"Customers show a generally positive experience. "
            f"The average rating is {average_rating:.2f} out of 5."
        )

    else:

        st.warning(
            f"The average rating is {average_rating:.2f} out of 5. "
            "There may be opportunities to improve customer satisfaction."
        )

    # Recommendation Insight

    st.info(
        f"{recommendation_rate:.1f}% of customers "
        "recommended the products."
    )

    # Positive and Negative Review Insights

    st.subheader("Review Sentiment Groups")

    st.write(
        f"- Positive rating group (4–5): "
        f"{df['Rating'].isin([4, 5]).sum():,} reviews"
    )

    st.write(
        f"- Negative rating group (1–2): "
        f"{df['Rating'].isin([1, 2]).sum():,} reviews"
    )

    st.write(
        f"- Neutral rating group (3): "
        f"{df['Rating'].eq(3).sum():,} reviews"
    )

    st.divider()

    st.subheader("Conclusion")

    st.write(
        """
        Analyzing customer reviews helps identify satisfaction
        patterns, understand customer feedback, and discover
        potential product improvement areas.

        These findings can support better product quality
        and customer experience decisions.
        """
        
    )

# ==========================================
# DATA QUALITY SUMMARY
# ==========================================

    st.divider()
        
    st.subheader("Data Quality Summary")
       
    # Dataset Information
        
    total_rows = df.shape[0]
    total_columns = df.shape[1]
        
    missing_values = df.isnull().sum().sum()
        
    duplicate_rows = df.duplicated().sum()
        
    complete_values = df.notnull().sum().sum()
        
    total_values = df.size
    
    data_completeness = (
           complete_values / total_values * 100
           if total_values > 0 else 0
        )
        
        # Display Metrics
        
    col1, col2, col3, col4 = st.columns(4)
        
    with col1:
           st.metric("Total Rows", f"{total_rows:,}")
        
    with col2:
        st.metric("Total Columns", total_columns)
        
    with col3:
        st.metric("Missing Values", f"{missing_values:,}")
        
    with col4:
        st.metric("Duplicate Rows", f"{duplicate_rows:,}")
        
        st.metric(
            "Data Completeness",
            f"{data_completeness:.2f}%"
        )
        
        # Missing Values by Column
        
    st.subheader("Missing Values by Column")
        
    missing_by_column = (
            df.isnull()
            .sum()
            .reset_index()
        )
        
    missing_by_column.columns = [
            "Column",
            "Missing Values"
        ]
        
    missing_by_column = missing_by_column[
            missing_by_column["Missing Values"] > 0
        ].sort_values(
            by="Missing Values",
            ascending=False
        )
        
    if missing_by_column.empty:
        
            st.success("No missing values found in the dataset.")
        
    else:
        
            st.dataframe(
                missing_by_column,
                use_container_width=True,
                hide_index=True
            )
        
        # Data Types
        
    st.subheader("Dataset Data Types")
        
    data_types = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values
        })
        
    st.dataframe(
            data_types,
            use_container_width=True,
            hide_index=True
        )
    st.subheader("Execution Logs")

    if os.path.exists("project (10).log"):
      with open("project (10).log", "r", encoding="utf-8") as file:
        log_content = file.read()

      st.text_area(
        "Project Execution Logs",
        log_content,
        height=300
    )
    else:
     st.info("No execution logs found.")
 