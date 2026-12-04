
import io
#بتساعد اتعامل مع البيانات الموجوده يالذاكره كانها ملفات استخدمتها في في Export Center حتى نسمح ب تنزيل الملفات داخل المشروع بصيغه مناسبه يعني بتساعد ب تخزين البيانات بشكل مؤقت في الذاكره

import streamlit as st
#مكتبة مسؤولة عن بناء واجهة التطبيق
import pandas as pd
import numpy as np


import plotly.express as px
#عشان اعمل فيجوليز
from scipy.sparse import save_npz
     #حفظ المصفوفات المتناثرة (Sparse Matrices) بصيغةnpz  استخدمتها في في Export Center 

from engine import (
    quality_report,
    #لإنشاء تقرير عن جودة البيانات
    run_pipeline,
    #لتشغيل عملية تجهيز البيانات وتحويلها
    
)



# PAGE CONFIGURATION

st.set_page_config(
    page_title="Recipe DataForge Studio",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)



# PREMIUM COLOR THEMES

THEMES = {
    "blue": (
        "#123D68", "#1976B9", "#60C7FF",
        "#E0F2FE", "rgba(56,189,248,0.35)"
    ),
    "purple": (
        "#45217A", "#7738C8", "#C4A5FF",
        "#F0E7FF", "rgba(168,85,247,0.40)"
    ),
    "pink": (
        "#76294F", "#C13E79", "#FF91C8",
        "#FFE4F1", "rgba(236,72,153,0.35)"
    ),
    "green": (
        "#145B4B", "#168B70", "#6EE7B7",
        "#D1FAE5", "rgba(16,185,129,0.35)"
    ),
    "orange": (
        "#85420F", "#C66A18", "#FDBA74",
        "#FFEDD5", "rgba(249,115,22,0.35)"
    ),
    "cyan": (
        "#10546B", "#087F9E", "#67E8F9",
        "#CFFAFE", "rgba(6,182,212,0.35)"
    ),
}

CHART_COLORS = [
    "#A78BFA",
    "#38BDF8",
    "#F472B6",
    "#34D399",
    "#FBBF24",
    "#FB7185"
]



# GLOBAL CSS

st.markdown("""
<style>
/* Dataset Upload - Dark Premium Fix */

[data-testid="stFileUploader"] {
    background-color: #211B35 !important;
    border: 1px solid #00D6C9 !important;
    border-radius: 14px !important;
    padding: 15px !important;
}

[data-testid="stFileUploader"] section {
    background-color: #211B35 !important;
    border: 1px dashed #00D6C9 !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploader"] section > div {
    background-color: #211B35 !important;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small {
    color: #FFFFFF !important;
}

[data-testid="stFileUploader"] button {
    background-color: #392B59 !important;
    color: #FFFFFF !important;
    border: 1px solid #00D6C9 !important;
    border-radius: 8px !important;
}

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #090D1C;
    --panel: #141C32;
    --purple: #A78BFA;
    --teal: #2DD4BF;
    --text: #F1F5F9;
    --muted: #A5B4CC;
}

/* General */
html, body, [class*="css"], .stApp {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: #090D1C !important;
}


[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(
            ellipse at 10% 0%,
            rgba(124,58,237,0.23),
            transparent 38%
        ),
        radial-gradient(
            ellipse at 95% 90%,
            rgba(20,184,166,0.16),
            transparent 38%
        ),
        linear-gradient(
            135deg,
            #090D1C,
            #111A32 55%,
            #1B1535
        ) !important;
}

[data-testid="stMain"] {
    background: transparent !important;
}

[data-testid="stHeader"] {
    background: rgba(9,13,28,0.85) !important;
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}


/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #10182D,
        #21143D
    ) !important;

    border-right: 1px solid rgba(167,139,250,0.25);
}

[data-testid="stSidebar"] * {
    color: #E9E7FF;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 9px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: rgba(139,92,246,0.10);
    border: 1px solid rgba(167,139,250,0.20);
    border-radius: 13px;
    padding: 11px 14px;
    transition: all 0.25s ease;
    width: 100%;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(139,92,246,0.25);
    border-color: #A78BFA;
    transform: translateX(3px);
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(
        100deg,
        #7138C8,
        #3B82F6
    );

    border-color: #C4B5FD;
    box-shadow: 0 5px 20px rgba(124,58,237,0.40);
}


/* Headings and Text */
h1, h2, h3 {
    color: #D8C8FF !important;
    font-weight: 700 !important;
}

p, label {
    color: #DCE5F5;
}


/* Metric Cards */
[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #1A2542,
        #252044
    ) !important;

    border: 1px solid rgba(167,139,250,0.35) !important;
    padding: 18px !important;
    border-radius: 18px !important;

    box-shadow: 0 8px 25px rgba(0,0,0,0.22);
}

[data-testid="stMetricLabel"] {
    color: #C4B5FD !important;
}

[data-testid="stMetricValue"] {
    color: white !important;
    font-weight: 800 !important;
}


/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(
        100deg,
        #7C3AED,
        #2563EB
    ) !important;

    color: white !important;
    border: 1px solid rgba(196,181,253,0.35) !important;
    border-radius: 13px !important;
    font-weight: 600 !important;
    padding: 12px 20px !important;

    box-shadow: 0 5px 18px rgba(124,58,237,0.30);
    transition: all 0.25s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(
        100deg,
        #9333EA,
        #0D9488
    ) !important;

    transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(45,212,191,0.25);
}


/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(167,139,250,0.30);
    border-radius: 15px;
    overflow: hidden;
}


/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 9px;
}

.stTabs [data-baseweb="tab"] {
    background: rgba(124,58,237,0.13);
    border-radius: 11px 11px 0 0;
    padding: 11px 20px;
    color: #D8D5F5;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(
        100deg,
        #7138C8,
        #2563EB
    ) !important;

    color: white !important;
}


/* Inputs */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div {
    background: #1B2545 !important;
    border-color: #6474A5 !important;
    border-radius: 11px !important;
}


/* Alerts */
[data-testid="stAlert"] {
    border-radius: 14px;
}


/* Dividers */
hr {
    border-color: rgba(167,139,250,0.25) !important;
}


/* Plotly Charts */
[data-testid="stPlotlyChart"] {
    background: rgba(20,28,50,0.75);
    border: 1px solid rgba(167,139,250,0.25);
    border-radius: 18px;
    padding: 12px;

    box-shadow: 0 7px 22px rgba(0,0,0,0.18);
}


/* Scrollbar */
::-webkit-scrollbar {
    width: 9px;
}

::-webkit-scrollbar-track {
    background: #0B1020;
}

::-webkit-scrollbar-thumb {
    background: linear-gradient(
        #8B5CF6,
        #14B8A6
    );

    border-radius: 10px;
}
/* Fix Sidebar Header Background */

[data-testid="stSidebar"] [data-testid="stVerticalBlock"],
[data-testid="stSidebar"] [data-testid="stMarkdown"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    background: transparent !important;
    background-color: transparent !important;
    box-shadow: none !important;
}

</style>
""", unsafe_allow_html=True)



def render_html(html: str):
    """Render HTML without unwanted indentation."""
    clean = " ".join(
        line.strip()
        for line in html.splitlines()
    )

    st.markdown(
        clean,
        unsafe_allow_html=True
    )

#داله لتصميم الصفحات
def page_header(icon, title, subtitle, theme="purple"):

    g1, g2, border, _, glow = THEMES[theme]

    render_html(f"""
    <div style="
        background:linear-gradient(
            120deg,
            {g1}CC,
            {g2}66,
            transparent
        );

        border:1px solid {border}55;
        border-radius:22px;
        padding:28px 30px;
        margin-bottom:24px;

        box-shadow:0 8px 28px {glow};
    ">

        <div style="
            font-size:42px;
            line-height:1.2;
        ">
            {icon}
        </div>

        <h1 style="
            color:#FFFFFF !important;
            font-size:34px;
            margin:8px 0 4px 0;
        ">
            {title}
        </h1>

        <p style="
            color:#E2E8F0;
            font-size:15px;
            margin:0;
        ">
            {subtitle}
        </p>

    </div>
    """)


def stat_card(icon, label, value, subtext, theme):

    g1, g2, border, label_color, glow = THEMES[theme]

    render_html(f"""
    <div style="
        background:linear-gradient(
            145deg,
            {g1},
            {g2}
        );

        border:1px solid {border};
        border-radius:18px;
        padding:22px;

        min-height:160px;
        margin-bottom:12px;

        box-shadow:0 6px 20px {glow};

        transition:transform 0.25s ease;
    ">

        <div style="font-size:30px;">
            {icon}
        </div>

        <div style="
            color:{label_color};
            font-size:13px;
            letter-spacing:1.5px;
            font-weight:600;
            margin-top:10px;
        ">
            {label}
        </div>

        <div style="
            color:white;
            font-size:34px;
            font-weight:800;
            line-height:1.2;
        ">
            {value}
        </div>

        <div style="
            color:{label_color};
            font-size:13px;
            opacity:0.9;
            margin-top:4px;
        ">
            {subtext}
        </div>

    </div>
    """)


def section_title(icon, title, desc=""):

    desc_html = (
        f'<div style="color:#A5B4CC;'
        f'font-size:14px;margin-top:3px;">'
        f'{desc}</div>'
        if desc else ""
    )

    render_html(f"""
    <div style="
        border-left:5px solid #8B5CF6;
        padding:5px 0 5px 14px;
        margin:24px 0 16px 0;
    ">

        <div style="
            color:#E9E5FF;
            font-size:22px;
            font-weight:700;
        ">
            {icon} {title}
        </div>

        {desc_html}

    </div>
    """)


def step_card(number, title, desc, theme):

    g1, g2, border, label_color, glow = THEMES[theme]

    render_html(f"""
    <div style="
        display:flex;
        align-items:center;
        gap:16px;

        background:linear-gradient(
            120deg,
            {g1}DD,
            {g2}88
        );

        border:1px solid {border}88;
        border-radius:16px;
        padding:16px 20px;
        margin:18px 0 10px 0;

        box-shadow:0 4px 16px {glow};
    ">

        <div style="
            background:white;
            color:{g1};

            width:42px;
            height:42px;
            border-radius:50%;

            display:flex;
            align-items:center;
            justify-content:center;

            font-weight:800;
            font-size:19px;
            flex-shrink:0;
        ">
            {number}
        </div>

        <div>
            <div style="
                color:white;
                font-size:18px;
                font-weight:700;
            ">
                {title}
            </div>

            <div style="
                color:{label_color};
                font-size:13px;
            ">
                {desc}
            </div>
        </div>

    </div>
    """)


def info_card(icon, title, desc, theme):

    g1, g2, border, label_color, glow = THEMES[theme]

    render_html(f"""
    <div style="
        background:linear-gradient(
            145deg,
            {g1},
            {g2}
        );

        border:1px solid {border};
        border-radius:18px;
        padding:20px;

        min-height:130px;
        margin-bottom:12px;

        box-shadow:0 6px 20px {glow};
    ">

        <div style="font-size:28px;">
            {icon}
        </div>

        <div style="
            color:white;
            font-size:18px;
            font-weight:700;
            margin-top:6px;
        ">
            {title}
        </div>

        <div style="
            color:{label_color};
            font-size:13px;
            margin-top:4px;
        ">
            {desc}
        </div>

    </div>
    """)


def style_fig(fig, height=420):

    fig.update_layout(
        template="plotly_dark",

        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",

        font=dict(
            color="white",
            family="Poppins"
        ),

        height=height,

        margin=dict(
            l=20,
            r=20,
            t=60,
            b=20
        ),

        title_font=dict(
            size=18,
            color="#C4B5FD"
        )
    )

    return fig


# SIDEBAR


st.sidebar.markdown(
    '<div style="text-align:center;padding:15px 0 8px 0;">'
    '<div style="font-size:48px;">🍽️</div>'
    '<div style="font-size:23px;font-weight:800;color:#C4B5FD;">Recipe DataForge</div>'
    '<div style="font-size:12px;color:#A5B4CC;margin-top:5px;">Intelligent Data Preparation Studio</div>'
    '</div>',
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Data Explorer",
        "Data Quality",
        "Pipeline Studio",
        "Results & Monitor",
        "Export Center"
    ]
)
st.sidebar.divider()

st.sidebar.markdown("### 📂 Dataset Upload")

uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)



# LOAD DATASET

DATA_PATH = "Recipe Reviews and User Feedback Dataset.csv"

@st.cache_data
def load_data(file_bytes=None):
    if file_bytes is not None:
        from io import BytesIO
        return pd.read_csv(BytesIO(file_bytes))

    return pd.read_csv(DATA_PATH)

#اول اشي بشوف اذا المستخدم رفع ملف بقرا الملف المرفوع اذا لا بقرا ملف الي انا ثبتت الباث اله 
if uploaded_file is not None:
    df = load_data(uploaded_file.getvalue())
    #بجيب محتوى الملف     بعدين بحمل الداتا 
else:
    df = load_data()
#اذا ما رفعت الملف بقرا وبحمل بيانات الداتا الي انا ثبتت الباث تبعها    

total_rows = df.shape[0]
total_columns = df.shape[1]

total_cells = total_rows * total_columns

missing_values = int(
    df.isnull().sum().sum()
)
#بفحص كل القيم المفقوده في كل عمود وبشوف الناتج الكلي بعدين بجمع العدد الكلي وبحولها ل انتجر

duplicate_rows = int(
    df.duplicated().sum()
)
# بحسب التكرارات 

missing_pct = (
    missing_values / total_cells * 100
    if total_cells else 0
)
#بحسب نسبه القيم المفقوده 

duplicate_pct = (
    duplicate_rows / total_rows * 100
    if total_rows else 0
)
#حساب نسبه التكرار 
#حسبت النسب عشان استخدمت قيمتهم في في حساب Quality Score داخل صفحة Data Quality


# OVERVIEW PAGE


if page == "Overview":

    st.markdown("""
        <div style="
            background: linear-gradient(120deg, #241044, #493078, #087E8B);
            padding: 30px;
            border-radius: 20px;
            border: 2px solid #A78BFA;
            text-align: center;
            margin-bottom: 22px;
            box-shadow: 0 5px 20px rgba(124, 58, 237, 0.25);
        ">
            <h1 style="color: white; margin: 0;">
                🍽️ Recipe DataForge Studio
            </h1>
            <h3 style="color: #C4B5FD; margin-bottom: 0;">
                Intelligent Data Representation and Visualization Platform
            </h3>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div style="
            background: linear-gradient(110deg, #102B46, #164E63);
            border: 2px solid #22D3EE;
            border-radius: 16px;
            padding: 22px;
            margin-bottom: 25px;
        ">
            <h3 style="color: #67E8F9; margin-top: 0;">
                ✨ Smart Platform
            </h3>
            <p style="color: #F1F5F9; font-size: 16px; margin-bottom: 0;">
                An intelligent platform designed to explore, clean, prepare,
                transform, and visualize recipe review data through an
                organized and interactive data preparation workflow.
            </p>
        </div>
    """, unsafe_allow_html=True)

    total_records = len(df)
    total_columns = len(df.columns)
    missing_values = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    metrics = [
        ("📊", "Total Records", total_records, "#6D28D9", "#A78BFA"),
        ("📁", "Total Columns", total_columns, "#075985", "#38BDF8"),
        ("⚠️", "Missing Values", missing_values, "#9D174D", "#F472B6"),
        ("🔁", "Duplicate Rows", duplicate_rows, "#065F46", "#34D399")
    ]

    cols = st.columns(4)

    for col, (emoji, label, value, bg, border_color) in zip(cols, metrics):
        with col:
            st.markdown(f"""
                <div style="
                    background: linear-gradient(145deg, {bg}, #172033);
                    border: 2px solid {border_color};
                    border-radius: 17px;
                    padding: 23px 12px;
                    text-align: center;
                    min-height: 145px;
                    box-shadow: 0 5px 15px rgba(0,0,0,0.2);
                ">
                    <div style="font-size: 27px;">{emoji}</div>
                    <div style="
                        color: #E2E8F0;
                        font-size: 15px;
                        margin: 8px 0;
                    ">{label}</div>
                    <div style="
                        color: white;
                        font-size: 30px;
                        font-weight: bold;
                    ">{value:,}</div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.divider()

    st.subheader("📊 Dataset Visualization")

    numeric_cols = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_cols = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    fig = None

    if "stars" in df.columns:

        st.subheader("⭐ Recipe Ratings Distribution")

        ratings = df["stars"].value_counts().sort_index()

        fig = px.bar(
            x=ratings.index,
            y=ratings.values,
            labels={
                "x": "Rating",
                "y": "Number of Reviews"
            },
            title="Distribution of Recipe Ratings",
            color=ratings.values,
            color_continuous_scale="Purples"
        )
#اذا ما في ستارز البرنامج ينتقل للتنعامل مع الاعمده الرقهميه 
    elif numeric_cols:

        selected_column = st.selectbox(
            "Choose a numeric column",
            numeric_cols
        )

        fig = px.histogram(
            df,
            x=selected_column,
            title=f"Distribution of {selected_column}",
            color_discrete_sequence=["#A78BFA"]
        )
        #اذا ما في اعمده رقميه بشتغل بشكل تلقائي على الاعمده الفئويه 
    elif categorical_cols:

        selected_column = st.selectbox(
            "Choose a categorical column",
            categorical_cols
        )

        category_counts = (
            df[selected_column]
            .value_counts()
            .rename_axis(selected_column)
            .reset_index(name="count")
        )

        fig = px.bar(
            category_counts,
            x=selected_column,
            y="count",
            title=f"Distribution of {selected_column}",
            color_discrete_sequence=["#2DD4BF"]
        )

    if fig is not None:

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.info("No suitable columns available for visualization.")

    
    
# DATA EXPLORER PAGE


elif page == "Data Explorer":

    page_header(
        "🔍",
        "Data Explorer",
        "Explore your original recipe reviews dataset.",
        "blue"
    )

    memory_mb = (
        df.memory_usage(deep=True).sum()
        / (1024 ** 2)
    )

    numeric_count = len(
        df.select_dtypes(include="number").columns
    )

    col1, col2, col3, col4 = st.columns(
        4,
        gap="medium"
    )

    with col1:
        stat_card(
            "📊",
            "TOTAL ROWS",
            f"{total_rows:,}",
            "Records",
            "blue"
        )

    with col2:
        stat_card(
            "📋",
            "TOTAL COLUMNS",
            f"{total_columns}",
            "Features",
            "purple"
        )

    with col3:
        stat_card(
            "🔢",
            "NUMERIC COLUMNS",
            f"{numeric_count}",
            "Numbers",
            "cyan"
        )

    with col4:
        stat_card(
            "💾",
            "MEMORY USAGE",
            f"{memory_mb:.1f} MB",
            "In memory",
            "orange"
        )

    tab1, tab2, tab3, tab4 = st.tabs([
        "📄 Preview",
        "🧬 Column Information",
        "📈 Statistics",
        "📊 Visualizations"
    ])

    
    with tab1:

        rows_to_display = st.slider(
            "Select number of rows",
            min_value=5,
            max_value=100,
            value=10
        )

        preview_df = df.head(rows_to_display)
        st.dataframe(
            preview_df,
            use_container_width=True
        )
                 
    with tab2:

        column_info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null Values": df.notnull().sum().values,
            "Missing Values": df.isnull().sum().values
        })

        st.dataframe(
            column_info,
            use_container_width=True
        )

    with tab3:

        st.dataframe(
            df.describe().T,
            #استخدمتها عشان نبدل الصفوف بالاعمده عشان يكون الجدول عند العرض احسن للقراءه 
            use_container_width=True
        )

    
        
    with tab4:

        chart_layout = dict(
            template="plotly_dark",
            paper_bgcolor="#141C32",
            plot_bgcolor="#141C32",
            font=dict(
                family="Poppins",
                color="#E2E8F0",
                size=12
            ),
            title=dict(
                font=dict(
                    color="#C4B5FD",
                    size=18
                ),
                x=0.02
            ),
            margin=dict(l=30, r=25, t=60, b=45),
            xaxis=dict(
                gridcolor="#26334D",
                zerolinecolor="#26334D"
            ),
            yaxis=dict(
                gridcolor="#26334D",
                zerolinecolor="#26334D"
            ),
            hoverlabel=dict(
                bgcolor="#202B45",
                font_color="#FFFFFF"
            )
        )

        st.subheader("Numeric Distribution")

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_columns:

            selected_numeric = st.selectbox(
                "Choose numeric column",
                numeric_columns,
                key="explorer_numeric"
            )

            fig = px.histogram(
                df,
                x=selected_numeric,
                title=f"Distribution of {selected_numeric}",
                color_discrete_sequence=["#3B82F6"],
                opacity=0.85
            )

            fig.update_layout(**chart_layout)

            fig.update_traces(
                marker_line_color="#93C5FD",
                marker_line_width=0.5
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("No numeric columns available.")
        
        st.divider()

        st.subheader("Categorical Distribution")

        categorical_columns = df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        if categorical_columns:

            selected_categorical = st.selectbox(
                "Choose categorical column",
                categorical_columns,
                key="explorer_categorical"
            )

            category_counts = (
                df[selected_categorical]
                .value_counts()
                .head(15)
                .reset_index()
            )

            category_counts.columns = [
                selected_categorical,
                "Count"
            ]

            fig = px.bar(
                category_counts,
                x=selected_categorical,
                y="Count",
                title=f"Distribution of {selected_categorical}",
                color_discrete_sequence=["#8B5CF6"]
            )

            fig.update_layout(**chart_layout)

            fig.update_traces(
                marker_line_color="#C4B5FD",
                marker_line_width=0.5
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("No categorical columns available.")
        
        st.divider()

        st.subheader("Outlier Detection")

        box_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if box_columns:

            selected_box = st.selectbox(
                "Choose numeric column for Box Plot",
                box_columns,
                key="explorer_box"
            )

            fig = px.box(
                df,
                y=selected_box,
                title=f"Box Plot of {selected_box}",
                color_discrete_sequence=["#22D3EE"],
                points="outliers"
            )

            fig.update_layout(**chart_layout)

            fig.update_traces(
                marker=dict(
                    color="#F59E0B",
                    size=6
                ),
                line=dict(
                    color="#22D3EE",
                    width=2
                ),
                fillcolor="rgba(34, 211, 238, 0.20)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("No numeric columns available for Box Plot.")



# DATA QUALITY PAGE


elif page == "Data Quality":

    page_header(
        "🛡️",
        "Data Quality",
        "Analyze the quality of your dataset.",
        "pink"
    )

    quality_score = max(
        0.0,
        100 - missing_pct - duplicate_pct
    )

    quality_theme = (
        "green"
        if quality_score >= 90
        else (
            "orange"
            if quality_score >= 70
            else "pink"
        )
    )


    col1, col2, col3, col4 = st.columns(
        4,
        gap="medium"
    )

    with col1:
        stat_card(
            "⚠️",
            "MISSING VALUES",
            f"{missing_values:,}",
            f"{missing_pct:.2f}% of all cells",
            "pink"
        )

    with col2:
        stat_card(
            "🔄",
            "DUPLICATE ROWS",
            f"{duplicate_rows:,}",
            f"{duplicate_pct:.2f}% of all rows",
            "orange"
        )

    with col3:
        stat_card(
            "📋",
            "TOTAL COLUMNS",
            f"{total_columns}",
            "Features",
            "purple"
        )

    with col4:
        stat_card(
            "✅",
            "QUALITY SCORE",
            f"{quality_score:.4f}%",
            "Simple completeness score",
            quality_theme
        )


    section_title(
        "📋",
        "Column Quality Report",
        "Per-column quality checks"
    )

    report = quality_report(df)
    #هون عملت استدعاء من ملف engine

    st.dataframe(
        report,
        use_container_width=True
    )


    section_title(
        "🕳️",
        "Missing Values Analysis",
        "Columns that contain missing values"
    )
    
    missing_data = df.isnull().sum()

    if missing_data.sum() > 0:

        missing_report = pd.DataFrame({
            "Column": missing_data.index,
            "Missing Values": missing_data.values,
            "Missing Percentage": (
                missing_data.values / len(df) * 100
            )
        })

        missing_report = missing_report.sort_values(
            by="Missing Values",
            ascending=True
        )

        missing_fig = px.bar(
            missing_report,
            x="Missing Values",
            y="Column",
            orientation="h",
            text="Missing Values",
            title="Missing Values Across All Columns",
            color="Missing Values",
            color_continuous_scale=[
                "#26334D",
                "#8B5CF6",
                "#C4B5FD"
            ],
            custom_data=["Missing Percentage"]
        )

        missing_fig.update_traces(
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Missing Values: %{x}<br>"
                "Missing Percentage: %{customdata[0]:.4f}%"
                "<extra></extra>"
            )
        )

        missing_fig.update_layout(
            yaxis=dict(
                categoryorder="total ascending"
            ),
            xaxis=dict(
                title="Number of Missing Values",
                gridcolor="#26334D"
            ),
            showlegend=False,
            coloraxis_showscale=False,
            height=520
        )

        st.plotly_chart(
            style_fig(missing_fig),
            use_container_width=True
        )

    else:

        st.success(
            "No missing values found!"
        )


# PIPELINE STUDIO PAGE


elif page == "Pipeline Studio":

    page_header(
        "⚙️",
        "Pipeline Studio",
        "Configure and execute your data preparation pipeline.",
        "purple"
    )


    step_card(
        1,
        "Select Numeric Features",
        "These columns are imputed and scaled.",
        "blue"
    )

    
    # Detect columns automatically from uploaded dataset
    
    excluded_feature_cols = [
    "Unnamed: 0",
    "recipe_number",
    "recipe_code",
    "created_at",
    "comment_id",
    "user_id",
    "user_name"
]
    numeric_options = [col for col in df.select_dtypes(include=["number"]).columns.tolist()if col not in excluded_feature_cols
    ]
    
    categorical_options = [col for col in df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()if col not in excluded_feature_cols
   ]

    text_options = [col for col in categorical_options if df[col].dropna().astype(str).str.len().mean() > 30
    ]

    categorical_options = [col for col in categorical_options if col not in text_options
    ]

    numeric_columns = st.multiselect(
        "Choose numeric columns",
        options=numeric_options,
        default=numeric_options
    )

    categorical_columns = st.multiselect(
        "Choose categorical columns",
        options=categorical_options,
        default=categorical_options
    )

    text_column = st.selectbox(
        "Choose text column",
        options=["None"] + text_options
    )

    if text_column == "None":
        text_column = None



    st.divider()


    if st.button(
        "🚀 Run Data Pipeline",
        use_container_width=True
    ):

        with st.spinner(
            "Processing your dataset..."
        ):

            try:

                results = run_pipeline(
                    #هون استدعيت من ملف ال engine 
                    df,
                    numeric=numeric_columns,
                    categorical=categorical_columns,
                    text_col=text_column
                )

                (
                    cleaned,
                    matrix,
                    pipeline,
                    features,
                    logs,
                    missing_before,
                    duplicates,
                    seconds,
                    roles
                ) = results


                st.session_state[
                    "pipeline_results"
                ] = results


                st.success(
                    "Pipeline executed successfully!"
                )


                col1, col2, col3 = st.columns(
                    3,
                    gap="medium"
                )

                with col1:

                    stat_card(
                        "📊",
                        "PROCESSED ROWS",
                        f"{matrix.shape[0]:,}",
                        "Rows after cleaning",
                        "blue"
                    )

                with col2:

                    stat_card(
                        "🧩",
                        "GENERATED FEATURES",
                        f"{matrix.shape[1]:,}",
                        "Columns in matrix",
                        "purple"
                    )

                with col3:

                    stat_card(
                        "⏱️",
                        "EXECUTION TIME",
                        f"{seconds:.3f} s",
                        "Total pipeline time",
                        "green"
                    )


            except Exception as e:
#نخزن المعلومات الخطا في متغير e          
                st.error(
                    f"Pipeline Error: {e}"
                )


# RESULTS & MONITOR PAGE


elif page == "Results & Monitor":

    page_header(
        "📊",
        "Results & Execution Monitor",
        "Review what the pipeline produced.",
        "cyan"
    )

    if "pipeline_results" not in st.session_state:
        #بنتاكد اذا شغلنا البيبلاين ولا لا               

        st.info(
            "Please run the Pipeline Studio first."
        )

    else:

        (
            cleaned,
            matrix,
            pipeline,
            features,
            logs,
            missing_before,
            duplicates,
            seconds,
            roles
        ) = st.session_state["pipeline_results"]

        st.success(
            "Pipeline results are available!"
        )
       
        col1, col2, col3, col4 = st.columns(
            4,
            gap="medium"
        )

        with col1:
            stat_card(
                "📊",
                "PROCESSED ROWS",
                f"{matrix.shape[0]:,}",
                "Rows in matrix",
                "blue"
            )

        with col2:
            stat_card(
                "🧩",
                "GENERATED FEATURES",
                f"{matrix.shape[1]:,}",
                "Columns in matrix",
                "purple"
            )

        with col3:
            stat_card(
                "🔄",
                "ORIGINAL DUPLICATES",
                f"{duplicates:,}",
                "Found before cleaning",
                "pink"
            )

        with col4:
            stat_card(
                "⏱️",
                "EXECUTION TIME",
                f"{seconds:.3f} s",
                "Total pipeline time",
                "green"
            )

        tab1, tab2, tab3, tab4 = st.tabs([
            "📋 Processed Data",
            "🔧 Generated Features",
            "📝 Execution Logs",
            "📊 Before & After"
        ])

        with tab1:

            st.dataframe(
                cleaned.head(10),
                use_container_width=True
            )

        with tab2:

            st.write(
                f"Total Features: {len(features)}"
            )

            st.dataframe(
                pd.DataFrame({
                    "Feature Name": features
                }).head(30),
                use_container_width=True
            )

        with tab3:

            if isinstance(logs, str):
                log_text = logs
            else:
                log_text = "\n".join(logs)

            st.code(
                log_text,
                language="text",
                wrap_lines=False
            )

        with tab4:

            st.subheader("Dataset Comparison")

            missing_before_total = sum(
                missing_before.values()
            )

            missing_after_total = int(
                cleaned.isnull().sum().sum()
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Original Shape",
                    f"{df.shape[0]:,} × {df.shape[1]}"
                )

            with col2:
                st.metric(
                    "Cleaned Shape",
                    f"{cleaned.shape[0]:,} × {cleaned.shape[1]}"
                )

            with col3:
                st.metric(
                    "Processed Features",
                    f"{matrix.shape[1]:,}"
                )

            st.divider()

            st.subheader("Missing Values Comparison")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Before Processing",
                    f"{missing_before_total:,}"
                )

            with col2:
                st.metric(
                    "After Cleaning",
                    f"{missing_after_total:,}",
                    delta=(
                        missing_after_total
                        - missing_before_total
                    ),
                    delta_color="inverse"
                )

            st.divider()

            st.subheader("Rows Comparison")

            rows_comparison = pd.DataFrame({
                "Dataset": ["Original", "Processed"],
                "Rows": [
                    df.shape[0],
                    matrix.shape[0]
                ]
            })

            fig_rows = px.bar(
                rows_comparison,
                x="Dataset",
                y="Rows",
                color="Dataset",
                title="Original vs Processed Rows",
                color_discrete_sequence=[
                    "#3B82F6",
                    "#8B5CF6"
                ]
            )

            fig_rows.update_layout(
                template="plotly_dark",
                paper_bgcolor="#141C32",
                plot_bgcolor="#141C32",
                font=dict(
                    family="Poppins",
                    color="#E2E8F0"
                ),
                showlegend=False
            )

            st.plotly_chart(
                fig_rows,
                use_container_width=True
            )

            st.subheader("Columns Comparison")

            columns_comparison = pd.DataFrame({
                "Dataset": [
                    "Original Columns",
                    "Generated Features"
                ],
                "Count": [
                    df.shape[1],
                    matrix.shape[1]
                ]
            })

            fig_columns = px.bar(
                columns_comparison,
                x="Dataset",
                y="Count",
                color="Dataset",
                title="Original Columns vs Generated Features",
                color_discrete_sequence=[
                    "#22D3EE",
                    "#8B5CF6"
                ]
            )

            fig_columns.update_layout(
                template="plotly_dark",
                paper_bgcolor="#141C32",
                plot_bgcolor="#141C32",
                font=dict(
                    family="Poppins",
                    color="#E2E8F0"
                ),
                showlegend=False
            )

            st.plotly_chart(
                fig_columns,
                use_container_width=True
            )

           
# EXPORT CENTER PAGE


elif page == "Export Center":

    page_header(
        "📦",
        "Export Center",
        "Download your processed data and pipeline outputs.",
        "green"
    )


    if "pipeline_results" not in st.session_state:

        st.warning(
            "Please run the Pipeline Studio first "
            "to generate exportable results."
        )

    else:

        (
            cleaned,
            matrix,
            pipeline,
            features,
            logs,
            missing_before,
            duplicates,
            seconds,
            roles
        ) = st.session_state[
            "pipeline_results"
        ]


        st.success(
            "Your processed files are ready for export!"
        )


        cleaned_csv = cleaned.to_csv(
            index=False
        ).encode("utf-8")


        features_csv = pd.DataFrame({
            "Feature Name": features
        }).to_csv(
            index=False
        ).encode("utf-8")


        matrix_buffer = io.BytesIO()

        save_npz(
            matrix_buffer,
            matrix
        )


        col1, col2, col3 = st.columns(
            3,
            gap="medium"
        )


        with col1:

            info_card(
                "🧹",
                "Cleaned Dataset",
                "The cleaned data as a CSV file.",
                "blue"
            )

            st.download_button(
                label="⬇️ Download Cleaned Dataset",

                data=cleaned_csv,

                file_name="cleaned_recipe_data.csv",

                mime="text/csv",

                use_container_width=True
            )


        with col2:

            info_card(
                "🏷️",
                "Feature Names",
                "List of generated features as CSV.",
                "purple"
            )

            st.download_button(
                label="⬇️ Download Feature Names",

                data=features_csv,

                file_name="generated_features.csv",

                mime="text/csv",

                use_container_width=True
            )


        with col3:

            info_card(
                "🧮",
                "Processed Matrix",
                "Sparse matrix in NPZ format.",
                "pink"
            )

            st.download_button(
                label="⬇️ Download Processed Matrix",

                data=matrix_buffer.getvalue(),

                file_name="processed_matrix.npz",

                mime="application/octet-stream",

                use_container_width=True
            )
