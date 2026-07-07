"""
❤️ Heart Disease Prediction — Advanced ML Dashboard
UCI Heart Disease Dataset · Binary Classification
Logistic Regression + Decision Tree · ROC-AUC · Confusion Matrix · Feature Importance
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc,
    precision_score, recall_score, f1_score
)
from sklearn.inspection import permutation_importance
import warnings, io

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="CardioSense AI",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════
# DESIGN SYSTEM — Luxury Medical Aesthetic
# Deep space navy + electric cyan + crimson pulse
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Syne:wght@700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --navy-900: #040B14;
    --navy-800: #070F1A;
    --navy-700: #0B1622;
    --navy-600: #0F1E2E;
    --navy-500: #142338;
    --cyan-400: #00E5FF;
    --cyan-300: #67F0FF;
    --cyan-200: #B3F8FF;
    --crimson: #FF2D55;
    --crimson-soft: #FF6B85;
    --green: #00F5A0;
    --amber: #FFB800;
    --purple: #7C3AED;
    --text-primary: #E8F4FD;
    --text-secondary: #8BA8C4;
    --text-muted: #4A6A88;
    --glass: rgba(0, 229, 255, 0.04);
    --glass-border: rgba(0, 229, 255, 0.12);
    --glass-hover: rgba(0, 229, 255, 0.08);
}

/* ── Reset & Base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
    color: var(--text-primary) !important;
}

.stApp {
    background: var(--navy-900);
    background-image:
        radial-gradient(ellipse 80% 50% at 20% 10%, rgba(0,180,220,0.07) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 80%, rgba(124,58,237,0.06) 0%, transparent 55%),
        radial-gradient(ellipse 40% 30% at 60% 30%, rgba(255,45,85,0.04) 0%, transparent 50%);
    min-height: 100vh;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--navy-800) 0%, var(--navy-900) 100%) !important;
    border-right: 1px solid var(--glass-border) !important;
}
section[data-testid="stSidebar"] > div { padding: 1.5rem 1rem; }

/* ── Metric Cards ── */
[data-testid="stMetric"] {
    background: var(--glass);
    border: 1px solid var(--glass-border);
    border-radius: 20px;
    padding: 1.4rem 1.6rem;
    position: relative;
    overflow: hidden;
    transition: all 0.35s cubic-bezier(0.23, 1, 0.32, 1);
    backdrop-filter: blur(20px);
}
[data-testid="stMetric"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--cyan-400), transparent);
    opacity: 0.6;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    background: var(--glass-hover);
    border-color: rgba(0,229,255,0.25);
    box-shadow: 0 20px 60px rgba(0,0,0,0.5), 0 0 40px rgba(0,229,255,0.06);
}
[data-testid="stMetric"] label {
    color: var(--text-secondary) !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    font-family: 'JetBrains Mono', monospace !important;
}
[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: var(--text-primary) !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
    line-height: 1.1;
}
[data-testid="stMetricDelta"] { font-size: 0.8rem !important; }

/* ── Typography ── */
h1 {
    font-family: 'Syne', sans-serif !important;
    font-weight: 800 !important;
    font-size: 2.6rem !important;
    letter-spacing: -0.5px;
    background: linear-gradient(135deg, #FFFFFF 0%, var(--cyan-300) 60%, var(--cyan-400) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1 !important;
}
h2 {
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    color: var(--text-primary) !important;
    letter-spacing: -0.3px;
}
h3 {
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    color: var(--text-secondary) !important;
    font-size: 0.9rem !important;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: rgba(4, 11, 20, 0.8);
    border: 1px solid var(--glass-border);
    border-radius: 14px;
    padding: 5px;
    backdrop-filter: blur(10px);
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 10px;
    color: var(--text-muted);
    font-weight: 500;
    font-size: 0.85rem;
    padding: 9px 18px;
    border: none;
    transition: all 0.2s ease;
    font-family: 'DM Sans', sans-serif !important;
}
.stTabs [data-baseweb="tab"]:hover { color: var(--text-secondary) !important; }
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0,229,255,0.15), rgba(0,229,255,0.08)) !important;
    color: var(--cyan-400) !important;
    border: 1px solid rgba(0,229,255,0.2) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--cyan-400) 0%, #00B8D4 100%) !important;
    color: var(--navy-900) !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 0.75rem 2rem !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.3px;
    font-family: 'DM Sans', sans-serif !important;
    transition: all 0.3s cubic-bezier(0.23, 1, 0.32, 1) !important;
    box-shadow: 0 4px 20px rgba(0,229,255,0.25), 0 0 0 0 rgba(0,229,255,0.4) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) scale(1.02) !important;
    box-shadow: 0 8px 30px rgba(0,229,255,0.4) !important;
}
.stButton > button:active { transform: translateY(0) scale(0.99) !important; }

/* ── Selectbox / Radio / Slider ── */
.stSelectbox [data-baseweb="select"] > div {
    background: var(--glass) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
}
.stRadio > div { gap: 0.5rem; }
.stRadio label { color: var(--text-secondary) !important; }
.stSlider [data-testid="stSlider"] > div > div > div {
    background: var(--cyan-400) !important;
}

/* ── Alerts ── */
.stAlert {
    border-radius: 14px !important;
    border: none !important;
    backdrop-filter: blur(10px);
}
div[data-testid="stInfo"] {
    background: rgba(0,229,255,0.06) !important;
    border: 1px solid rgba(0,229,255,0.15) !important;
}
div[data-testid="stSuccess"] {
    background: rgba(0,245,160,0.06) !important;
    border: 1px solid rgba(0,245,160,0.15) !important;
}
div[data-testid="stWarning"] {
    background: rgba(255,184,0,0.06) !important;
    border: 1px solid rgba(255,184,0,0.15) !important;
}
div[data-testid="stError"] {
    background: rgba(255,45,85,0.08) !important;
    border: 1px solid rgba(255,45,85,0.2) !important;
}

/* ── Expander ── */
.streamlit-expanderHeader {
    background: var(--glass) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 12px !important;
    color: var(--text-secondary) !important;
    font-weight: 600 !important;
}

/* ── Dataframe ── */
.stDataFrame { border-radius: 14px !important; overflow: hidden; }
iframe { border-radius: 14px !important; }

/* ── Divider ── */
hr { border-color: var(--glass-border) !important; margin: 1.5rem 0 !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--navy-800); }
::-webkit-scrollbar-thumb { background: var(--navy-500); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-muted); }

/* ── Section Label ── */
.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--cyan-400);
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
    opacity: 0.8;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# PLOTTING THEME
# ══════════════════════════════════════════════════════════════════
BG       = "#040B14"
CARD_BG  = "#070F1A"
PANEL    = "#0B1622"
CYAN     = "#00E5FF"
CRIMSON  = "#FF2D55"
GREEN    = "#00F5A0"
AMBER    = "#FFB800"
PURPLE   = "#7C3AED"
TEXT     = "#E8F4FD"
MUTED    = "#4A6A88"
GRID     = "#0F1E2E"

def style_fig(fig, axes_list=None):
    fig.patch.set_facecolor(BG)
    if axes_list:
        for ax in (axes_list if isinstance(axes_list, list) else [axes_list]):
            ax.set_facecolor(CARD_BG)
            ax.tick_params(colors=TEXT, labelsize=9.5)
            ax.xaxis.label.set_color(TEXT)
            ax.yaxis.label.set_color(TEXT)
            ax.title.set_color(TEXT)
            for sp in ax.spines.values():
                sp.set_edgecolor(GRID)
            ax.grid(color=GRID, linestyle="--", linewidth=0.5, alpha=0.8)
            ax.set_axisbelow(True)


# ══════════════════════════════════════════════════════════════════
# DATASET — UCI Heart Disease (built-in fallback)
# ══════════════════════════════════════════════════════════════════
COLUMN_NAMES = [
    "age","sex","cp","trestbps","chol","fbs","restecg",
    "thalach","exang","oldpeak","slope","ca","thal","target"
]
FEATURE_DESCRIPTIONS = {
    "age":      "Age (years)",
    "sex":      "Sex (1=M, 0=F)",
    "cp":       "Chest Pain Type (0-3)",
    "trestbps": "Resting Blood Pressure (mmHg)",
    "chol":     "Serum Cholesterol (mg/dl)",
    "fbs":      "Fasting Blood Sugar > 120 mg/dl",
    "restecg":  "Resting ECG Results",
    "thalach":  "Max Heart Rate Achieved",
    "exang":    "Exercise-Induced Angina",
    "oldpeak":  "ST Depression (Exercise vs Rest)",
    "slope":    "Slope of Peak Exercise ST",
    "ca":       "No. Major Vessels (Fluoroscopy)",
    "thal":     "Thalassemia Type",
}

UCI_DATA = """63,1,3,145,233,1,0,150,0,2.3,0,0,1,1
37,1,2,130,250,0,1,187,0,3.5,0,0,2,1
41,0,1,130,204,0,0,172,0,1.4,2,0,2,1
56,1,1,120,236,0,1,178,0,0.8,2,0,2,1
57,0,0,120,354,0,1,163,1,0.6,2,0,2,1
57,1,0,140,192,0,1,148,0,0.4,1,0,1,1
56,0,1,140,294,0,0,153,0,1.3,1,0,2,1
44,1,1,120,263,0,1,173,0,0,2,0,3,1
52,1,2,172,199,1,1,162,0,0.5,2,0,3,1
57,1,2,150,168,0,1,174,0,1.6,2,0,2,1
54,1,0,140,239,0,1,160,0,1.2,2,0,2,1
48,0,2,130,275,0,1,139,0,0.2,2,0,2,1
49,1,1,130,266,0,1,171,0,0.6,2,0,2,1
64,1,3,110,211,0,0,144,1,1.8,1,0,2,1
58,0,3,150,283,1,0,162,0,1,2,0,2,1
50,0,2,120,219,0,1,158,0,1.6,1,0,2,1
58,0,2,120,340,0,1,172,0,0,2,0,2,1
66,0,3,150,226,0,1,114,0,2.6,0,0,2,1
43,1,0,150,247,0,1,171,0,1.5,2,0,2,1
69,0,3,140,239,0,1,151,0,1.8,2,2,2,1
59,1,0,135,234,0,1,161,0,0.5,1,0,3,1
44,1,2,130,233,0,1,179,1,0.4,2,0,2,1
42,1,0,140,226,0,1,178,0,0,2,0,2,1
61,1,2,150,243,1,1,137,1,1,1,0,2,1
40,1,3,140,199,0,1,178,1,1.4,2,0,3,1
71,0,1,160,302,0,1,162,0,0.4,2,2,2,1
51,1,2,110,175,0,1,123,0,0.6,2,0,2,1
65,1,3,120,177,0,1,140,0,0.4,2,0,3,1
53,1,2,130,197,1,0,152,0,1.2,0,0,2,1
41,0,1,130,204,0,0,172,0,1.4,2,0,2,1
65,1,0,120,177,0,1,140,0,0.4,2,0,3,0
61,1,3,145,233,1,0,150,0,2.3,0,0,1,0
71,0,2,160,302,0,1,162,0,0.4,2,2,2,0
46,1,1,120,249,0,0,144,0,0.8,2,0,3,0
53,1,0,123,282,0,1,95,1,2,1,2,3,0
65,0,3,150,225,0,0,114,0,1,2,3,3,0
46,1,0,118,186,0,0,124,0,0,1,0,2,0
67,1,0,120,229,0,0,129,1,2.6,1,2,3,0
62,0,0,140,268,0,0,160,0,3.6,0,2,2,0
65,1,0,110,248,0,0,158,0,0.6,2,2,1,0
60,1,0,117,230,1,1,160,1,1.4,2,2,3,0
63,0,0,150,407,0,0,154,0,4,1,3,3,0
59,1,0,164,176,1,0,90,0,1,1,2,1,0
58,1,0,120,284,0,0,160,0,1.8,1,0,3,0
53,1,0,130,246,1,0,173,0,0,2,3,2,0
57,1,0,110,335,0,1,143,1,3,1,1,3,0
65,0,0,160,360,0,0,151,0,0.8,2,0,2,0
67,1,3,120,237,0,1,71,0,1,1,0,2,0
74,0,1,120,269,0,0,121,1,0.2,2,1,2,0
63,1,0,152,223,0,0,172,0,0,2,0,3,0
51,1,0,140,298,0,1,122,1,4.2,1,3,3,0
60,1,0,130,253,0,1,144,1,1.4,2,1,3,0
65,1,3,140,177,0,1,116,1,1.1,1,0,2,0
44,1,0,120,169,0,1,144,1,2.8,0,0,1,0
44,1,2,140,235,0,0,180,0,0,2,0,2,1
52,1,3,120,325,0,1,172,0,0.2,2,0,2,1
55,1,1,130,262,0,1,155,0,0,2,0,2,1
41,1,3,130,214,0,0,168,0,2,1,0,2,1
45,0,2,130,234,0,0,175,0,0.6,2,0,2,1
60,0,2,120,178,1,1,96,0,0,2,0,2,1
52,1,2,134,201,0,1,158,0,0.8,2,1,2,1
42,1,3,148,244,0,0,178,0,0.8,2,2,2,1
67,0,2,115,564,0,0,160,0,1.6,1,0,3,0
53,1,0,130,197,1,0,152,0,1.2,0,0,2,0
67,1,0,125,254,1,0,163,0,0.2,1,2,3,0
58,0,2,120,340,0,1,172,0,0,2,0,2,1
60,1,0,130,253,0,1,144,1,1.4,2,1,3,0
66,1,2,150,226,0,1,114,0,2.6,0,0,2,0
52,0,2,136,196,0,0,169,0,0.1,1,0,2,1
55,0,1,132,342,0,1,166,0,1.2,2,0,2,1
61,1,0,150,243,1,1,137,1,1,1,0,2,0
59,1,2,150,212,1,1,157,0,1.6,2,0,2,1
51,0,2,120,295,0,0,157,0,0.6,2,0,2,1
52,1,1,134,201,0,1,158,0,0.8,2,1,2,1
55,1,2,136,228,0,0,184,0,0.4,2,0,2,1
56,1,0,130,221,0,0,163,0,0,2,0,3,0
38,1,2,138,175,0,1,173,0,0,2,4,2,1
58,1,0,128,259,0,0,130,1,3,1,2,3,0
70,1,2,156,245,0,0,143,0,0,2,0,2,1
64,1,0,145,212,0,0,132,0,2,1,2,1,0
63,0,2,135,252,0,0,172,0,0,2,0,2,1
55,1,0,132,353,0,1,132,1,1.2,1,1,3,0
46,0,1,142,177,0,0,160,1,1.4,0,0,2,0
67,1,0,152,212,0,0,150,0,0.8,2,0,3,0
35,1,1,122,192,0,1,174,0,0,2,0,2,1
34,0,1,118,210,0,1,192,0,0.7,2,0,2,1
56,0,2,130,256,1,0,142,1,0.6,1,1,1,0
59,1,3,140,177,0,1,162,1,0,2,1,3,1
57,1,2,128,229,0,0,150,0,0.4,1,1,3,0
61,1,0,148,203,0,1,161,0,0,2,1,3,0
57,1,0,130,131,0,1,115,1,1.2,1,1,3,0
47,1,3,130,253,0,1,179,0,0,2,0,2,1
55,0,1,128,205,0,1,130,1,2,1,1,3,0
64,0,0,180,325,0,1,154,1,0,2,0,2,0
45,0,2,132,297,0,0,144,0,0,2,0,2,1
56,1,1,120,193,0,0,162,0,1.9,1,0,3,0
48,1,2,124,274,0,0,166,0,0.5,1,0,3,1
58,1,0,146,218,0,0,105,0,2,1,1,3,0
49,0,2,134,271,0,1,162,0,0,1,0,2,1
"""

@st.cache_data
def load_data(uploaded=None):
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            if "target" not in df.columns and len(df.columns) == 14:
                df.columns = COLUMN_NAMES
            if "target" not in df.columns:
                st.error("Could not find 'target' column. Make sure it's the UCI Heart Disease dataset.")
                return None
            return df
        except Exception as e:
            st.error(f"Upload error: {e}")
            return None
    # built-in sample
    from io import StringIO
    df = pd.read_csv(StringIO(UCI_DATA), header=None, names=COLUMN_NAMES)
    return df

@st.cache_data
def preprocess(df):
    data = df.copy()
    # Binarise target (UCI uses 0=no disease, 1-4=disease)
    data["target"] = (data["target"] > 0).astype(int)
    # Replace '?' with NaN and impute
    data.replace("?", np.nan, inplace=True)
    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in data.columns:
        if data[col].isnull().any():
            data[col] = data[col].fillna(data[col].median())
    return data

def train(data, model_choice, test_size, max_depth):
    X = data.drop("target", axis=1)
    y = data["target"]
    feature_names = X.columns.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=42, stratify=y
    )

    if model_choice == "Logistic Regression":
        model = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
    else:
        model = DecisionTreeClassifier(max_depth=max_depth, random_state=42,
                                       min_samples_split=5, min_samples_leaf=2)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Metrics
    acc   = accuracy_score(y_test, y_pred)
    prec  = precision_score(y_test, y_pred)
    rec   = recall_score(y_test, y_pred)
    f1    = f1_score(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    cm    = confusion_matrix(y_test, y_pred)
    cv    = cross_val_score(model, X_scaled, y, cv=StratifiedKFold(5), scoring="roc_auc")

    # Feature importance
    if model_choice == "Logistic Regression":
        imp = np.abs(model.coef_[0])
    else:
        imp = model.feature_importances_
    fi_df = pd.DataFrame({"Feature": feature_names, "Importance": imp})
    fi_df["Label"] = fi_df["Feature"].map(FEATURE_DESCRIPTIONS).fillna(fi_df["Feature"])
    fi_df = fi_df.sort_values("Importance", ascending=False)

    return {
        "model": model, "scaler": scaler,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "y_pred": y_pred, "y_prob": y_prob,
        "acc": acc, "prec": prec, "rec": rec, "f1": f1,
        "fpr": fpr, "tpr": tpr, "roc_auc": roc_auc,
        "cm": cm, "cv": cv, "fi_df": fi_df,
        "feature_names": feature_names,
    }


# ══════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<p class="section-label">// CardioSense AI</p>', unsafe_allow_html=True)
    st.markdown("## ❤️ Heart Disease\nPrediction Engine")
    st.markdown("---")

    st.markdown('<p class="section-label">Dataset</p>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Upload UCI Heart Disease CSV",
        type=["csv"],
        help="Leave blank to use the built-in demo dataset (100 samples)."
    )

    st.markdown('<p class="section-label">Model</p>', unsafe_allow_html=True)
    model_choice = st.radio(
        "Choose classifier",
        ["Logistic Regression", "Decision Tree"],
        label_visibility="collapsed"
    )

    st.markdown('<p class="section-label">Hyperparameters</p>', unsafe_allow_html=True)
    test_size = st.slider("Test split %", 10, 40, 20, 5,
                          format="%d%%") / 100
    if model_choice == "Decision Tree":
        max_depth = st.slider("Max tree depth", 2, 15, 5)
    else:
        max_depth = 5

    st.markdown("---")
    run_btn = st.button("⚡  Run Analysis", use_container_width=True)

    st.markdown(
        "<p style='color:#4A6A88; font-size:0.7rem; text-align:center; margin-top:1rem;'>"
        "UCI Heart Disease Dataset<br>Cleveland Clinic Foundation<br>"
        "scikit-learn · pandas · matplotlib</p>",
        unsafe_allow_html=True
    )


# ══════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════
st.markdown('<p class="section-label">// Medical AI · Binary Classification</p>', unsafe_allow_html=True)
st.markdown("# CardioSense AI")
st.markdown(
    f"<p style='color:#8BA8C4; font-size:1.05rem; margin-top:-0.5rem; margin-bottom:1.5rem;'>"
    f"Heart Disease Risk Prediction — UCI Dataset · <span style='color:#00E5FF; font-weight:600;'>{model_choice}</span></p>",
    unsafe_allow_html=True
)
st.markdown("---")


# ══════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════
raw_df = load_data(uploaded)
if raw_df is None:
    st.stop()

df_clean = preprocess(raw_df)


# ══════════════════════════════════════════════════════════════════
# LANDING STATE
# ══════════════════════════════════════════════════════════════════
if not run_btn and "results" not in st.session_state:
    total    = len(df_clean)
    positive = df_clean["target"].sum()
    negative = total - positive

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records",    f"{total}")
    c2.metric("At Risk",          f"{positive}", f"{positive/total*100:.1f}%")
    c3.metric("Not At Risk",      f"{negative}", f"{negative/total*100:.1f}%")
    c4.metric("Features",         "13")

    st.markdown("")
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, rgba(0,229,255,0.04), rgba(124,58,237,0.04));
            border: 1px solid rgba(0,229,255,0.12);
            border-radius: 24px;
            padding: 3rem 2.5rem;
            text-align: center;
        ">
            <div style="font-size:3.5rem; margin-bottom:1rem;">🫀</div>
            <h2 style="color:#E8F4FD; font-family:'Syne',sans-serif; margin-bottom:0.75rem;">Ready to Analyse</h2>
            <p style="color:#8BA8C4; font-size:1rem; line-height:1.8; margin-bottom:1.5rem;">
                Configure your model in the sidebar and click<br>
                <span style="color:#00E5FF; font-weight:600;">⚡ Run Analysis</span> to begin.
            </p>
            <hr style="border-color:rgba(0,229,255,0.1); margin:1.5rem 0;">
            <p style="color:#4A6A88; font-size:0.82rem; line-height:1.7;">
                🔬 <b>EDA</b> · Correlation · Distribution Analysis<br>
                🤖 <b>Models:</b> Logistic Regression · Decision Tree<br>
                📊 <b>Evaluation:</b> ROC-AUC · Confusion Matrix · F1<br>
                🔍 <b>Insights:</b> Feature Importance · Clinical Flags
            </p>
        </div>
        """, unsafe_allow_html=True)
    st.stop()


# ══════════════════════════════════════════════════════════════════
# RUN MODEL
# ══════════════════════════════════════════════════════════════════
if run_btn:
    with st.spinner("🔬 Training model and computing metrics…"):
        results = train(df_clean, model_choice, test_size, max_depth)
    st.session_state["results"]      = results
    st.session_state["df_clean"]     = df_clean
    st.session_state["model_choice"] = model_choice

res   = st.session_state.get("results")
df_c  = st.session_state.get("df_clean", df_clean)
mc    = st.session_state.get("model_choice", model_choice)

if res is None:
    st.stop()

# ── Top KPI Row ──────────────────────────────────
st.markdown("### 🎯 Model Performance")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Accuracy",  f"{res['acc']*100:.1f}%")
k2.metric("Precision", f"{res['prec']*100:.1f}%")
k3.metric("Recall",    f"{res['rec']*100:.1f}%")
k4.metric("F1 Score",  f"{res['f1']*100:.1f}%")
k5.metric("ROC-AUC",   f"{res['roc_auc']:.4f}")

cv_mean = res["cv"].mean()
cv_std  = res["cv"].std()
if res["roc_auc"] >= 0.85:
    st.success(f"✅ **Excellent model!** ROC-AUC = {res['roc_auc']:.4f} · CV AUC = {cv_mean:.4f} ± {cv_std:.4f}")
elif res["roc_auc"] >= 0.75:
    st.info(f"ℹ️ **Good model.** ROC-AUC = {res['roc_auc']:.4f} · CV AUC = {cv_mean:.4f} ± {cv_std:.4f}")
else:
    st.warning(f"⚠️ **Moderate model.** ROC-AUC = {res['roc_auc']:.4f} · CV AUC = {cv_mean:.4f} ± {cv_std:.4f}")

st.markdown("---")


# ══════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🔬 EDA & Distribution",
    "📡 ROC Curve",
    "🗂 Confusion Matrix",
    "🧬 Feature Importance",
    "📋 Data Quality",
    "🔮 Live Predictor",
])


# ── TAB 1 — EDA ──────────────────────────────────
with tab1:
    st.markdown("### Target Distribution")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        counts = df_c["target"].value_counts()
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        style_fig(fig)
        ax.set_facecolor(CARD_BG)
        wedges, texts, autotexts = ax.pie(
            counts, labels=["No Disease", "Disease"],
            autopct="%1.1f%%",
            colors=[CYAN, CRIMSON],
            startangle=90,
            wedgeprops=dict(width=0.6, edgecolor=BG, linewidth=3),
            textprops=dict(color=TEXT, fontsize=10),
        )
        for at in autotexts:
            at.set_color(BG); at.set_fontweight("bold"); at.set_fontsize(11)
        ax.set_title("Class Balance", color=TEXT, fontsize=12, fontweight="bold", pad=12)
        st.pyplot(fig, use_container_width=True); plt.close(fig)

    with col_b:
        st.markdown("#### Age Distribution by Outcome")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        style_fig(fig, ax)
        for val, col, lbl in [(0, CYAN, "No Disease"), (1, CRIMSON, "Disease")]:
            subset = df_c[df_c["target"] == val]["age"]
            ax.hist(subset, bins=18, color=col, alpha=0.7, label=lbl, edgecolor="none")
        ax.set_xlabel("Age (years)", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_title("Age Distribution — Disease vs No Disease", color=TEXT, fontsize=11)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9)
        st.pyplot(fig, use_container_width=True); plt.close(fig)

    st.markdown("#### Feature Distributions (Numeric)")
    num_features = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    fig, axes = plt.subplots(1, 5, figsize=(16, 4.2))
    style_fig(fig, list(axes))
    fig.patch.set_facecolor(BG)
    for i, feat in enumerate(num_features):
        ax = axes[i]
        for val, col in [(0, CYAN), (1, CRIMSON)]:
            sub = df_c[df_c["target"] == val][feat]
            ax.hist(sub, bins=16, color=col, alpha=0.65, edgecolor="none")
        ax.set_title(FEATURE_DESCRIPTIONS.get(feat, feat).replace(" (", "\n("), fontsize=8.5, color=TEXT)
        ax.set_xlabel("", fontsize=8)
        ax.tick_params(labelsize=8)
    patches = [mpatches.Patch(color=CYAN, label="No Disease", alpha=0.7),
               mpatches.Patch(color=CRIMSON, label="Disease", alpha=0.7)]
    fig.legend(handles=patches, loc="lower center", ncol=2,
               facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT,
               fontsize=9, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True); plt.close(fig)

    st.markdown("#### Correlation Heatmap")
    corr = df_c.corr(numeric_only=True)
    corr.index   = [FEATURE_DESCRIPTIONS.get(c, c) for c in corr.index]
    corr.columns = [FEATURE_DESCRIPTIONS.get(c, c) for c in corr.columns]
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        linewidths=0.4, linecolor=BG,
        annot_kws={"size": 7, "color": TEXT},
        cbar_kws={"shrink": 0.7},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (with Target)", color=TEXT, fontsize=12, pad=12)
    ax.tick_params(colors=TEXT, labelsize=7.5, rotation=30)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD_BG)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True); plt.close(fig)


# ── TAB 2 — ROC ──────────────────────────────────
with tab2:
    st.markdown("### ROC Curve — Receiver Operating Characteristic")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    style_fig(fig, ax)

    # Fill under curve
    ax.fill_between(res["fpr"], res["tpr"], alpha=0.12, color=CYAN)
    ax.plot(res["fpr"], res["tpr"], color=CYAN, lw=2.5,
            label=f"{mc}  (AUC = {res['roc_auc']:.4f})")
    ax.plot([0,1], [0,1], color=MUTED, lw=1.5, linestyle="--", label="Random Classifier")

    # Annotate best threshold point
    best_idx = np.argmax(res["tpr"] - res["fpr"])
    ax.scatter(res["fpr"][best_idx], res["tpr"][best_idx],
               color=AMBER, s=100, zorder=5, label=f"Best Threshold Point")
    ax.annotate(
        f"  ({res['fpr'][best_idx]:.2f}, {res['tpr'][best_idx]:.2f})",
        (res["fpr"][best_idx], res["tpr"][best_idx]),
        color=AMBER, fontsize=9
    )

    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curve", fontsize=14, color=TEXT)
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=10)
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.05)

    # AUC annotation box
    ax.text(0.62, 0.18,
            f"AUC = {res['roc_auc']:.4f}\nCV AUC = {res['cv'].mean():.4f} ± {res['cv'].std():.4f}",
            transform=ax.transAxes, fontsize=10, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.6", facecolor=PANEL,
                      edgecolor="#00E5FF", alpha=0.9,
                      linewidth=1.2),
            verticalalignment="top"
    )
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True); plt.close(fig)

    st.info(
        f"**ROC-AUC = {res['roc_auc']:.4f}** — "
        f"{'Excellent discrimination (AUC ≥ 0.85)' if res['roc_auc'] >= 0.85 else 'Good discrimination (AUC ≥ 0.75)' if res['roc_auc'] >= 0.75 else 'Moderate discrimination'}. "
        f"Cross-validated AUC across 5 folds: **{res['cv'].mean():.4f} ± {res['cv'].std():.4f}**"
    )


# ── TAB 3 — CONFUSION MATRIX ─────────────────────
with tab3:
    st.markdown("### Confusion Matrix")
    col_cm, col_rep = st.columns([1, 1])
    with col_cm:
        cm = res["cm"]
        fig, ax = plt.subplots(figsize=(6, 5))
        style_fig(fig, ax)

        im = ax.imshow(cm, cmap="Blues", alpha=0.85)
        colors_cm = [[CYAN, CRIMSON], [AMBER, GREEN]]
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                total = cm.sum()
                pct = val / total * 100
                ax.text(j, i, f"{val}\n{pct:.1f}%",
                        ha="center", va="center",
                        color=BG if cm[i, j] > cm.max()/2 else TEXT,
                        fontsize=14, fontweight="bold")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Predicted:\nNo Disease", "Predicted:\nDisease"], color=TEXT, fontsize=9.5)
        ax.set_yticklabels(["Actual:\nNo Disease", "Actual:\nDisease"], color=TEXT, fontsize=9.5, rotation=90, va="center")
        ax.set_title("Confusion Matrix", color=TEXT, fontsize=13)
        fig.patch.set_facecolor(BG)
        ax.set_facecolor(CARD_BG)
        for sp in ax.spines.values():
            sp.set_edgecolor(GRID)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close(fig)

    with col_rep:
        st.markdown("#### Classification Report")
        tn, fp, fn, tp = cm.ravel()
        report_data = {
            "Metric": ["True Positives", "True Negatives", "False Positives", "False Negatives",
                       "Sensitivity (Recall)", "Specificity", "Precision", "F1 Score", "Accuracy"],
            "Value":  [f"{tp}", f"{tn}", f"{fp}", f"{fn}",
                       f"{tp/(tp+fn)*100:.1f}%",
                       f"{tn/(tn+fp)*100:.1f}%",
                       f"{res['prec']*100:.1f}%",
                       f"{res['f1']*100:.1f}%",
                       f"{res['acc']*100:.1f}%"],
        }
        st.dataframe(pd.DataFrame(report_data), use_container_width=True, hide_index=True)

        st.markdown("")
        st.markdown(
            f"**Sensitivity (Recall)** = {tp/(tp+fn)*100:.1f}% — "
            f"proportion of actual disease cases correctly identified."
        )
        st.markdown(
            f"**Specificity** = {tn/(tn+fp)*100:.1f}% — "
            f"proportion of healthy patients correctly identified."
        )


# ── TAB 4 — FEATURE IMPORTANCE ───────────────────
with tab4:
    st.markdown("### Feature Importance Analysis")
    fi = res["fi_df"]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    style_fig(fig, ax)
    colors_bar = [CYAN if i < 3 else CYAN + "88" if i < 6 else MUTED
                  for i in range(len(fi))]
    bars = ax.barh(fi["Label"], fi["Importance"], color=colors_bar,
                   edgecolor="none", height=0.7)
    # Value labels
    for bar, val in zip(bars, fi["Importance"]):
        ax.text(val + fi["Importance"].max() * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", color=TEXT, fontsize=8.5)
    ax.set_xlabel("Importance Score", fontsize=10)
    ax.set_title(f"Feature Importance — {mc}", fontsize=12, color=TEXT, pad=10)
    ax.invert_yaxis()
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True); plt.close(fig)

    top3 = fi.head(3)["Label"].tolist()
    st.success(f"🔍 **Top 3 predictors:** {' · '.join(top3)}")
    st.info(
        "In clinical literature, **thalach** (max heart rate), **oldpeak** (ST depression), "
        "**ca** (vessel count) and **cp** (chest pain type) are well-established cardiac risk markers."
    )

    with st.expander("📊 Full Feature Importance Table"):
        fi_display = fi[["Label", "Feature", "Importance"]].copy()
        fi_display["Importance"] = fi_display["Importance"].round(6)
        fi_display.columns = ["Description", "Column", "Importance Score"]
        st.dataframe(fi_display.reset_index(drop=True), use_container_width=True)


# ── TAB 5 — DATA QUALITY ─────────────────────────
with tab5:
    st.markdown("### Dataset Overview")
    sc1, sc2 = st.columns(2)
    sc1.metric("Rows",    f"{len(df_c)}")
    sc2.metric("Columns", f"{df_c.shape[1]}")

    st.markdown("#### First 10 Rows")
    st.dataframe(df_c.head(10), use_container_width=True)

    st.markdown("#### Descriptive Statistics — `.describe()`")
    desc = df_c.describe().T
    desc.columns = [c.title() for c in desc.columns]
    st.dataframe(desc.style.format("{:.3f}"), use_container_width=True)

    st.markdown("#### Missing Values & Data Types")
    info_df = pd.DataFrame({
        "Column":      df_c.columns,
        "Description": [FEATURE_DESCRIPTIONS.get(c, "Target Variable") for c in df_c.columns],
        "Dtype":       [str(df_c[c].dtype) for c in df_c.columns],
        "Non-Null":    [df_c[c].notna().sum() for c in df_c.columns],
        "Null Count":  [df_c[c].isna().sum() for c in df_c.columns],
    })
    st.dataframe(info_df, use_container_width=True, hide_index=True)
    st.success("✅ No missing values remain after preprocessing (median imputation applied where needed).")


# ── TAB 6 — LIVE PREDICTOR ───────────────────────
with tab6:
    st.markdown("### 🔮 Live Patient Risk Predictor")
    st.markdown(
        "<p style='color:#8BA8C4; font-size:0.9rem; margin-bottom:1.5rem;'>"
        "Enter patient values below to get an instant prediction from the trained model.</p>",
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        age      = st.number_input("Age (years)", 20, 100, 55)
        sex      = st.selectbox("Sex", ["Male (1)", "Female (0)"])
        cp       = st.selectbox("Chest Pain Type", ["Typical Angina (0)", "Atypical Angina (1)", "Non-anginal (2)", "Asymptomatic (3)"])
        trestbps = st.number_input("Resting BP (mmHg)", 80, 220, 130)
        chol     = st.number_input("Cholesterol (mg/dl)", 100, 600, 240)
    with c2:
        fbs      = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No (0)", "Yes (1)"])
        restecg  = st.selectbox("Resting ECG", ["Normal (0)", "ST-T Abnormality (1)", "LV Hypertrophy (2)"])
        thalach  = st.number_input("Max Heart Rate", 60, 220, 150)
        exang    = st.selectbox("Exercise Angina", ["No (0)", "Yes (1)"])
    with c3:
        oldpeak  = st.number_input("ST Depression (oldpeak)", 0.0, 7.0, 1.0, 0.1)
        slope    = st.selectbox("ST Slope", ["Upsloping (0)", "Flat (1)", "Downsloping (2)"])
        ca       = st.selectbox("Major Vessels (Fluoroscopy)", [0, 1, 2, 3])
        thal     = st.selectbox("Thalassemia", ["Normal (1)", "Fixed Defect (2)", "Reversable Defect (3)"])

    def parse(s): return int(s.split("(")[1].replace(")", ""))

    patient = np.array([[
        age, parse(sex), parse(cp), trestbps, chol, parse(fbs),
        parse(restecg), thalach, parse(exang), oldpeak,
        parse(slope), ca, parse(thal)
    ]])

    patient_scaled = res["scaler"].transform(patient)
    pred_class     = res["model"].predict(patient_scaled)[0]
    pred_prob      = res["model"].predict_proba(patient_scaled)[0][1]

    st.markdown("---")
    r1, r2 = st.columns(2)
    with r1:
        if pred_class == 1:
            st.markdown(f"""
            <div style="background:rgba(255,45,85,0.1);border:1px solid rgba(255,45,85,0.3);
                border-radius:20px;padding:2rem;text-align:center;">
                <div style="font-size:3rem;">🫀</div>
                <div style="font-family:'Syne',sans-serif;font-size:1.6rem;font-weight:800;color:#FF2D55;margin:0.5rem 0;">
                    HIGH RISK
                </div>
                <div style="color:#8BA8C4;font-size:0.9rem;">Model predicts heart disease presence</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background:rgba(0,245,160,0.08);border:1px solid rgba(0,245,160,0.2);
                border-radius:20px;padding:2rem;text-align:center;">
                <div style="font-size:3rem;">💚</div>
                <div style="font-family:'Syne',sans-serif;font-size:1.6rem;font-weight:800;color:#00F5A0;margin:0.5rem 0;">
                    LOW RISK
                </div>
                <div style="color:#8BA8C4;font-size:0.9rem;">Model predicts no heart disease</div>
            </div>
            """, unsafe_allow_html=True)
    with r2:
        st.metric("Disease Probability", f"{pred_prob*100:.1f}%")
        st.metric("No Disease Probability", f"{(1-pred_prob)*100:.1f}%")
        fig_g, ax_g = plt.subplots(figsize=(5, 1.6))
        style_fig(fig_g, ax_g)
        ax_g.barh([0], [pred_prob], color=CRIMSON, height=0.5, label="Disease", edgecolor="none")
        ax_g.barh([0], [1 - pred_prob], left=[pred_prob], color=CYAN, height=0.5, label="No Disease", edgecolor="none")
        ax_g.set_xlim(0, 1); ax_g.set_yticks([]); ax_g.set_xlabel("Probability", color=TEXT, fontsize=9)
        ax_g.set_title("Risk Gauge", color=TEXT, fontsize=9)
        ax_g.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8, loc="lower right")
        st.pyplot(fig_g, use_container_width=True); plt.close(fig_g)

    st.warning(
        "⚠️ **Disclaimer:** This tool is for **educational purposes only**. "
        "Do not use for real clinical decisions. Always consult a qualified physician."
    )


# ══════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown(
    "<p style='color:#4A6A88; font-size:0.72rem; text-align:center; font-family:JetBrains Mono,monospace;'>"
    "CardioSense AI · UCI Heart Disease Dataset · Cleveland Clinic Foundation · 1988<br>"
    "scikit-learn · pandas · seaborn · matplotlib · Streamlit</p>",
    unsafe_allow_html=True
)