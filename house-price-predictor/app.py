"""
🏠 House Price Predictor — Predict Property Prices Using ML
Uses synthetic real-estate data with Linear Regression & Gradient Boosting models.
Built with Streamlit for an interactive, beautiful UI experience.
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────────
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────
# Custom CSS for Premium Look
# ──────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    :root {
        --accent: #10B981;
        --accent-light: #34D399;
        --gold: #F59E0B;
        --red: #EF4444;
        --bg-card: rgba(15, 23, 18, 0.80);
        --border: rgba(255, 255, 255, 0.08);
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }

    .stApp {
        background: linear-gradient(135deg, #0A1628 0%, #0F2027 50%, #0A1628 100%);
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #061018 0%, #0D1F2D 100%);
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #E6EDF3 !important;
    }

    [data-testid="stMetric"] {
        background: var(--bg-card);
        backdrop-filter: blur(16px);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 20px 24px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(16, 185, 129, 0.15);
    }
    [data-testid="stMetric"] label {
        color: #8B949E !important;
        font-weight: 500 !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #E6EDF3 !important;
        font-weight: 700 !important;
        font-size: 1.6rem !important;
    }

    h1 { color: #E6EDF3 !important; font-weight: 800 !important; }
    h2 { color: #C9D1D9 !important; font-weight: 700 !important; }
    h3 { color: #C9D1D9 !important; font-weight: 600 !important; }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(15, 23, 18, 0.5);
        border-radius: 12px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px;
        color: #8B949E;
        font-weight: 500;
        padding: 8px 20px;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #10B981, #34D399) !important;
        color: white !important;
    }

    hr { border-color: var(--border) !important; }

    .streamlit-expanderHeader {
        background: var(--bg-card) !important;
        border-radius: 12px !important;
        color: #E6EDF3 !important;
        font-weight: 600 !important;
    }

    .stAlert { border-radius: 12px !important; border: none !important; }

    .stButton > button {
        background: linear-gradient(135deg, #10B981, #34D399) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 32px !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 16px rgba(16, 185, 129, 0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 24px rgba(16, 185, 129, 0.5) !important;
    }

    .stDataFrame { border-radius: 12px !important; overflow: hidden; }

    .stSlider > div > div > div > div {
        background: linear-gradient(135deg, #10B981, #34D399) !important;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────
# Data Generation
# ──────────────────────────────────────────────────
LOCATIONS = [
    "Downtown", "Suburbia North", "Suburbia South",
    "Waterfront", "Midtown", "East Side",
    "West Hills", "Old Town", "Tech District", "University Area"
]

LOCATION_MULTIPLIER = {
    "Downtown": 1.45,
    "Suburbia North": 1.10,
    "Suburbia South": 1.00,
    "Waterfront": 1.60,
    "Midtown": 1.30,
    "East Side": 0.95,
    "West Hills": 1.20,
    "Old Town": 1.05,
    "Tech District": 1.50,
    "University Area": 1.15,
}


@st.cache_data(show_spinner=False)
def generate_dataset(n_samples: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic house-price dataset."""
    rng = np.random.default_rng(seed)

    locations = rng.choice(LOCATIONS, size=n_samples)
    sqft = rng.integers(600, 5500, size=n_samples).astype(float)
    bedrooms = rng.integers(1, 7, size=n_samples)
    bathrooms = np.clip(rng.integers(1, 5, size=n_samples), 1, bedrooms + 1)
    floors = rng.choice([1, 2, 3], size=n_samples, p=[0.45, 0.45, 0.10])
    garage = rng.choice([0, 1, 2], size=n_samples, p=[0.20, 0.50, 0.30])
    pool = rng.choice([0, 1], size=n_samples, p=[0.75, 0.25])
    age = rng.integers(0, 80, size=n_samples)
    lot_size = sqft * rng.uniform(1.5, 4.0, size=n_samples)
    condition = rng.choice(["Poor", "Fair", "Good", "Excellent"],
                           size=n_samples, p=[0.05, 0.20, 0.50, 0.25])

    condition_map = {"Poor": 0.80, "Fair": 0.95, "Good": 1.05, "Excellent": 1.20}
    condition_mult = np.array([condition_map[c] for c in condition])
    loc_mult = np.array([LOCATION_MULTIPLIER[l] for l in locations])

    base_price = (
        sqft * 120
        + bedrooms * 8_000
        + bathrooms * 6_000
        + floors * 5_000
        + garage * 9_000
        + pool * 18_000
        - age * 500
        + lot_size * 2
    )
    noise = rng.normal(0, 15_000, size=n_samples)
    price = np.clip(base_price * loc_mult * condition_mult + noise, 50_000, None)

    return pd.DataFrame({
        "sqft": sqft.astype(int),
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "floors": floors,
        "garage_spaces": garage,
        "has_pool": pool,
        "age_years": age,
        "lot_size_sqft": lot_size.astype(int),
        "condition": condition,
        "location": locations,
        "price": price.astype(int),
    })


# ──────────────────────────────────────────────────
# Preprocessing & Training
# ──────────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    """Encode categoricals, scale features, split data."""
    data = df.copy()

    # Label-encode ordinal
    cond_order = {"Poor": 0, "Fair": 1, "Good": 2, "Excellent": 3}
    data["condition_enc"] = data["condition"].map(cond_order)

    # One-hot encode location
    data = pd.get_dummies(data, columns=["location"], drop_first=False)

    # Drop original strings
    data.drop(columns=["condition"], inplace=True)

    feature_cols = [c for c in data.columns if c != "price"]
    X = data[feature_cols]
    y = data["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    return X_train_sc, X_test_sc, X_train, X_test, y_train, y_test, scaler, feature_cols


def train_models(df: pd.DataFrame):
    """Train Linear Regression + Gradient Boosting and return results."""
    X_train_sc, X_test_sc, X_train, X_test, y_train, y_test, scaler, feature_cols = preprocess(df)

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_sc, y_train)
    lr_preds = lr.predict(X_test_sc)

    # Gradient Boosting
    gb = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.08, max_depth=4,
        subsample=0.85, random_state=42
    )
    gb.fit(X_train_sc, y_train)
    gb_preds = gb.predict(X_test_sc)

    def metrics(y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        return mae, rmse, r2

    lr_mae, lr_rmse, lr_r2 = metrics(y_test, lr_preds)
    gb_mae, gb_rmse, gb_r2 = metrics(y_test, gb_preds)

    # Feature importance from GB
    importance_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": gb.feature_importances_,
    }).sort_values("Importance", ascending=False).head(15)

    return {
        "lr": {"model": lr, "preds": lr_preds, "mae": lr_mae, "rmse": lr_rmse, "r2": lr_r2},
        "gb": {"model": gb, "preds": gb_preds, "mae": gb_mae, "rmse": gb_rmse, "r2": gb_r2},
        "y_test": y_test,
        "X_train": X_train,
        "X_test": X_test,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "importance": importance_df,
    }


def predict_single(model, scaler, feature_cols, user_input: dict, location: str):
    """Predict price for a single property."""
    row = {col: 0 for col in feature_cols}
    for k, v in user_input.items():
        if k in row:
            row[k] = v
    loc_col = f"location_{location}"
    if loc_col in row:
        row[loc_col] = 1
    X = pd.DataFrame([row])
    X_sc = scaler.transform(X)
    return model.predict(X_sc)[0]


# ──────────────────────────────────────────────────
# Plotly Charts
# ──────────────────────────────────────────────────
LAYOUT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#C9D1D9"),
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", zeroline=False),
    yaxis=dict(gridcolor="rgba(255,255,255,0.05)", zeroline=False),
    margin=dict(l=20, r=20, t=60, b=20),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.1)", borderwidth=1),
)


def plot_pred_vs_actual(y_test, lr_preds, gb_preds):
    fig = go.Figure()

    max_val = max(y_test.max(), lr_preds.max(), gb_preds.max())
    min_val = min(y_test.min(), lr_preds.min(), gb_preds.min())

    fig.add_trace(go.Scatter(
        x=[min_val, max_val], y=[min_val, max_val],
        mode="lines", name="Perfect Fit",
        line=dict(color="#F59E0B", dash="dash", width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=y_test, y=lr_preds,
        mode="markers", name="Linear Regression",
        marker=dict(color="#60A5FA", size=5, opacity=0.6),
    ))
    fig.add_trace(go.Scatter(
        x=y_test, y=gb_preds,
        mode="markers", name="Gradient Boosting",
        marker=dict(color="#10B981", size=5, opacity=0.6),
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Predicted vs Actual Prices", font=dict(size=18, color="#E6EDF3")),
        xaxis_title="Actual Price ($)",
        yaxis_title="Predicted Price ($)",
        height=480,
    )
    return fig


def plot_residuals(y_test, lr_preds, gb_preds):
    lr_res = lr_preds - np.array(y_test)
    gb_res = gb_preds - np.array(y_test)

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Linear Regression Residuals", "Gradient Boosting Residuals"])

    fig.add_trace(go.Histogram(
        x=lr_res, name="LR Residuals",
        marker_color="#60A5FA", opacity=0.75, nbinsx=40,
    ), row=1, col=1)
    fig.add_trace(go.Histogram(
        x=gb_res, name="GB Residuals",
        marker_color="#10B981", opacity=0.75, nbinsx=40,
    ), row=1, col=2)

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Residual Distribution", font=dict(size=18, color="#E6EDF3")),
        height=420, showlegend=False,
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)")
    return fig


def plot_feature_importance(importance_df):
    fig = go.Figure(go.Bar(
        x=importance_df["Importance"],
        y=importance_df["Feature"],
        orientation="h",
        marker=dict(
            color=importance_df["Importance"],
            colorscale=[[0, "#0D9488"], [1, "#10B981"]],
            showscale=False,
        ),
    ))
    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Top Feature Importances — Gradient Boosting", font=dict(size=18, color="#E6EDF3")),
        yaxis=dict(autorange="reversed", gridcolor="rgba(255,255,255,0.05)", zeroline=False),
        height=480,
    )
    return fig


def plot_price_distribution(df):
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=df["price"], nbinsx=60,
        marker_color="#10B981", opacity=0.8, name="Price",
    ))
    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="House Price Distribution", font=dict(size=18, color="#E6EDF3")),
        xaxis_title="Price ($)",
        yaxis_title="Count",
        height=420,
    )
    return fig


def plot_price_by_location(df):
    med = df.groupby("location")["price"].median().sort_values(ascending=False).reset_index()
    fig = go.Figure(go.Bar(
        x=med["location"],
        y=med["price"],
        marker=dict(
            color=med["price"],
            colorscale=[[0, "#0D9488"], [1, "#F59E0B"]],
            showscale=False,
        ),
    ))
    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Median Price by Location", font=dict(size=18, color="#E6EDF3")),
        yaxis_title="Median Price ($)",
        height=420,
    )
    return fig


def plot_sqft_vs_price(df):
    fig = px.scatter(
        df.sample(500, random_state=42), x="sqft", y="price",
        color="location", opacity=0.7,
        color_discrete_sequence=px.colors.qualitative.Vivid,
    )
    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Square Footage vs Price", font=dict(size=18, color="#E6EDF3")),
        xaxis_title="Square Footage (sqft)",
        yaxis_title="Price ($)",
        height=440,
    )
    return fig


# ──────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("# 🏠 House Predictor")
    st.markdown("---")

    st.markdown("### Dataset Size")
    n_samples = st.slider("Number of samples", 500, 3000, 1500, step=100)

    st.markdown("### 🔮 Predict a Property")
    st.markdown("*Fill in details and click Run*")

    sqft_input = st.number_input("Square Footage", 600, 5500, 1800, step=50)
    bed_input = st.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
    bath_input = st.selectbox("Bathrooms", [1, 2, 3, 4], index=1)
    floor_input = st.selectbox("Floors", [1, 2, 3], index=0)
    garage_input = st.selectbox("Garage Spaces", [0, 1, 2], index=1)
    pool_input = st.selectbox("Swimming Pool", ["No", "Yes"], index=0)
    age_input = st.slider("Property Age (years)", 0, 80, 10)
    lot_input = st.number_input("Lot Size (sqft)", 1000, 25000, 5000, step=500)
    cond_input = st.selectbox("Condition", ["Poor", "Fair", "Good", "Excellent"], index=2)
    loc_input = st.selectbox("Location", LOCATIONS, index=0)

    st.markdown("---")
    run_button = st.button("🚀  Run Prediction", use_container_width=True)
    st.markdown(
        "<p style='color:#8B949E; font-size:0.75rem; text-align:center;'>"
        "Powered by scikit-learn<br>Built with Streamlit</p>",
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────
# Main Content
# ──────────────────────────────────────────────────
st.markdown("# 🏠 House Price Predictor")
st.markdown("*Predict property prices using **Linear Regression** & **Gradient Boosting***")
st.markdown("---")

if run_button or "results" in st.session_state:
    if run_button:
        with st.spinner("🏗️ Generating dataset & training models..."):
            df = generate_dataset(n_samples)
            results = train_models(df)

        user_input = {
            "sqft": sqft_input,
            "bedrooms": bed_input,
            "bathrooms": bath_input,
            "floors": floor_input,
            "garage_spaces": garage_input,
            "has_pool": 1 if pool_input == "Yes" else 0,
            "age_years": age_input,
            "lot_size_sqft": lot_input,
            "condition_enc": {"Poor": 0, "Fair": 1, "Good": 2, "Excellent": 3}[cond_input],
        }

        lr_single = predict_single(
            results["lr"]["model"], results["scaler"], results["feature_cols"],
            user_input, loc_input
        )
        gb_single = predict_single(
            results["gb"]["model"], results["scaler"], results["feature_cols"],
            user_input, loc_input
        )

        st.session_state.update({
            "results": results, "df": df,
            "lr_single": lr_single, "gb_single": gb_single,
            "loc_input": loc_input,
        })

    results  = st.session_state["results"]
    df       = st.session_state["df"]
    lr_single = st.session_state["lr_single"]
    gb_single = st.session_state["gb_single"]
    loc_input = st.session_state["loc_input"]

    avg_single = (lr_single + gb_single) / 2

    # ── Single Property Prediction Banner ──
    st.markdown("### 🔮 Your Property Estimate")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Avg Dataset Price", f"${df['price'].mean():,.0f}")
    with c2:
        st.metric("Linear Regression", f"${lr_single:,.0f}")
    with c3:
        st.metric("Gradient Boosting", f"${gb_single:,.0f}")
    with c4:
        st.metric("Ensemble Estimate", f"${avg_single:,.0f}")

    st.markdown("---")

    # ── Model Evaluation Row ──
    st.markdown("### 📊 Model Evaluation Metrics")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        st.metric("LR — MAE", f"${results['lr']['mae']:,.0f}")
    with m2:
        st.metric("LR — RMSE", f"${results['lr']['rmse']:,.0f}")
    with m3:
        st.metric("LR — R²", f"{results['lr']['r2']:.4f}")
    with m4:
        st.metric("GB — MAE", f"${results['gb']['mae']:,.0f}")
    with m5:
        st.metric("GB — RMSE", f"${results['gb']['rmse']:,.0f}")
    with m6:
        st.metric("GB — R²", f"{results['gb']['r2']:.4f}")

    st.markdown("---")

    # ── Tabbed Charts ──
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🎯 Predicted vs Actual",
        "📉 Residuals",
        "🌿 Feature Importance",
        "📍 Data Explorer",
        "📋 Model Summary",
    ])

    with tab1:
        st.plotly_chart(
            plot_pred_vs_actual(
                results["y_test"],
                results["lr"]["preds"],
                results["gb"]["preds"],
            ),
            use_container_width=True,
        )
        st.info(
            "Points close to the dashed line indicate accurate predictions. "
            "Green (Gradient Boosting) typically clusters tighter than Blue (Linear Regression)."
        )

    with tab2:
        st.plotly_chart(
            plot_residuals(
                results["y_test"],
                results["lr"]["preds"],
                results["gb"]["preds"],
            ),
            use_container_width=True,
        )
        st.info(
            "Residuals = Predicted − Actual. A narrow bell curve centred at 0 indicates less bias."
        )

    with tab3:
        st.plotly_chart(
            plot_feature_importance(results["importance"]),
            use_container_width=True,
        )
        with st.expander("📊 Full Importance Table"):
            st.dataframe(results["importance"].reset_index(drop=True), use_container_width=True)

    with tab4:
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(plot_price_distribution(df), use_container_width=True)
        with col_b:
            st.plotly_chart(plot_price_by_location(df), use_container_width=True)
        st.plotly_chart(plot_sqft_vs_price(df), use_container_width=True)

    with tab5:
        st.markdown("### Model Performance Comparison")
        st.markdown("")
        mc1, mc2 = st.columns(2)

        with mc1:
            st.markdown("#### 📐 Linear Regression")
            st.metric("MAE",  f"${results['lr']['mae']:,.2f}")
            st.metric("RMSE", f"${results['lr']['rmse']:,.2f}")
            st.metric("R² Score", f"{results['lr']['r2']:.6f}")

        with mc2:
            st.markdown("#### 🌿 Gradient Boosting")
            st.metric("MAE",  f"${results['gb']['mae']:,.2f}")
            st.metric("RMSE", f"${results['gb']['rmse']:,.2f}")
            st.metric("R² Score", f"{results['gb']['r2']:.6f}")

        st.markdown("---")
        winner = "Gradient Boosting 🌿" if results["gb"]["r2"] > results["lr"]["r2"] \
            else "Linear Regression 📐"
        st.success(f"**{winner}** performs better on this dataset (higher R²).")

        st.markdown("---")
        st.markdown("### Dataset Info")
        d1, d2, d3 = st.columns(3)
        with d1:
            st.metric("Total Samples", f"{len(df):,}")
        with d2:
            st.metric("Training Samples", f"{len(results['X_train']):,}")
        with d3:
            st.metric("Test Samples", f"{len(results['X_test']):,}")

    st.markdown("---")
    with st.expander("📂 Sample Data (first 30 rows)"):
        st.dataframe(df.head(30), use_container_width=True)

    st.markdown(
        "<p style='color:#6E7681; font-size:0.75rem; text-align:center; margin-top:2rem;'>"
        "⚠️ <b>Disclaimer:</b> Predictions are based on synthetic training data for educational purposes only. "
        "Do not use for actual real-estate decisions.</p>",
        unsafe_allow_html=True,
    )

else:
    # ── Landing Page ──
    st.markdown("")
    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        st.markdown("""
        <div style="
            background: rgba(15,23,18,0.80);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 24px;
            padding: 48px 40px;
            text-align: center;
            box-shadow: 0 16px 48px rgba(0,0,0,0.4);
        ">
            <h2 style="color: #E6EDF3; margin-bottom: 12px;">Welcome! 🏠</h2>
            <p style="color: #8B949E; font-size: 1.05rem; line-height: 1.8;">
                Configure property details in the sidebar and click
                <span style="color: #10B981; font-weight: 600;">Run Prediction</span>
                to get ML-powered price estimates.
            </p>
            <hr style="border-color: rgba(255,255,255,0.08); margin: 24px 0;">
            <p style="color: #6E7681; font-size: 0.85rem;">
                🧠 Models: <b>Linear Regression</b> &amp; <b>Gradient Boosting</b><br>
                🏡 Features: sqft, bedrooms, bathrooms, location, condition &amp; more<br>
                📊 Metrics: <b>MAE, RMSE, R² Score</b>
            </p>
        </div>
        """, unsafe_allow_html=True)