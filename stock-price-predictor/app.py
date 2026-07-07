"""
📈 Stock Price Predictor — Predict Next Day's Closing Price
Uses historical stock data from Yahoo Finance with Linear Regression & Random Forest models.
Built with Streamlit for an interactive, beautiful UI experience.
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────
# Custom CSS for Premium Look
# ──────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Root variables */
    :root {
        --accent: #6C63FF;
        --accent-light: #8B83FF;
        --green: #00D68F;
        --red: #FF6B6B;
        --bg-card: rgba(17, 25, 40, 0.75);
        --border: rgba(255, 255, 255, 0.08);
    }

    /* Global font */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }

    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0F0C29 0%, #1A1A2E 50%, #16213E 100%);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D1117 0%, #161B22 100%);
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #E6EDF3 !important;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: var(--bg-card);
        backdrop-filter: blur(16px);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 20px 24px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(108, 99, 255, 0.15);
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
        font-size: 1.8rem !important;
    }

    /* Headers */
    h1 { color: #E6EDF3 !important; font-weight: 800 !important; }
    h2 { color: #C9D1D9 !important; font-weight: 700 !important; }
    h3 { color: #C9D1D9 !important; font-weight: 600 !important; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(17, 25, 40, 0.5);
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
        background: linear-gradient(135deg, #6C63FF, #8B83FF) !important;
        color: white !important;
    }

    /* Divider */
    hr { border-color: var(--border) !important; }

    /* Expander */
    .streamlit-expanderHeader {
        background: var(--bg-card) !important;
        border-radius: 12px !important;
        color: #E6EDF3 !important;
        font-weight: 600 !important;
    }

    /* Info/Success/Warning boxes */
    .stAlert {
        border-radius: 12px !important;
        border: none !important;
    }

    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #6C63FF, #8B83FF) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 32px !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 16px rgba(108, 99, 255, 0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 24px rgba(108, 99, 255, 0.5) !important;
    }

    /* Select box */
    .stSelectbox [data-baseweb="select"] {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
    }

    /* Dataframe */
    .stDataFrame {
        border-radius: 12px !important;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────
# Helper Functions
# ──────────────────────────────────────────────────
POPULAR_STOCKS = {
    "Apple (AAPL)": "AAPL",
    "Tesla (TSLA)": "TSLA",
    "Microsoft (MSFT)": "MSFT",
    "Amazon (AMZN)": "AMZN",
    "Google (GOOGL)": "GOOGL",
    "NVIDIA (NVDA)": "NVDA",
    "Meta (META)": "META",
    "Netflix (NFLX)": "NFLX",
    "AMD (AMD)": "AMD",
    "Disney (DIS)": "DIS",
}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_stock_data(ticker: str, period: str = "2y") -> pd.DataFrame:
    """Fetch historical stock data from Yahoo Finance."""
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    df.index = df.index.tz_localize(None)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional features for better predictions."""
    data = df.copy()

    # Price-based features
    data["Price_Range"] = data["High"] - data["Low"]
    data["Price_Change"] = data["Close"] - data["Open"]
    data["Price_Change_Pct"] = data["Price_Change"] / data["Open"] * 100

    # Moving averages
    data["MA_5"] = data["Close"].rolling(window=5).mean()
    data["MA_10"] = data["Close"].rolling(window=10).mean()
    data["MA_20"] = data["Close"].rolling(window=20).mean()

    # Volatility (rolling standard deviation)
    data["Volatility_5"] = data["Close"].rolling(window=5).std()
    data["Volatility_10"] = data["Close"].rolling(window=10).std()

    # Relative Strength Index (RSI) — 14-day
    delta = data["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    data["RSI_14"] = 100 - (100 / (1 + rs))

    # Volume features
    data["Volume_MA_5"] = data["Volume"].rolling(window=5).mean()
    data["Volume_Ratio"] = data["Volume"] / data["Volume_MA_5"]

    # Lag features (previous days' closing prices)
    for lag in [1, 2, 3, 5]:
        data[f"Close_Lag_{lag}"] = data["Close"].shift(lag)

    # Target: next day's closing price
    data["Target"] = data["Close"].shift(-1)

    # Drop NaN rows
    data.dropna(inplace=True)
    return data


def train_models(data: pd.DataFrame):
    """Train Linear Regression and Random Forest models."""
    feature_cols = [
        "Open", "High", "Low", "Volume",
        "Price_Range", "Price_Change", "Price_Change_Pct",
        "MA_5", "MA_10", "MA_20",
        "Volatility_5", "Volatility_10",
        "RSI_14",
        "Volume_MA_5", "Volume_Ratio",
        "Close_Lag_1", "Close_Lag_2", "Close_Lag_3", "Close_Lag_5",
    ]

    X = data[feature_cols]
    y = data["Target"]

    # Time-based split (last 20% as test set to respect temporal order)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Train Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)

    # Train Random Forest
    rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)

    # Calculate metrics
    results = {
        "lr": {
            "model": lr,
            "predictions": lr_preds,
            "mae": mean_absolute_error(y_test, lr_preds),
            "rmse": np.sqrt(mean_squared_error(y_test, lr_preds)),
            "r2": r2_score(y_test, lr_preds),
        },
        "rf": {
            "model": rf,
            "predictions": rf_preds,
            "mae": mean_absolute_error(y_test, rf_preds),
            "rmse": np.sqrt(mean_squared_error(y_test, rf_preds)),
            "r2": r2_score(y_test, rf_preds),
        },
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_cols": feature_cols,
        "dates_test": data.index[split_idx:split_idx + len(y_test)],
    }

    # Feature importance from Random Forest
    importance = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": rf.feature_importances_
    }).sort_values("Importance", ascending=False)
    results["feature_importance"] = importance

    return results


def predict_next_day(model, data: pd.DataFrame, feature_cols: list):
    """Predict the next trading day's closing price."""
    latest = data[feature_cols].iloc[-1:].copy()
    prediction = model.predict(latest)[0]
    return prediction


# ──────────────────────────────────────────────────
# Plotting Functions
# ──────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#C9D1D9"),
    margin=dict(l=20, r=20, t=50, b=20),
    legend=dict(
        bgcolor="rgba(17,25,40,0.6)",
        bordercolor="rgba(255,255,255,0.08)",
        borderwidth=1,
        font=dict(size=12),
    ),
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", showgrid=True),
    yaxis=dict(gridcolor="rgba(255,255,255,0.05)", showgrid=True),
)


def plot_price_history(df: pd.DataFrame, ticker: str):
    """Create an interactive candlestick + volume chart."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.75, 0.25],
        subplot_titles=("", "Volume"),
    )

    # Candlestick chart
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        increasing_line_color="#00D68F", decreasing_line_color="#FF6B6B",
        increasing_fillcolor="#00D68F", decreasing_fillcolor="#FF6B6B",
        name="OHLC",
    ), row=1, col=1)

    # Moving averages
    if "MA_20" not in df.columns:
        df["MA_20"] = df["Close"].rolling(20).mean()
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Close"].rolling(20).mean(),
        line=dict(color="#6C63FF", width=1.5), name="MA 20", opacity=0.8,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Close"].rolling(50).mean(),
        line=dict(color="#FFD93D", width=1.5), name="MA 50", opacity=0.8,
    ), row=1, col=1)

    # Volume bars
    colors = ["#00D68F" if c >= o else "#FF6B6B" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], marker_color=colors, opacity=0.5, name="Volume",
    ), row=2, col=1)

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text=f"{ticker} — Price History", font=dict(size=20, color="#E6EDF3")),
        height=550,
        xaxis_rangeslider_visible=False,
        showlegend=True,
    )
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)

    return fig


def plot_predictions(dates, y_true, lr_preds, rf_preds, ticker):
    """Plot actual vs predicted closing prices."""
    fig = go.Figure()

    # Actual prices
    fig.add_trace(go.Scatter(
        x=dates, y=y_true,
        mode="lines",
        name="Actual Close",
        line=dict(color="#E6EDF3", width=2.5),
    ))

    # Linear Regression predictions
    fig.add_trace(go.Scatter(
        x=dates, y=lr_preds,
        mode="lines",
        name="Linear Regression",
        line=dict(color="#6C63FF", width=2, dash="dot"),
    ))

    # Random Forest predictions
    fig.add_trace(go.Scatter(
        x=dates, y=rf_preds,
        mode="lines",
        name="Random Forest",
        line=dict(color="#00D68F", width=2, dash="dash"),
    ))

    layout = {**PLOT_LAYOUT}
    layout["yaxis"] = {**layout.get("yaxis", {}), "title": "Price ($)"}
    layout["xaxis"] = {**layout.get("xaxis", {}), "title": "Date"}
    fig.update_layout(
        **layout,
        title=dict(text=f"{ticker} — Actual vs Predicted Closing Price", font=dict(size=20, color="#E6EDF3")),
        height=480,
        hovermode="x unified",
    )

    return fig


def plot_residuals(dates, y_true, lr_preds, rf_preds):
    """Plot prediction errors (residuals)."""
    fig = go.Figure()

    lr_residuals = np.array(y_true) - np.array(lr_preds)
    rf_residuals = np.array(y_true) - np.array(rf_preds)

    fig.add_trace(go.Bar(
        x=dates, y=lr_residuals,
        name="LR Error", marker_color="rgba(108,99,255,0.6)",
    ))
    fig.add_trace(go.Bar(
        x=dates, y=rf_residuals,
        name="RF Error", marker_color="rgba(0,214,143,0.6)",
    ))

    fig.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")

    layout = {**PLOT_LAYOUT}
    layout["yaxis"] = {**layout.get("yaxis", {}), "title": "Error ($)"}
    fig.update_layout(
        **layout,
        title=dict(text="Prediction Errors (Residuals)", font=dict(size=18, color="#E6EDF3")),
        height=350,
        barmode="group",
    )
    return fig


def plot_feature_importance(importance_df):
    """Plot Random Forest feature importances."""
    top = importance_df.head(12)

    fig = go.Figure(go.Bar(
        x=top["Importance"],
        y=top["Feature"],
        orientation="h",
        marker=dict(
            color=top["Importance"],
            colorscale=[[0, "#6C63FF"], [1, "#00D68F"]],
        ),
    ))

    layout = {**PLOT_LAYOUT}
    layout["yaxis"] = {"autorange": "reversed", "gridcolor": "rgba(255,255,255,0.05)"}
    layout["xaxis"] = {**layout.get("xaxis", {}), "title": "Importance"}
    fig.update_layout(
        **layout,
        title=dict(text="Top Features — Random Forest", font=dict(size=18, color="#E6EDF3")),
        height=420,
    )
    return fig


# ──────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("# 📈 Stock Predictor")
    st.markdown("---")

    st.markdown("### Select Stock")
    stock_choice = st.selectbox(
        "Choose a stock",
        list(POPULAR_STOCKS.keys()),
        index=0,
        label_visibility="collapsed",
    )
    ticker = POPULAR_STOCKS[stock_choice]

    custom_ticker = st.text_input("Or enter a custom ticker", placeholder="e.g., GOOG, BABA")
    if custom_ticker.strip():
        ticker = custom_ticker.strip().upper()

    st.markdown("### Data Period")
    period = st.select_slider(
        "Historical data range",
        options=["6mo", "1y", "2y", "5y", "10y"],
        value="2y",
    )

    st.markdown("---")
    run_button = st.button("🚀  Run Prediction", use_container_width=True)

    st.markdown("---")
    st.markdown(
        "<p style='color:#8B949E; font-size:0.75rem; text-align:center;'>"
        "Powered by Yahoo Finance & scikit-learn<br>"
        "Built with Streamlit</p>",
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────
# Main Content
# ──────────────────────────────────────────────────
st.markdown(f"# 📈 Stock Price Predictor")
st.markdown(f"*Predicting next-day closing price for **{ticker}** using Machine Learning*")
st.markdown("---")

if run_button or "results" in st.session_state:
    if run_button:
        # Fetch and process data
        with st.spinner("📡 Fetching stock data from Yahoo Finance..."):
            raw_df = fetch_stock_data(ticker, period)

        if raw_df.empty or len(raw_df) < 50:
            st.error(f"❌ Not enough data found for **{ticker}**. Please check the ticker symbol.")
            st.stop()

        with st.spinner("⚙️ Engineering features & training models..."):
            featured_df = engineer_features(raw_df)
            results = train_models(featured_df)

        # Predict next day
        lr_next = predict_next_day(results["lr"]["model"], featured_df, results["feature_cols"])
        rf_next = predict_next_day(results["rf"]["model"], featured_df, results["feature_cols"])

        # Store in session state
        st.session_state["results"] = results
        st.session_state["raw_df"] = raw_df
        st.session_state["featured_df"] = featured_df
        st.session_state["lr_next"] = lr_next
        st.session_state["rf_next"] = rf_next
        st.session_state["ticker"] = ticker

    # Retrieve from session state
    results = st.session_state["results"]
    raw_df = st.session_state["raw_df"]
    featured_df = st.session_state["featured_df"]
    lr_next = st.session_state["lr_next"]
    rf_next = st.session_state["rf_next"]
    ticker = st.session_state["ticker"]

    last_close = raw_df["Close"].iloc[-1]
    lr_change = ((lr_next - last_close) / last_close) * 100
    rf_change = ((rf_next - last_close) / last_close) * 100

    # ── Key Metrics Row ──
    st.markdown("### 🔮 Next Trading Day Prediction")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Last Close", f"${last_close:.2f}")
    with col2:
        st.metric("LR Prediction", f"${lr_next:.2f}", f"{lr_change:+.2f}%")
    with col3:
        st.metric("RF Prediction", f"${rf_next:.2f}", f"{rf_change:+.2f}%")
    with col4:
        avg_pred = (lr_next + rf_next) / 2
        avg_change = ((avg_pred - last_close) / last_close) * 100
        st.metric("Avg Prediction", f"${avg_pred:.2f}", f"{avg_change:+.2f}%")

    st.markdown("---")

    # ── Tabbed Charts ──
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Price History",
        "🎯 Predictions vs Actual",
        "📉 Residual Analysis",
        "🌲 Feature Importance",
        "📋 Model Metrics",
    ])

    with tab1:
        st.plotly_chart(
            plot_price_history(raw_df, ticker),
            use_container_width=True,
        )

    with tab2:
        st.plotly_chart(
            plot_predictions(
                results["dates_test"],
                results["y_test"].values,
                results["lr"]["predictions"],
                results["rf"]["predictions"],
                ticker,
            ),
            use_container_width=True,
        )

    with tab3:
        st.plotly_chart(
            plot_residuals(
                results["dates_test"],
                results["y_test"].values,
                results["lr"]["predictions"],
                results["rf"]["predictions"],
            ),
            use_container_width=True,
        )

    with tab4:
        st.plotly_chart(
            plot_feature_importance(results["feature_importance"]),
            use_container_width=True,
        )

        with st.expander("📊 Full Feature Importance Table"):
            st.dataframe(
                results["feature_importance"].reset_index(drop=True),
                use_container_width=True,
            )

    with tab5:
        st.markdown("### Model Performance Comparison")
        st.markdown("")

        mc1, mc2 = st.columns(2)

        with mc1:
            st.markdown("#### 📐 Linear Regression")
            lr_metrics = results["lr"]
            st.metric("MAE", f"${lr_metrics['mae']:.4f}")
            st.metric("RMSE", f"${lr_metrics['rmse']:.4f}")
            st.metric("R² Score", f"{lr_metrics['r2']:.6f}")

        with mc2:
            st.markdown("#### 🌲 Random Forest")
            rf_metrics = results["rf"]
            st.metric("MAE", f"${rf_metrics['mae']:.4f}")
            st.metric("RMSE", f"${rf_metrics['rmse']:.4f}")
            st.metric("R² Score", f"{rf_metrics['r2']:.6f}")

        st.markdown("---")

        # Winner callout
        if results["rf"]["r2"] > results["lr"]["r2"]:
            winner, icon = "Random Forest", "🌲"
        else:
            winner, icon = "Linear Regression", "📐"

        st.success(f"{icon} **{winner}** performs better on this dataset (higher R² score).")

        st.markdown("---")
        st.markdown("### Dataset Info")
        info_col1, info_col2, info_col3 = st.columns(3)
        with info_col1:
            st.metric("Total Data Points", f"{len(raw_df):,}")
        with info_col2:
            st.metric("Training Samples", f"{len(results['X_train']):,}")
        with info_col3:
            st.metric("Test Samples", f"{len(results['X_test']):,}")

    st.markdown("---")

    # ── Raw Data Preview ──
    with st.expander("📂 View Raw Stock Data (Last 30 Days)"):
        display_df = raw_df.tail(30)[["Open", "High", "Low", "Close", "Volume"]].copy()
        display_df.index = display_df.index.strftime("%Y-%m-%d")
        st.dataframe(display_df, use_container_width=True)

    # ── Disclaimer ──
    st.markdown(
        "<p style='color:#6E7681; font-size:0.75rem; text-align:center; margin-top:2rem;'>"
        "⚠️ <b>Disclaimer:</b> This tool is for educational purposes only. "
        "Stock predictions are inherently uncertain. Do not use this for real investment decisions.</p>",
        unsafe_allow_html=True,
    )

else:
    # Landing page
    st.markdown("")
    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        st.markdown("""
        <div style="
            background: rgba(17,25,40,0.75);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 24px;
            padding: 48px 40px;
            text-align: center;
            box-shadow: 0 16px 48px rgba(0,0,0,0.4);
        ">
            <h2 style="color: #E6EDF3; margin-bottom: 12px;">Welcome! 👋</h2>
            <p style="color: #8B949E; font-size: 1.1rem; line-height: 1.8;">
                Select a stock from the sidebar and click
                <span style="color: #6C63FF; font-weight: 600;">Run Prediction</span>
                to see ML-powered next-day closing price forecasts.
            </p>
            <hr style="border-color: rgba(255,255,255,0.08); margin: 24px 0;">
            <p style="color: #6E7681; font-size: 0.85rem;">
                🧠 Models: <b>Linear Regression</b> & <b>Random Forest</b><br>
                📡 Data: <b>Yahoo Finance (yfinance)</b><br>
                📊 Features: OHLCV + Technical Indicators
            </p>
        </div>
        """, unsafe_allow_html=True)
