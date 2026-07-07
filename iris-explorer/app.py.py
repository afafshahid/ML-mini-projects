"""
🌸 Iris Dataset Explorer
Load, inspect, and visualize the classic Iris dataset.
Covers: data loading, descriptive statistics, scatter plots, histograms, and box plots.
Built with Streamlit, pandas, matplotlib, and seaborn.
"""

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Iris Dataset Explorer",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────
# Custom CSS — premium dark theme (mirrors reference app)
# ──────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    :root {
        --accent: #6C63FF;
        --accent-light: #8B83FF;
        --green: #00D68F;
        --red: #FF6B6B;
        --bg-card: rgba(17, 25, 40, 0.75);
        --border: rgba(255, 255, 255, 0.08);
    }

    html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }

    .stApp {
        background: linear-gradient(135deg, #0F0C29 0%, #1A1A2E 50%, #16213E 100%);
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D1117 0%, #161B22 100%);
        border-right: 1px solid var(--border);
    }

    [data-testid="stMetric"] {
        background: var(--bg-card);
        backdrop-filter: blur(16px);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 20px 24px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(108,99,255,0.15);
    }
    [data-testid="stMetric"] label {
        color: #8B949E !important; font-weight: 500 !important;
        font-size: 0.85rem !important; text-transform: uppercase; letter-spacing: 0.5px;
    }
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #E6EDF3 !important; font-weight: 700 !important; font-size: 1.8rem !important;
    }

    h1 { color: #E6EDF3 !important; font-weight: 800 !important; }
    h2 { color: #C9D1D9 !important; font-weight: 700 !important; }
    h3 { color: #C9D1D9 !important; font-weight: 600 !important; }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px; background: rgba(17,25,40,0.5); border-radius: 12px; padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent; border-radius: 8px; color: #8B949E;
        font-weight: 500; padding: 8px 20px; border: none;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6C63FF, #8B83FF) !important;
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
        background: linear-gradient(135deg, #6C63FF, #8B83FF) !important;
        color: white !important; border: none !important;
        border-radius: 12px !important; padding: 12px 32px !important;
        font-weight: 600 !important; font-size: 1rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 16px rgba(108,99,255,0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 24px rgba(108,99,255,0.5) !important;
    }

    .stDataFrame { border-radius: 12px !important; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────
# Matplotlib / Seaborn dark theme helpers
# ──────────────────────────────────────────────────
PALETTE = ["#6C63FF", "#00D68F", "#FF6B6B"]
SPECIES  = ["setosa", "versicolor", "virginica"]
BG       = "#0F1923"
CARD_BG  = "#111928"
TEXT     = "#C9D1D9"
GRID     = "#1E2D3D"

def apply_dark_style(ax, fig):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=TEXT, labelsize=10)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.grid(color=GRID, linestyle="--", linewidth=0.6, alpha=0.7)


# ──────────────────────────────────────────────────
# Load dataset
# ──────────────────────────────────────────────────
@st.cache_data
def load_iris() -> pd.DataFrame:
    df = sns.load_dataset("iris")
    return df

df = load_iris()
features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
FEATURE_LABELS = {
    "sepal_length": "Sepal Length (cm)",
    "sepal_width":  "Sepal Width (cm)",
    "petal_length": "Petal Length (cm)",
    "petal_width":  "Petal Width (cm)",
}


# ──────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("# 🌸 Iris Explorer")
    st.markdown("---")

    st.markdown("### Filter Species")
    selected_species = st.multiselect(
        "Select species to display",
        options=SPECIES,
        default=SPECIES,
    )

    st.markdown("### Scatter Plot Settings")
    x_axis = st.selectbox("X-axis feature", features, index=0,
                          format_func=lambda f: FEATURE_LABELS[f])
    y_axis = st.selectbox("Y-axis feature", features, index=2,
                          format_func=lambda f: FEATURE_LABELS[f])

    st.markdown("### Histogram / Box Plot Feature")
    hist_feature = st.selectbox("Feature to plot", features, index=0,
                                format_func=lambda f: FEATURE_LABELS[f])

    st.markdown("### Histogram Bins")
    n_bins = st.slider("Number of bins", min_value=5, max_value=40, value=20)

    st.markdown("---")
    st.markdown(
        "<p style='color:#8B949E; font-size:0.75rem; text-align:center;'>"
        "Dataset: Fisher's Iris (1936)<br>"
        "Loaded via <b>seaborn</b> · Visualised with <b>matplotlib</b></p>",
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────
# Filter data
# ──────────────────────────────────────────────────
if not selected_species:
    st.warning("⚠️ Please select at least one species from the sidebar.")
    st.stop()

filtered_df = df[df["species"].isin(selected_species)].reset_index(drop=True)
species_palette = {sp: col for sp, col in zip(SPECIES, PALETTE)}


# ──────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────
st.markdown("# 🌸 Iris Dataset Explorer")
st.markdown("*Load, inspect, and visualise the classic Iris dataset with pandas, seaborn & matplotlib*")
st.markdown("---")


# ──────────────────────────────────────────────────
# Summary metrics row
# ──────────────────────────────────────────────────
st.markdown("### 📊 Dataset at a Glance")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Rows",    f"{len(filtered_df):,}")
col2.metric("Features",      f"{len(features)}")
col3.metric("Species",       f"{filtered_df['species'].nunique()}")
col4.metric("Missing Values", f"{filtered_df.isnull().sum().sum()}")

st.markdown("---")


# ──────────────────────────────────────────────────
# Tabs
# ──────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Data Inspection",
    "📈 Scatter Plot",
    "📊 Histograms",
    "📦 Box Plots",
    "🔢 Descriptive Stats",
])


# ── Tab 1: Data Inspection ────────────────────────
with tab1:
    st.markdown("### Shape & Columns")
    ic1, ic2 = st.columns(2)
    ic1.info(f"**Shape:** {filtered_df.shape[0]} rows × {filtered_df.shape[1]} columns")
    ic2.info(f"**Columns:** {', '.join(filtered_df.columns.tolist())}")

    st.markdown("### First 10 Rows — `.head(10)`")
    st.dataframe(filtered_df.head(10), use_container_width=True)

    st.markdown("### Data Types & Non-Null Counts — `.info()`")
    info_data = {
        "Column":    filtered_df.columns.tolist(),
        "Dtype":     [str(filtered_df[c].dtype) for c in filtered_df.columns],
        "Non-Null":  [filtered_df[c].notna().sum() for c in filtered_df.columns],
        "Null":      [filtered_df[c].isna().sum()  for c in filtered_df.columns],
    }
    st.dataframe(pd.DataFrame(info_data), use_container_width=True)

    st.markdown("### Species Distribution")
    dist = filtered_df["species"].value_counts().reset_index()
    dist.columns = ["Species", "Count"]
    st.dataframe(dist, use_container_width=True)


# ── Tab 2: Scatter Plot ───────────────────────────
with tab2:
    st.markdown(f"### {FEATURE_LABELS[x_axis]}  vs  {FEATURE_LABELS[y_axis]}")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for sp, col in species_palette.items():
        if sp not in selected_species:
            continue
        sub = filtered_df[filtered_df["species"] == sp]
        ax.scatter(sub[x_axis], sub[y_axis],
                   color=col, alpha=0.75, edgecolors="none", s=60, label=sp.capitalize())

    ax.set_xlabel(FEATURE_LABELS[x_axis], fontsize=11)
    ax.set_ylabel(FEATURE_LABELS[y_axis], fontsize=11)
    ax.set_title(f"Scatter: {FEATURE_LABELS[x_axis]} vs {FEATURE_LABELS[y_axis]}", fontsize=13)
    apply_dark_style(ax, fig)
    legend = ax.legend(facecolor=CARD_BG, edgecolor=GRID, labelcolor=TEXT, fontsize=10)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.info("💡 **Insight:** Petal dimensions (length vs width) give the clearest species separation "
            "— setosa clusters far from versicolor and virginica.")


# ── Tab 3: Histograms ─────────────────────────────
with tab3:
    st.markdown(f"### Distribution of {FEATURE_LABELS[hist_feature]}")

    fig, ax = plt.subplots(figsize=(9, 5))
    for sp, col in species_palette.items():
        if sp not in selected_species:
            continue
        sub = filtered_df[filtered_df["species"] == sp]
        ax.hist(sub[hist_feature], bins=n_bins, color=col, alpha=0.6,
                edgecolor="none", label=sp.capitalize())

    ax.set_xlabel(FEATURE_LABELS[hist_feature], fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title(f"Histogram: {FEATURE_LABELS[hist_feature]}", fontsize=13)
    apply_dark_style(ax, fig)
    ax.legend(facecolor=CARD_BG, edgecolor=GRID, labelcolor=TEXT, fontsize=10)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("### All Features — Distribution Overview")
    fig2, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig2.patch.set_facecolor(BG)
    for i, feat in enumerate(features):
        ax = axes[i // 2][i % 2]
        for sp, col in species_palette.items():
            if sp not in selected_species:
                continue
            sub = filtered_df[filtered_df["species"] == sp]
            ax.hist(sub[feat], bins=15, color=col, alpha=0.6, edgecolor="none")
        ax.set_title(FEATURE_LABELS[feat], fontsize=10)
        apply_dark_style(ax, fig2)

    patches = [mpatches.Patch(color=species_palette[sp], label=sp.capitalize(), alpha=0.7)
               for sp in selected_species]
    fig2.legend(handles=patches, loc="lower center", ncol=len(selected_species),
                facecolor=CARD_BG, edgecolor=GRID, labelcolor=TEXT, fontsize=10,
                bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout()
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)


# ── Tab 4: Box Plots ──────────────────────────────
with tab4:
    st.markdown(f"### Box Plot — {FEATURE_LABELS[hist_feature]} by Species")

    fig, ax = plt.subplots(figsize=(9, 5))
    data_by_species = [
        filtered_df.loc[filtered_df["species"] == sp, hist_feature].dropna().values
        for sp in selected_species
    ]
    bp = ax.boxplot(data_by_species, patch_artist=True, notch=False,
                    medianprops=dict(color="#FFFFFF", linewidth=2),
                    whiskerprops=dict(color=TEXT, linewidth=1.2),
                    capprops=dict(color=TEXT, linewidth=1.2),
                    flierprops=dict(markerfacecolor=TEXT, markeredgecolor=TEXT,
                                   marker="o", markersize=4, alpha=0.5))
    for patch, sp in zip(bp["boxes"], selected_species):
        patch.set_facecolor(species_palette[sp])
        patch.set_alpha(0.75)

    ax.set_xticks(range(1, len(selected_species) + 1))
    ax.set_xticklabels([s.capitalize() for s in selected_species])
    ax.set_ylabel(FEATURE_LABELS[hist_feature], fontsize=11)
    ax.set_title(f"Box Plot: {FEATURE_LABELS[hist_feature]}", fontsize=13)
    apply_dark_style(ax, fig)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("### All Features — Box Plot Grid")
    fig2, axes = plt.subplots(1, 4, figsize=(14, 5.5))
    fig2.patch.set_facecolor(BG)
    for i, feat in enumerate(features):
        ax = axes[i]
        data_by_sp = [
            filtered_df.loc[filtered_df["species"] == sp, feat].dropna().values
            for sp in selected_species
        ]
        bp2 = ax.boxplot(data_by_sp, patch_artist=True,
                         medianprops=dict(color="#FFFFFF", linewidth=1.8),
                         whiskerprops=dict(color=TEXT, linewidth=1),
                         capprops=dict(color=TEXT, linewidth=1),
                         flierprops=dict(markerfacecolor=TEXT, markeredgecolor=TEXT,
                                         marker="o", markersize=3, alpha=0.5))
        for patch, sp in zip(bp2["boxes"], selected_species):
            patch.set_facecolor(species_palette[sp])
            patch.set_alpha(0.75)
        ax.set_xticks(range(1, len(selected_species) + 1))
        ax.set_xticklabels([s[:3].capitalize() for s in selected_species], fontsize=8)
        ax.set_title(FEATURE_LABELS[feat].replace(" (cm)", ""), fontsize=9)
        apply_dark_style(ax, fig2)

    plt.tight_layout()
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)

    st.info("💡 **Outlier check:** Sepal width has the most spread for setosa. "
            "Petal features show very low variance within each species.")


# ── Tab 5: Descriptive Statistics ─────────────────
with tab5:
    st.markdown("### `.describe()` — Numeric Summary")
    desc = filtered_df[features].describe().T
    desc.index = [FEATURE_LABELS[f] for f in features]
    st.dataframe(desc.style.format("{:.3f}"), use_container_width=True)

    st.markdown("### Per-Species Statistics")
    for sp in selected_species:
        with st.expander(f"📌 {sp.capitalize()}"):
            sub = filtered_df[filtered_df["species"] == sp][features]
            sub_desc = sub.describe().T
            sub_desc.index = [FEATURE_LABELS[f] for f in features]
            st.dataframe(sub_desc.style.format("{:.3f}"), use_container_width=True)

    st.markdown("### Correlation Matrix (numeric features)")
    corr = filtered_df[features].corr()
    corr.index   = [FEATURE_LABELS[f] for f in features]
    corr.columns = [FEATURE_LABELS[f] for f in features]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
        linewidths=0.5, linecolor=GRID,
        annot_kws={"size": 10, "color": TEXT},
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix", fontsize=13, color=TEXT)
    ax.tick_params(colors=TEXT, labelsize=9)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD_BG)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.info("💡 **Key correlation:** Petal length and petal width are highly correlated (r ≈ 0.96), "
            "making either a strong predictor. Sepal width is nearly uncorrelated with the other features.")


# ──────────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='color:#6E7681; font-size:0.75rem; text-align:center; margin-top:1rem;'>"
    "📚 <b>Iris Dataset</b> — R.A. Fisher (1936) · 150 samples · 3 species · 4 features<br>"
    "Built with <b>Streamlit</b>, <b>pandas</b>, <b>seaborn</b>, and <b>matplotlib</b></p>",
    unsafe_allow_html=True,
)