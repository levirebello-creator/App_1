import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import io

st.set_page_config(
    page_title="Excel Data Analyzer",
    page_icon="📊",
    layout="wide"
)

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 700;
        background: linear-gradient(90deg, #1f77b4, #17a2b8);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .metric-card {
        background: #f8f9fa; border-radius: 10px;
        padding: 1rem 1.5rem; margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
    .forecast-yes {
        background: #d4edda; border-left: 4px solid #28a745;
        border-radius: 8px; padding: 0.7rem 1rem;
        color: #155724; font-weight: 600;
    }
    .forecast-no {
        background: #fff3cd; border-left: 4px solid #ffc107;
        border-radius: 8px; padding: 0.7rem 1rem;
        color: #856404; font-weight: 600;
    }
    .column-header {
        font-size: 1.15rem; font-weight: 600;
        color: #1f77b4; border-bottom: 2px solid #1f77b4;
        padding-bottom: 0.3rem; margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">📊 Excel Data Analyzer</p>', unsafe_allow_html=True)
st.markdown("Upload an Excel file to get **histograms**, **mean & median** stats, and a **forecasting suitability** check for every numeric column.")
st.markdown("---")

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    threshold_pct = st.slider(
        "Mean–Median closeness threshold (%)",
        min_value=1, max_value=30, value=10,
        help="If |mean - median| / mean ≤ this %, the column is flagged as forecast-ready."
    )
    bins = st.slider("Histogram bins", min_value=5, max_value=100, value=20)
    st.markdown("---")
    st.info("**How it works**\n\n"
            "When the mean and median of a column are close, the data is roughly symmetric "
            "(low skew). Symmetric distributions are generally more reliable for forecasting methods "
            "like linear regression and ARIMA.")

# ── File upload ───────────────────────────────────────────────────────────────
uploaded = st.file_uploader("Upload your Excel file (.xlsx / .xls)", type=["xlsx", "xls"])

if uploaded is None:
    st.markdown("""
    <div style='text-align:center; padding: 3rem; color: #888;'>
        <h3>📁 No file uploaded yet</h3>
        <p>Upload an Excel file above to start the analysis.</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_excel(file_bytes, filename):
    return pd.read_excel(io.BytesIO(file_bytes))

file_bytes = uploaded.read()
try:
    df = load_excel(file_bytes, uploaded.name)
except Exception as e:
    st.error(f"Could not read file: {e}")
    st.stop()

st.success(f"✅ Loaded **{uploaded.name}** — {df.shape[0]:,} rows × {df.shape[1]} columns")

with st.expander("🔍 Preview raw data (first 10 rows)"):
    st.dataframe(df.head(10), use_container_width=True)

# ── Filter numeric columns ────────────────────────────────────────────────────
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

if not num_cols:
    st.warning("No numeric columns found in this file. Please upload a file with at least one numeric column.")
    st.stop()

st.markdown(f"### 🔢 Numeric columns found: `{len(num_cols)}`")
st.write(", ".join([f"`{c}`" for c in num_cols]))
st.markdown("---")

# ── Analysis ──────────────────────────────────────────────────────────────────
summary_rows = []

for col in num_cols:
    series = df[col].dropna()

    if len(series) < 2:
        continue

    mean_val   = series.mean()
    median_val = series.median()
    std_val    = series.std()
    skew_val   = series.skew()

    # Closeness check
    if mean_val != 0:
        pct_diff = abs(mean_val - median_val) / abs(mean_val) * 100
    else:
        pct_diff = abs(mean_val - median_val) * 100

    forecast_ok = pct_diff <= threshold_pct

    summary_rows.append({
        "Column": col,
        "Count": len(series),
        "Mean": round(mean_val, 4),
        "Median": round(median_val, 4),
        "Std Dev": round(std_val, 4),
        "Skewness": round(skew_val, 4),
        "Mean–Median Gap (%)": round(pct_diff, 2),
        "Forecast Ready?": "✅ Yes" if forecast_ok else "⚠️ No"
    })

    # ── Column section ────────────────────────────────────────────────────────
    with st.container():
        st.markdown(f'<div class="column-header">📈 {col}</div>', unsafe_allow_html=True)

        c1, c2 = st.columns([2, 1])

        # Histogram
        with c1:
            fig, ax = plt.subplots(figsize=(7, 3.5))
            ax.hist(series, bins=bins, color="#1f77b4", edgecolor="white", alpha=0.85)
            ax.axvline(mean_val,   color="#e74c3c", linewidth=1.8, linestyle="--", label=f"Mean: {mean_val:.2f}")
            ax.axvline(median_val, color="#2ecc71", linewidth=1.8, linestyle="-",  label=f"Median: {median_val:.2f}")
            ax.set_title(f"Histogram — {col}", fontsize=11, fontweight="bold")
            ax.set_xlabel("Value"); ax.set_ylabel("Frequency")
            ax.legend(fontsize=9)
            ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
            ax.spines[["top", "right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        # Stats card
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <b>Count</b>: {len(series):,}<br>
                <b>Mean</b>: {mean_val:.4f}<br>
                <b>Median</b>: {median_val:.4f}<br>
                <b>Std Dev</b>: {std_val:.4f}<br>
                <b>Skewness</b>: {skew_val:.4f}<br>
                <b>Mean–Median Gap</b>: {pct_diff:.2f}%
            </div>
            """, unsafe_allow_html=True)

            if forecast_ok:
                st.markdown(f"""
                <div class="forecast-yes">
                    ✅ Suitable for Forecasting<br>
                    <small>Mean & median are within {threshold_pct}% of each other — data appears symmetric.</small>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="forecast-no">
                    ⚠️ Not Immediately Suitable<br>
                    <small>Gap is {pct_diff:.1f}% (threshold: {threshold_pct}%). Consider transforming the data (log, sqrt) before forecasting.</small>
                </div>""", unsafe_allow_html=True)

        st.markdown("---")

# ── Summary table ─────────────────────────────────────────────────────────────
if summary_rows:
    st.markdown("## 📋 Summary Table — All Numeric Columns")
    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df.set_index("Column"), use_container_width=True)

    csv = summary_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Summary as CSV",
        data=csv,
        file_name="analysis_summary.csv",
        mime="text/csv"
    )

st.markdown("""
---
<div style='text-align:center; color:#aaa; font-size:0.8rem;'>
    Built with Streamlit · Upload any Excel file to analyze
</div>
""", unsafe_allow_html=True)
