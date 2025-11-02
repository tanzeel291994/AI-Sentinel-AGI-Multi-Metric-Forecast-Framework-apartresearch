
import os
import numpy as np
import pandas as pd
import torch
import streamlit as st
import plotly.express as px
from chronos import BaseChronosPipeline

st.set_page_config(page_title="AI Sentinel — Chronos Forecast", layout="wide")
st.title("🔮 AI Sentinel — Chronos Forecast (Compute vs. Publication Date)")
st.caption("Zero-shot time-series forecast using Amazon Chronos-Bolt on historical compute (FLOPs).")

DATE_COL = "Publication date"
COMPUTE_COL = "Training compute (FLOP)"

def to_numeric(s):
    if s is None:
        return np.nan
    if isinstance(s, (int, float, np.number)):
        return float(s)
    s = str(s)
    for ch in [",","_","$","~",">","<"," "]:
        s = s.replace(ch, "")
    try:
        return float(s)
    except Exception:
        num = "".join(ch for ch in s if (ch.isdigit() or ch in ".-eE"))
        try:
            return float(num)
        except Exception:
            return np.nan

@st.cache_data
def load_csv(path_or_buffer):
    df = pd.read_csv(path_or_buffer)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL]).sort_values(DATE_COL)
    df[COMPUTE_COL] = df[COMPUTE_COL].apply(to_numeric)
    return df

# Sidebar: data
st.sidebar.header("Data")
uploaded = st.sidebar.file_uploader("Upload all_ai_models.csv", type=["csv"])
default_path = "all_ai_models.csv"
if uploaded is not None:
    df = load_csv(uploaded)
elif os.path.exists(default_path):
    df = load_csv(default_path)
else:
    st.warning("Please upload your CSV to proceed.")
    st.stop()

# Aggregate monthly median compute (robust to outliers), forward-fill small gaps
ts = (
    df.set_index(DATE_COL)[COMPUTE_COL]
      .dropna()
      .resample("MS")
      .median()
      .interpolate(limit_direction="both")
)

if ts.empty or len(ts) < 12:
    st.error("Not enough historical points to forecast. Need at least 12 monthly points after aggregation.")
    st.stop()

st.sidebar.header("Forecast settings")
horizon = st.sidebar.slider("Prediction length (months)", min_value=6, max_value=36, value=12, step=6)
use_log = st.sidebar.checkbox("Model on log10(FLOPs)", value=True)
model_name = st.sidebar.selectbox(
    "Chronos model",
    ["amazon/chronos-bolt-tiny", "amazon/chronos-bolt-mini", "amazon/chronos-bolt-small", "amazon/chronos-bolt-base"],
    index=2
)
device = st.sidebar.selectbox("Device", ["cpu", "cuda", "mps"], index=0)

series = ts.values.astype(np.float32)
if use_log:
    series = np.log10(np.clip(series, a_min=1.0, a_max=None))

st.info(f"Using **{model_name}** on **{device}** | history points: {len(series)} | horizon: {horizon}")

# Load Chronos-Bolt pipeline
@st.cache_resource
def load_pipeline(model_name, device):
    pipe = BaseChronosPipeline.from_pretrained(
        model_name,
        device_map=device,
        torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
    )
    return pipe

pipe = load_pipeline(model_name, device)

# Forecast (Chronos returns quantile forecasts: [num_series, num_quantiles, pred_len])
context = torch.tensor(series)
with torch.inference_mode():
    fc = pipe.predict(context=context, prediction_length=horizon)

# Convert to numpy
fc = fc.detach().cpu().numpy()
# If quantiles present, take the middle/median quantile if available, otherwise mean over quantiles
if fc.ndim == 3:
    qdim = 1
    mid_idx = fc.shape[qdim] // 2
    yhat = fc[0, mid_idx, :]
else:
    yhat = fc[0]

# Inverse log if needed
if use_log:
    hist_vals = (10 ** series)
    yhat_vals = (10 ** yhat)
else:
    hist_vals = series
    yhat_vals = yhat

# Build timeline for plotting
hist_index = ts.index
future_index = pd.date_range(hist_index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
hist_df = pd.DataFrame({"date": hist_index, "compute": hist_vals, "segment": "history"})
pred_df = pd.DataFrame({"date": future_index, "compute": yhat_vals, "segment": "forecast"})
plot_df = pd.concat([hist_df, pred_df], ignore_index=True)

# Plot
fig = px.line(plot_df, x="date", y="compute", color="segment", markers=True)
fig.update_layout(
    yaxis_type="log",
    yaxis_title="Training compute (FLOP) (log scale)",
    xaxis_title="Date",
    height=500,
    legend_title=""
)
st.plotly_chart(fig, use_container_width=True)

# Table preview
st.subheader("Forecast table (head)")
st.dataframe(pred_df.head(12), use_container_width=True)
st.caption("Chronos-Bolt produces quantile forecasts; we plot the central tendency (median if available).")
