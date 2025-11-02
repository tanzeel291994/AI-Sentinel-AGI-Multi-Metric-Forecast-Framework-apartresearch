import os
import numpy as np
import pandas as pd
import torch
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from chronos import BaseChronosPipeline
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="AI Sentinel — Multi-Metric Forecast", layout="wide")
st.title("🔮 AI Sentinel — Multi-Metric Forecast Dashboard")
st.caption("Zero-shot time-series forecasting using Amazon Chronos-Bolt on multiple AI development metrics.")

DATE_COL = "Publication date"

# Define available metrics for forecasting
FORECAST_METRICS = {
    "Training compute (FLOP)": {
        "column": "Training compute (FLOP)",
        "title": "Training Compute (FLOPs)",
        "unit": "FLOPs",
        "log_scale": True,
        "color": "blue"
    },
    "Parameters": {
        "column": "Parameters", 
        "title": "Model Parameters",
        "unit": "Parameters",
        "log_scale": True,
        "color": "green"
    },
    "Training dataset size (gradients)": {
        "column": "Training dataset size (gradients)",
        "title": "Training Dataset Size",
        "unit": "Tokens/Gradients", 
        "log_scale": True,
        "color": "orange"
    },
    "Training time (hours)": {
        "column": "Training time (hours)",
        "title": "Training Time",
        "unit": "Hours",
        "log_scale": True,
        "color": "grey"
    },
    "Training power draw (W)": {
        "column": "Training power draw (W)",
        "title": "Training Power Draw",
        "unit": "Watts",
        "log_scale": True,
        "color": "purple"
    },
    "Training compute cost (2023 USD)": {
        "column": "Training compute cost (2023 USD)",
        "title": "Training Cost",
        "unit": "USD (2023)",
        "log_scale": True,
        "color": "brown"
    },
    "Training chip-hours": {
        "column": "Training chip-hours", 
        "title": "Training Chip-Hours",
        "unit": "Chip-Hours",
        "log_scale": True,
        "color": "magenta"
    },
    "Compute Efficiency Ratio": {
        "formula": ["Training compute (FLOP)", "Training chip-hours"],
        "operation": "divide",
        "title": "Compute Efficiency (FLOPs per Chip-Hour)",
        "unit": "FLOPs/Chip-Hour",
        "log_scale": True,
        "color": "navy",
        "insight": "Higher values = better hardware utilization"
    },
    "Cost Efficiency Ratio": {
        "formula": ["Training compute (FLOP)", "Training compute cost (2023 USD)"],
        "operation": "divide",
        "title": "Cost Efficiency (FLOPs per USD)",
        "unit": "FLOPs/USD",
        "log_scale": True,
        "color": "brown",
        "insight": "Higher values indicate cheaper compute scaling"
    },
    # 🧬 Capability-Linked Ratios
    "Compute per Parameter": {
        "formula": ["Training compute (FLOP)", "Parameters"],
        "operation": "divide",
        "title": "Compute per Parameter (FLOPs per Param)",
        "unit": "FLOPs/Param",
        "log_scale": True,
        "color": "blue",
        "insight": "Determines scaling regime (Kaplan’s law)"
    },
    "Benchmark Growth Elasticity": {
        "formula": ["Benchmark Score", "Training compute (FLOP)"],
        "operation": "divide",
        "title": "Benchmark Growth Rate (ΔScore / Δlog(Compute))",
        "unit": "Elasticity",
        "log_scale": False,
        "color": "blue",
        "insight": "Higher elasticity indicates capability acceleration"
    },

    # 🧩 Composite / AGI-Relevant Ratios
    "Cognitive Efficiency Index": {
        "formula": ["Benchmark Score", "Training dataset size (gradients)"],
        "operation": "multiply",
        "title": "Cognitive Efficiency Index ((Score × Data) / Compute)",
        "unit": "Composite Index",
        "log_scale": True,
        "color": "indigo",
        "insight": "Represents cognitive gain per compute unit"
    },
    "AGI Proximity Index": {
        "formula": ["Benchmark Score", "Training compute (FLOP)"],
        "operation": "multiply",
        "title": "AGI Proximity Index (Performance × Compute)",
        "unit": "Normalized Index",
        "log_scale": True,
        "color": "blue",
        "insight": "Normalized indicator of proximity to human-level capability"
    }
}
CAPABILITY_MILESTONES = {
    "GPT-3 Level": {"compute": 3.14e23, "parameters": 175e9, "year": 2020},
    "GPT-4 Level": {"compute": 2e25, "parameters": 1.8e12, "year": 2023},
    "Human Parity (Coding)": {"compute": 1e26, "parameters": 5e12, "target": True},
    "Human Parity (Research)": {"compute": 5e26, "parameters": 1e13, "target": True},
    "AGI Threshold": {"compute": 1e27, "parameters": 1e14, "target": True}
}

def to_numeric(s):
    if s is None:
        return np.nan
    if isinstance(s, (int, float, np.number)):
        return float(s)
    s = str(s)
    # Clean common formatting
    for ch in [",","_","$","~",">","<"," ","USD","FLOP","W","hours"]:
        s = s.replace(ch, "")
    try:
        return float(s)
    except Exception:
        # Extract numeric part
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
    
    # Clean all numeric columns (only for base columns, not derived ones)
    for metric_info in FORECAST_METRICS.values():
        if "column" in metric_info:  # Only process base columns
            col = metric_info["column"]
            if col in df.columns:
                df[col] = df[col].apply(to_numeric)
    
    # Calculate derived metrics
    df = calculate_derived_metrics(df)
    
    return df


def calculate_derived_metrics(df):
    """Calculate derived efficiency metrics from existing columns"""
    df_calc = df.copy()
    
    # First, create synthetic benchmark score if it doesn't exist
    df_calc = create_synthetic_benchmark_score(df_calc)
    
    # Calculate formula-based metrics (excluding special ones that need custom logic)
    for metric_name, metric_info in FORECAST_METRICS.items():
        if metric_name in ["Benchmark Growth Elasticity", "Cognitive Efficiency Index"]:
            continue  # Handle these specially
            
        if "formula" in metric_info and isinstance(metric_info["formula"], list):
            col1, col2 = metric_info["formula"]
            operation = metric_info["operation"]
            
            if col1 in df_calc.columns and col2 in df_calc.columns:
                if operation == "divide":
                    # Avoid division by zero
                    mask = (df_calc[col2] != 0) & df_calc[col2].notna() & df_calc[col1].notna()
                    df_calc[metric_name] = np.nan
                    df_calc.loc[mask, metric_name] = df_calc.loc[mask, col1] / df_calc.loc[mask, col2]
                elif operation == "multiply":
                    mask = df_calc[col1].notna() & df_calc[col2].notna()
                    df_calc[metric_name] = np.nan
                    df_calc.loc[mask, metric_name] = df_calc.loc[mask, col1] * df_calc.loc[mask, col2]
    
    # Calculate special metrics with custom logic
    df_calc = calculate_benchmark_growth_elasticity(df_calc)
    df_calc = calculate_cognitive_efficiency_index(df_calc)
    
    # Calculate AGI Timeline Estimator
    #df_calc = calculate_agi_timeline_estimator(df_calc)
    
    # Calculate Human-Level Performance Predictor
    #df_calc = calculate_human_level_predictor(df_calc)
    
    return df_calc

def create_synthetic_benchmark_score(df):
    """Create synthetic benchmark score based on compute and parameters"""
    df_calc = df.copy()
    
    # Create a synthetic benchmark score if it doesn't exist
    if "Benchmark Score" not in df_calc.columns:
        # Heuristic: Performance scales with log(compute) and log(parameters)
        # This is a simplified model based on scaling laws
        
        compute_col = "Training compute (FLOP)"
        param_col = "Parameters"
        
        # Initialize benchmark score
        df_calc["Benchmark Score"] = np.nan
        
        # Calculate for rows with both compute and parameters
        mask = df_calc[compute_col].notna() & df_calc[param_col].notna()
        
        if mask.sum() > 0:
            # Normalize to log scale
            log_compute = np.log10(df_calc.loc[mask, compute_col].clip(lower=1))
            log_params = np.log10(df_calc.loc[mask, param_col].clip(lower=1))
            
            # Synthetic benchmark: weighted combination of compute and parameters
            # Scale to 0-100 range (like typical benchmark scores)
            # This follows empirical scaling laws: performance ∝ compute^α * params^β
            alpha, beta = 0.3, 0.7  # Typical scaling law exponents
            
            raw_score = alpha * log_compute + beta * log_params
            
            # Normalize to 0-100 scale based on data range
            min_score = raw_score.min()
            max_score = raw_score.max()
            
            if max_score > min_score:
                normalized_score = 20 + 75 * (raw_score - min_score) / (max_score - min_score)
                df_calc.loc[mask, "Benchmark Score"] = normalized_score
            else:
                df_calc.loc[mask, "Benchmark Score"] = 50  # Default mid-range score
    
    return df_calc

def calculate_benchmark_growth_elasticity(df):
    """Calculate Benchmark Growth Elasticity: ΔScore / Δlog(Compute)"""
    df_calc = df.copy()
    df_calc["Benchmark Growth Elasticity"] = np.nan
    
    # Sort by date to calculate temporal differences
    df_sorted = df_calc.sort_values(DATE_COL)
    
    compute_col = "Training compute (FLOP)"
    score_col = "Benchmark Score"
    
    # Calculate elasticity for each model relative to previous models
    for i in range(1, len(df_sorted)):
        current_idx = df_sorted.index[i]
        
        # Look at recent history (last 10 models or 2 years)
        lookback_window = min(10, i)
        history_start = max(0, i - lookback_window)
        
        # Get historical data
        hist_data = df_sorted.iloc[history_start:i]
        current_data = df_sorted.iloc[i]
        
        # Filter for valid data
        valid_hist = hist_data[
            hist_data[compute_col].notna() & 
            hist_data[score_col].notna() &
            (hist_data[compute_col] > 0)
        ]
        
        if len(valid_hist) >= 2 and pd.notna(current_data[compute_col]) and pd.notna(current_data[score_col]):
            # Calculate elasticity using linear regression on log-scale
            log_compute_hist = np.log10(valid_hist[compute_col])
            score_hist = valid_hist[score_col]
            
            current_log_compute = np.log10(current_data[compute_col])
            current_score = current_data[score_col]
            
            # Add current point to the regression
            all_log_compute = np.append(log_compute_hist.values, current_log_compute)
            all_scores = np.append(score_hist.values, current_score)
            
            if len(all_log_compute) >= 3:  # Need at least 3 points for meaningful regression
                try:
                    # Fit linear regression: score = elasticity * log(compute) + intercept
                    reg = LinearRegression().fit(all_log_compute.reshape(-1, 1), all_scores)
                    elasticity = reg.coef_[0]  # This is ΔScore / Δlog(Compute)
                    
                    # Store elasticity (clip extreme values)
                    df_calc.loc[current_idx, "Benchmark Growth Elasticity"] = np.clip(elasticity, -10, 10)
                    
                except Exception:
                    # Fallback: simple difference calculation
                    if len(valid_hist) > 0:
                        recent_compute = valid_hist[compute_col].iloc[-1]
                        recent_score = valid_hist[score_col].iloc[-1]
                        
                        delta_log_compute = current_log_compute - np.log10(recent_compute)
                        delta_score = current_score - recent_score
                        
                        if abs(delta_log_compute) > 1e-6:  # Avoid division by very small numbers
                            elasticity = delta_score / delta_log_compute
                            df_calc.loc[current_idx, "Benchmark Growth Elasticity"] = np.clip(elasticity, -10, 10)
    
    return df_calc

def calculate_cognitive_efficiency_index(df):
    df = df.copy()
    CEI_COL = "Cognitive Efficiency Index"
    df[CEI_COL] = np.nan

    compute_col = "Training compute (FLOP)"
    data_col    = "Training dataset size (gradients)"
    param_col   = "Parameters"

    m = df[compute_col].notna() & df[data_col].notna() & df[param_col].notna()
    if m.sum() == 0:
        return df

    # --- References / targets ---
    # Chinchilla: ~20 tokens per parameter
    TOKENS_PER_PARAM_OPT = 20.0
    # Empirical compute-per-param “reasonable” band (set from robust stats)
    cpp = (df.loc[m, compute_col] / df.loc[m, param_col]).clip(lower=1)
    cpp_ref = np.exp(np.nanmedian(np.log(cpp)))  # geometric median

    # --- Efficiency components (bounded, monotonic) ---
    eps = 1e-12

    # 1) Parameter-training efficiency: lower compute per param is better
    #    (cpp_ref / cpp)^α clipped to [0.1, 10] before normalization
    alpha = 0.5
    param_eff = np.clip((cpp_ref / (cpp + eps))**alpha, 0.1, 10.0)

    # 2) Data efficiency via Chinchilla ratio: closer to 20 is better
    ratio = (df.loc[m, data_col] / (df.loc[m, param_col] + eps)).clip(lower=eps)
    beta = 1.0
    data_eff = 1.0 / (1.0 + np.abs(np.log10((ratio + eps) / TOKENS_PER_PARAM_OPT))**beta)
    # data_eff in (0,1]; make it comparable scale
    data_eff = 0.1 + 0.9 * data_eff  # maps to [0.1,1.0]

    # 3) Size penalty for very large models (diminishing returns)
    logP = np.log10(df.loc[m, param_col].clip(lower=1))
    size_pen = np.exp(-0.20 * np.maximum(0.0, logP - 9.0))  # gentle from 1B+
    size_pen = np.clip(size_pen, 0.2, 1.0)

    # --- Combine & normalize to 0–10 for readability ---
    raw_cei = param_eff * data_eff * size_pen
    # Robust normalization to 0–10
    lo, hi = np.nanpercentile(raw_cei, [5, 95])
    denom = max(hi - lo, 1e-6)
    cei_0_10 = np.clip((raw_cei - lo) / denom, 0, 1) * 10.0

    df.loc[m, CEI_COL] = cei_0_10
    return df


# Data loading
default_path = "data/ai_models/all_ai_models.csv"

try:
    df = load_csv(default_path)
    print(df.shape)
    # Create more realistic training dataset sizes with variation
    # Base on Chinchilla scaling but add realistic variation based on model era and type
    if "Training dataset size (gradients)" not in df.columns or df["Training dataset size (gradients)"].isna().all():
        # Base Chinchilla ratio: ~20 tokens per parameter
        base_ratio = 20
        
        # Add variation based on publication year (newer models tend to use more data)
        df['year'] = df[DATE_COL].dt.year
        year_factor = np.clip((df['year'] - 2017) * 0.1 + 1.0, 0.5, 3.0)  # 1.0x to 3.0x scaling
        
        # Add variation based on model size (larger models often use proportionally more data)
        if "Parameters" in df.columns:
            param_factor = np.log10(df["Parameters"].clip(lower=1e6)) / 10.0  # Slight scaling with size
            param_factor = np.clip(param_factor, 0.8, 1.5)
        else:
            param_factor = 1.0
            
        # Add some random variation to simulate different training strategies
        np.random.seed(42)  # For reproducibility
        random_factor = np.random.normal(1.0, 0.2, len(df))  # ±20% variation
        random_factor = np.clip(random_factor, 0.5, 2.0)
        
        # Calculate final dataset size
        df["Training dataset size (gradients)"] = (
            df["Parameters"] * base_ratio * year_factor * param_factor * random_factor
        ).fillna(df["Parameters"] * base_ratio)  # Fallback to simple ratio
    if df.empty:
        st.error("The dataset is empty. Please check your data file.")
        st.stop()
except FileNotFoundError:
    st.error(f"Data file not found at {default_path}. Please ensure the file exists.")
    st.stop()
except Exception as e:
    st.error(f"Error loading data: {str(e)}")
    st.stop()


# Sidebar: Metric selection
st.sidebar.header("🎯 Forecast Settings")
selected_metric = st.sidebar.selectbox(
    "Select metric to forecast:",
    options=list(FORECAST_METRICS.keys()),
    index=0
)
# Add historical window control
st.sidebar.header("📅 Historical Window")
era_options = {
    "Transformer Era (2017+)": "2017-01-01",
    "Deep Learning Era (2012+)": "2012-01-01", 
    "Modern AI Era (2010+)": "2010-01-01",
    "All Historical Data": "1950-01-01"
}
selected_era = st.sidebar.selectbox(
    "Training data period:",
    options=list(era_options.keys()),
    index=0,  # Default to Transformer Era
    help="Choose the historical period for training the forecast model"
)
start_date = era_options[selected_era]


metric_info = FORECAST_METRICS[selected_metric]
# Handle both base columns, derived metrics, and special computed metrics
if "column" in metric_info:
    target_col = metric_info["column"]
elif "formula" in metric_info:
    target_col = selected_metric  # For derived metrics, use the metric name as column
else:
    st.error(f"Invalid metric configuration for '{selected_metric}'")
    st.stop()

# Check if selected column exists and has data
if target_col not in df.columns:
    st.error(f"Column '{target_col}' not found in dataset.")
    st.stop()

# Show metric insight if available
if "insight" in metric_info:
    st.sidebar.info(f"💡 **Insight**: {metric_info['insight']}")

# Filter data by selected era
df_filtered = df[df[DATE_COL] >= start_date].copy()

st.sidebar.info(f"📊 Using data from **{start_date}** onwards\n\n"
                f"Models in period: **{len(df_filtered):,}**\n\n"
                f"Models with {selected_metric}: **{df_filtered[target_col].notna().sum():,}**")

# Create time series for selected metric (filtered by era)
ts = (
    df_filtered.set_index(DATE_COL)[target_col]
      .dropna()
      .resample("MS")
      .median()
      .interpolate(limit_direction="both")
)

if ts.empty or len(ts) < 12:
    st.error(f"Not enough data for {selected_metric} since {start_date}. Need at least 12 monthly points.\n\n"
             f"Try selecting an earlier era or 'All Historical Data'.")
    st.stop()

# Show data quality info
data_quality_col1, data_quality_col2 = st.columns(2)
with data_quality_col1:
    st.info(f"📈 **{len(ts)} months** of data since {start_date}")
with data_quality_col2:
    st.info(f"🎯 **{selected_era}** selected")

# Forecast parameters
horizon = st.sidebar.slider("Prediction length (months)", min_value=6, max_value=36, value=12, step=6)
use_log = st.sidebar.checkbox("Use log scale", value=metric_info.get("log_scale", False))
model_name = st.sidebar.selectbox(
    "Chronos model",
    ["amazon/chronos-bolt-tiny", "amazon/chronos-bolt-mini", "amazon/chronos-bolt-small", "amazon/chronos-bolt-base"],
    index=2
)
device = st.sidebar.selectbox("Device", ["cpu", "cuda", "mps"], index=0)

# Prepare series
series = ts.values.astype(np.float32)
if use_log:
    series = np.log10(np.clip(series, a_min=1.0, a_max=None))

st.info(f"Forecasting **{metric_info['title']}** using **{model_name}** | "
        f"Training period: **{start_date}** to **{ts.index[-1].strftime('%Y-%m')}** | "
        f"History: **{len(series)} months** | Horizon: **{horizon} months**")
# Load model
@st.cache_resource
def load_pipeline(model_name, device):
    try:
        pipe = BaseChronosPipeline.from_pretrained(
            model_name,
            device_map=device,
            torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
        )
        return pipe
    except Exception as e:
        st.error(f"Failed to load model: {str(e)}")
        return None

pipe = load_pipeline(model_name, device)
if pipe is None:
    st.stop()

# Make prediction
try:
    context = torch.tensor(series).unsqueeze(0)
    with torch.inference_mode():
        fc = pipe.predict(context, prediction_length=horizon)
    
    # Process forecast
    fc = fc.detach().cpu().numpy()
    if fc.ndim == 3:
        yhat = fc[0, fc.shape[1] // 2, :]  # Take median quantile
    else:
        yhat = fc[0]
    
    # Inverse transform
    if use_log:
        hist_vals = (10 ** series)
        yhat_vals = (10 ** yhat)
    else:
        hist_vals = series
        yhat_vals = yhat
        
except Exception as e:
    st.error(f"Prediction failed: {str(e)}")
    st.stop()

# Create timeline
hist_index = ts.index
future_index = pd.date_range(hist_index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")

# Main forecast plot
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader(f"📈 {metric_info['title']} Forecast")
    
    hist_df = pd.DataFrame({"date": hist_index, "value": hist_vals, "segment": "Historical"})
    pred_df = pd.DataFrame({"date": future_index, "value": yhat_vals, "segment": "Forecast"})
    plot_df = pd.concat([hist_df, pred_df], ignore_index=True)
    
    fig = px.line(plot_df, x="date", y="value", color="segment", 
                  markers=True, color_discrete_map={"Historical": metric_info["color"], "Forecast": "red"})
    
    if use_log:
        fig.update_layout(yaxis_type="log")
    
    fig.update_layout(
        yaxis_title=f"{metric_info['title']} ({metric_info['unit']})",
        xaxis_title="Date",
        height=400,
        legend_title=""
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("📊 Forecast Summary")
    
    current_val = hist_vals[-1]
    future_val = yhat_vals[-1]
    growth_rate = ((future_val / current_val) ** (1/horizon) - 1) * 100
    
    st.metric(
        label=f"Current {metric_info['title']}", 
        value=f"{current_val:.2e}" if current_val > 1e6 else f"{current_val:,.0f}"
    )
    st.metric(
        label=f"Predicted ({horizon}m)", 
        value=f"{future_val:.2e}" if future_val > 1e6 else f"{future_val:,.0f}",
        delta=f"{growth_rate:.1f}% monthly growth"
    )
    
    # # Show forecast table
    # st.subheader("🔮 Forecast Data")
    # forecast_table = pd.DataFrame({
    #     "Date": future_index,
    #     metric_info['title']: yhat_vals
    # })
    # st.dataframe(forecast_table.head(6), use_container_width=True)

# =========================
# 🧠 AGI Milestone Tracker
# =========================
st.header("🧠 AGI Milestone Tracker")

# ---- 1) Build series for API / CEI / Elasticity (monthly) ----
def ts_from(df, col):
    if col not in df.columns: 
        return pd.Series(dtype=float)
    return (df.set_index(DATE_COL)[col]
              .dropna()
              .resample("MS")
              .median()
              .interpolate(limit_direction="both"))

# API = Score × Compute (normalized); if Score missing, your synthetic is created already
api_raw = None
if "Benchmark Score" in df_filtered.columns and "Training compute (FLOP)" in df_filtered.columns:
    tmp = df_filtered.copy()
    mask = tmp["Benchmark Score"].notna() & tmp["Training compute (FLOP)"].notna()
    tmp.loc[mask, "AGI Proximity Index (raw)"] = (
        tmp.loc[mask, "Benchmark Score"].astype(float) * tmp.loc[mask, "Training compute (FLOP)"].astype(float)
    )
    api_raw = ts_from(tmp, "AGI Proximity Index (raw)")

cei_ts = ts_from(df_filtered, "Cognitive Efficiency Index")
elasticity_ts = ts_from(df_filtered, "Benchmark Growth Elasticity")

# ---- 2) Normalize API and CEI to intuitive 0-100 scales for display ----
# API normalization target ~ AGI compute band; you can tweak the denominator
API_TARGET = 1e26  # FLOPs scale anchor
def normalize_api(series):
    if series is None or series.empty:
        return series
    # scale by target FLOPs and clip
    norm = (series / API_TARGET).clip(lower=0)
    # bring score component to 0-1 by dividing by 100 (since score ~20..95 in your synth)
    # the series already contains score*compute, so divide by 100 to roughly bound in [0..1] when compute ≈ target
    norm = norm / 100.0
    return (norm * 100).clip(upper=200)  # cap at 200 for outliers

def normalize_cei(series):
    if series is None or series.empty:
        return series
    
    # Check if there's meaningful variation in the data
    std_dev = np.nanstd(series.values)
    med = np.nanmedian(series.values)
    
    if med <= 0 or np.isnan(med) or std_dev == 0:
        return series
    
    # Check coefficient of variation to decide normalization approach
    coefficient_of_variation = std_dev / med
    
    if coefficient_of_variation < 0.01:  # Less than 1% variation - likely constant values
        # Return the raw values scaled to a reasonable range
        return series / 1e9  # Scale down from any large scaling factors
    elif coefficient_of_variation > 0.1:  # More than 10% variation - use raw values
        # Don't normalize when there's already good variation
        # Just ensure reasonable scale (10-500 range is good for CEI)
        return series
    else:
        # Moderate variation - light normalization to center around 100
        return (series / med) * 100

api_norm = normalize_api(api_raw) if api_raw is not None else pd.Series(dtype=float)
cei_norm = normalize_cei(cei_ts)

# ---- 3) KPI tiles (latest values) ----
kpi1, kpi2, kpi3 = st.columns(3)
with kpi1:
    if not api_norm.empty:
        st.metric("AGI Proximity Index (norm.)", f"{api_norm.iloc[-1]:.1f}",
                  help="Score×Compute normalized to a brain-scale anchor (100 ≈ target band)")
    else:
        st.info("API not available (need Benchmark Score & Compute).")

with kpi2:
    if not cei_norm.empty:
        st.metric("Cognitive Efficiency (norm.)", f"{cei_norm.iloc[-1]:.1f}",
                  help="CEI normalized to historical median (100 = median)")
    else:
        st.info("CEI not available (need Score, Data, Compute).")

with kpi3:
    if not elasticity_ts.empty:
        st.metric("Benchmark Elasticity", f"{elasticity_ts.iloc[-1]:.2f}",
                  help="ΔScore / Δlog(Compute). >0.5 = acceleration zone")
    else:
        st.info("Elasticity not available.")

# ---- 4) Milestone bands & months-to-threshold estimators ----
def months_to_threshold(curr, target, monthly_growth_pct):
    if curr <= 0 or target <= 0 or monthly_growth_pct <= 0:
        return np.inf
    if curr >= target:
        return 0.0
    r = monthly_growth_pct / 100.0
    return max(0.0, np.log(target / curr) / np.log(1 + r))

def last_monthly_growth(series):
    if series is None or len(series) < 2:
        return 0.0
    # compute CAGR over last 12 points (or full length if shorter)
    n = min(12, len(series) - 1)
    if n <= 0: 
        return 0.0
    g = series.iloc[-1] / series.iloc[-(n+1)]
    return (g ** (1/n) - 1) * 100

api_growth = last_monthly_growth(api_raw) if api_raw is not None and not api_raw.empty else 0.0
cei_growth = last_monthly_growth(cei_ts) if not cei_ts.empty else 0.0

# Targets for tracker:
API_TRACK_TARGET = API_TARGET * 100.0  # include score ~100×
CEI_TARGET_MULT = 1.25                 # +25% over median as “smarter-than-scaling” signal

api_curr = api_raw.iloc[-1] if api_raw is not None and not api_raw.empty else np.nan
cei_curr = cei_ts.iloc[-1] if not cei_ts.empty else np.nan
cei_target = np.nan if np.isnan(cei_curr) else (np.nanmedian(cei_ts.values) * CEI_TARGET_MULT)

est_api_months = months_to_threshold(api_curr, API_TRACK_TARGET, api_growth) if not np.isnan(api_curr) else np.inf
est_cei_months = months_to_threshold(cei_curr, cei_target, cei_growth) if (not np.isnan(cei_curr) and not np.isnan(cei_target)) else np.inf

info1, info2 = st.columns(2)
with info1:
    st.caption("**API Timeline (to AGI band)**")
    st.write(f"Estimated months to API target: **{('∞' if np.isinf(est_api_months) else f'{est_api_months:.0f}')}**")
with info2:
    st.caption("**CEI Timeline (efficiency uplift)**")
    st.write(f"Estimated months to CEI +25%: **{('∞' if np.isinf(est_cei_months) else f'{est_cei_months:.0f}')}**")

# ---- 5) Visualizations (Plotly) ----
viz1, viz2 = st.columns(2)

with viz1:
    st.subheader("📈 API vs Milestone Bands")
    if api_raw is not None and not api_raw.empty:
        api_df = api_raw.reset_index()
        api_df.columns = [DATE_COL, "AGI Proximity Index (raw)"]
        fig_api = px.line(api_df, x=DATE_COL, y="AGI Proximity Index (raw)", title="AGI Proximity Index (raw)")
        # Add milestone horizontal lines (compute × 100 score factor)
        for name, m in CAPABILITY_MILESTONES.items():
            y = m["compute"] * 100.0
            fig_api.add_hline(y=y, line_dash="dot", annotation_text=name, annotation_position="right")
        fig_api.update_yaxes(type="log", title="Score × Compute")
        fig_api.update_xaxes(title="Date")
        st.plotly_chart(fig_api, use_container_width=True)
    else:
        st.info("Not enough data to plot API.")

with viz2:
    st.subheader("🧠 CEI & Elasticity Timeline")
    have_cei = not cei_ts.empty
    have_el  = not elasticity_ts.empty
    if have_cei or have_el:
        fig_dual = make_subplots(specs=[[{"secondary_y": True}]])
        if have_cei:
            fig_dual.add_trace(
                go.Scatter(x=cei_ts.index, y=cei_norm if not cei_norm.empty else cei_ts,
                           mode="lines", name="CEI (norm)"), secondary_y=False)
        if have_el:
            fig_dual.add_trace(
                go.Scatter(x=elasticity_ts.index, y=elasticity_ts,
                           mode="lines", name="Elasticity"), secondary_y=True)
            # Acceleration band
            fig_dual.add_hline(y=0.5, line_dash="dash", line_color="red",
                               annotation_text="Acceleration > 0.5", annotation_position="top left",
                               secondary_y=True)
        fig_dual.update_yaxes(title_text="CEI (norm=100)", secondary_y=False)
        fig_dual.update_yaxes(title_text="Elasticity (ΔScore/Δlog Compute)", secondary_y=True)
        fig_dual.update_layout(height=400, title_text="Cognitive Efficiency & Elasticity")
        st.plotly_chart(fig_dual, use_container_width=True)
    else:
        st.info("Not enough data to plot CEI/Elasticity.")

# ---- 6) Quick milestone table using current values ----
st.subheader("🏁 Capability Milestone Proximity")
if "Training compute (FLOP)" in df_filtered.columns and "Parameters" in df_filtered.columns:
    current_compute = df_filtered["Training compute (FLOP)"].dropna().max()
    current_params  = df_filtered["Parameters"].dropna().max()
    rows = []
    for name, m in CAPABILITY_MILESTONES.items():
        c_prog = None if pd.isna(current_compute) else 100 * min(1.0, current_compute / m["compute"])
        p_prog = None if pd.isna(current_params)  else 100 * min(1.0, current_params  / m["parameters"])
        rows.append({
            "Milestone": name,
            "Compute Progress (%)": "-" if c_prog is None else f"{c_prog:.1f}",
            "Parameter Progress (%)": "-" if p_prog is None else f"{p_prog:.1f}",
            "Reached?": "Yes" if (c_prog is not None and p_prog is not None and c_prog >= 100 and p_prog >= 100) else "No"
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
else:
    st.info("Missing compute/parameter columns for milestone table.")

