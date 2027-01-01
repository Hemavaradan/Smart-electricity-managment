"""
===============================================================================
Smart Electricity Consumption & Monthly Budget Predictor (Single-File Web App)
Project Code : BBI-ML-01
Team Members : Hemavaradan V, Kamalesh M, Harish P, Harish M

HOW TO RUN IN VS CODE:
    py -m pip install numpy pandas scikit-learn matplotlib joblib streamlit
    py -m streamlit run smart_electricity_app.py

DATA PROVENANCE NOTE:
    Uses a synthetic starter dataset (5,000 hourly rows) unless you upload
    your own timestamped CSV in the sidebar. Synthetic results demonstrate
    the ML workflow and are not real utility meter measurements.
===============================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score

# Executive Oxford Navy & Antique Brass chart palette
NAVY = "#122B4E"
BRASS = "#9A7426"
FOREST = "#1D5B47"
CRIMSON = "#7F1D1D"
GRID = "#E2E8F0"

TARGET = "energy_kwh"
FEATURES = [
    "temperature", "occupants", "active_appliance_count",
    "hour", "day_of_week", "is_weekend", "sin_hour", "cos_hour",
    "lag_1h", "lag_24h", "lag_168h", "roll_mean_24h", "roll_std_24h",
]
CSV_PATH = Path("01_electricity_consumption.csv")

st.set_page_config(
    page_title="Smart Electricity Budget Predictor",
    page_icon="⚡",
    layout="wide",
)


# ---------------------------------------------------------------------------
# 1. Deterministic Synthetic Starter Dataset Generator
# ---------------------------------------------------------------------------
@st.cache_data
def generate_synthetic_df(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01 00:00:00", periods=n_rows, freq="h")
    hours = timestamps.hour.values
    dow = timestamps.dayofweek.values
    day_idx = np.arange(n_rows) / 24.0

    temperature = (
        27.5
        + 4.2 * np.sin(2 * np.pi * (day_idx - 25) / 365.0)
        + 3.6 * np.sin(2 * np.pi * (hours - 9) / 24.0)
        + rng.normal(0, 1.1, n_rows)
    )
    temperature = np.clip(np.round(temperature, 1), 16.0, 44.0)

    is_weekend = (dow >= 5).astype(int)
    occupants = np.where(
        (hours >= 8) & (hours <= 17) & (is_weekend == 0),
        rng.integers(1, 3, n_rows),
        rng.integers(2, 6, n_rows),
    )

    peak_factor = np.exp(-0.5 * ((hours - 19.5) / 3.2) ** 2)
    morning_factor = 0.55 * np.exp(-0.5 * ((hours - 8.0) / 2.2) ** 2)
    appliances = np.clip(
        np.round(1.5 + 4.8 * peak_factor + 2.5 * morning_factor + 0.5 * occupants + rng.normal(0, 0.7, n_rows)),
        1, 12,
    ).astype(int)

    cooling_load = np.maximum(0.0, temperature - 25.0) * 0.17
    energy_kwh = (
        0.55
        + 0.34 * appliances
        + 0.18 * occupants
        + cooling_load
        + 0.45 * peak_factor
        + 0.15 * is_weekend
        + rng.normal(0, 0.24, n_rows)
    )
    spike_idx = rng.choice(n_rows, size=max(12, n_rows // 140), replace=False)
    energy_kwh[spike_idx] += rng.uniform(1.5, 3.0, size=len(spike_idx))
    energy_kwh = np.clip(np.round(energy_kwh, 3), 0.25, None)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "temperature": temperature,
        "occupants": occupants.astype(float),
        "active_appliance_count": appliances.astype(float),
        "hour": hours,
        "day_of_week": dow,
        "energy_kwh": energy_kwh,
    })

    # Inject mild missing cells & duplicate timestamps so cleaning code runs visibly
    for col in ["temperature", "occupants", "active_appliance_count", TARGET]:
        miss = rng.choice(n_rows, size=12, replace=False)
        df.loc[miss, col] = np.nan
    dups = df.sample(n=8, random_state=seed)
    return pd.concat([df, dups], ignore_index=True)


# ---------------------------------------------------------------------------
# 2. Leakage-Safe Cleaning, Feature Engineering & Model Training
# ---------------------------------------------------------------------------
def evaluate(y_true, y_pred) -> dict:
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "R²": round(float(r2_score(y_true, y_pred)), 4),
    }


@st.cache_resource
def run_ml_pipeline(raw_bytes: bytes | None):
    if raw_bytes is not None:
        from io import BytesIO
        raw = pd.read_csv(BytesIO(raw_bytes))
        source_label = "Uploaded CSV Dataset"
    elif CSV_PATH.exists():
        raw = pd.read_csv(CSV_PATH)
        source_label = f"Local File: {CSV_PATH.name}"
    else:
        raw = generate_synthetic_df()
        source_label = "Synthetic Starter Dataset (5,000 hourly rows)"

    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    raw_count = len(raw)
    missing_before = int(raw[["temperature", "occupants", "active_appliance_count", TARGET]].isna().sum().sum())

    df = raw.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    dup_removed = raw_count - len(df)

    # Fit medians strictly on the initial 70% chronological window
    cutoff = int(len(df) * 0.70)
    for col in ["temperature", "occupants", "active_appliance_count"]:
        df[col] = df[col].fillna(df.loc[:cutoff, col].median())
    df[TARGET] = df[TARGET].ffill().fillna(df.loc[:cutoff, TARGET].median())

    # Cyclic time features
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24.0)

    # Strictly backward-only lags & shifted rolling stats (no future leakage!)
    df["lag_1h"] = df[TARGET].shift(1)
    df["lag_24h"] = df[TARGET].shift(24)
    df["lag_168h"] = df[TARGET].shift(168)
    shifted = df[TARGET].shift(1)
    df["roll_mean_24h"] = shifted.rolling(24).mean()
    df["roll_std_24h"] = shifted.rolling(24).std()

    clean = df.dropna().reset_index(drop=True)

    # Chronological 70 / 15 / 15 split
    n = len(clean)
    tr_end, va_end = int(n * 0.70), int(n * 0.85)
    train_df, val_df, test_df = clean.iloc[:tr_end], clean.iloc[tr_end:va_end], clean.iloc[va_end:]

    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_val, y_val = val_df[FEATURES], val_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]

    candidates = {
        "Linear Regression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=10, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_leaf=5, random_state=42),
        "KNN Regressor": Pipeline([("scaler", StandardScaler()), ("model", KNeighborsRegressor(n_neighbors=9, weights="distance"))]),
    }

    rows_metrics = []
    trained = {}
    best_name, best_val_rmse = None, float("inf")

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        trained[name] = model
        va_m = evaluate(y_val, model.predict(X_val))
        te_m = evaluate(y_test, model.predict(X_test))
        rows_metrics.append({
            "Model": name,
            "Val RMSE": va_m["RMSE"],
            "Test MAE": te_m["MAE"],
            "Test RMSE": te_m["RMSE"],
            "Test R²": te_m["R²"],
        })
        if va_m["RMSE"] < best_val_rmse:
            best_val_rmse = va_m["RMSE"]
            best_name = name

    metrics_df = pd.DataFrame(rows_metrics)
    best_model = trained[best_name]

    # +2 sigma validation residual threshold
    val_res = y_val.values - best_model.predict(X_val)
    threshold = float(val_res.mean() + 2.0 * val_res.std())
    test_preds = best_model.predict(X_test)
    test_res = y_test.values - test_preds
    flagged = test_df.copy()
    flagged["predicted_kwh"] = np.round(test_preds, 3)
    flagged["residual_kwh"] = np.round(test_res, 3)
    anomalies = flagged[flagged["residual_kwh"] > threshold]

    # K-Means daily load profiling (k=3)
    pivot = clean.pivot_table(index=clean["timestamp"].dt.date, columns="hour", values=TARGET).dropna()
    km = KMeans(n_clusters=3, n_init=10, random_state=42)
    labels = km.fit_predict(pivot.values)
    sil = float(silhouette_score(pivot.values, labels)) if len(pivot) > 3 else 0.0
    cluster_summary = pd.DataFrame({
        "cluster": labels,
        "daily_kwh": pivot.sum(axis=1).values,
    }).groupby("cluster").agg(days=("daily_kwh", "count"), avg_daily_kwh=("daily_kwh", "mean")).round(2)

    # Daily aggregation for Monthly Budget Planner
    daily = clean.groupby(clean["timestamp"].dt.date).agg(
        total_kwh=(TARGET, "sum"),
        avg_temp=("temperature", "mean"),
        is_weekend=("is_weekend", "max"),
    ).reset_index()
    daily.rename(columns={"timestamp": "date"}, inplace=True)
    daily["date"] = pd.to_datetime(daily["date"])
    daily["month_key"] = daily["date"].dt.strftime("%Y-%m")

    audit = {
        "Source": source_label,
        "Raw Rows": raw_count,
        "Duplicates Removed": dup_removed,
        "Missing Cells Imputed": missing_before,
        "Modeling Rows (post 168h lags)": len(clean),
        "Split (Train / Val / Test)": f"{len(train_df)} / {len(val_df)} / {len(test_df)}",
    }

    return {
        "clean": clean,
        "daily": daily,
        "test_df": test_df,
        "test_preds": test_preds,
        "metrics_df": metrics_df,
        "trained": trained,
        "best_name": best_name,
        "threshold": threshold,
        "anomalies": anomalies,
        "silhouette": sil,
        "cluster_summary": cluster_summary,
        "audit": audit,
    }


# ---------------------------------------------------------------------------
# 3. Session State for User's Actual Daily Meter Readings
# ---------------------------------------------------------------------------
if "meter_overrides" not in st.session_state:
    st.session_state["meter_overrides"] = {}  # {month_key: {day_num: kwh}}

# ---------------------------------------------------------------------------
# 4. Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"<h2 style='color:{NAVY}; margin-bottom:0;'>⚡ Electricity Controls</h2>", unsafe_allow_html=True)
    st.caption("Smart Electricity Prediction · BBI-ML-01")
    st.divider()

    uploaded = st.file_uploader("Upload Energy CSV (optional)", type=["csv"])
    raw_bytes = uploaded.getvalue() if uploaded is not None else None
    res = run_ml_pipeline(raw_bytes)

    model_choice = st.selectbox(
        "Active ML Model",
        options=list(res["trained"].keys()),
        index=list(res["trained"].keys()).index(res["best_name"]),
    )
    active_model = res["trained"][model_choice]

    st.divider()
    st.subheader("Monthly Budget Settings")
    monthly_budget = st.number_input("Monthly Budget (₹)", min_value=500, max_value=200000, value=12000, step=250)
    rate_per_kwh = st.number_input("Tariff Rate (₹ / kWh)", min_value=1.0, max_value=30.0, value=6.5, step=0.25)

    months = res["daily"].groupby("month_key").size()
    valid_months = months[months >= 10].index.tolist() or [res["daily"]["month_key"].iloc[-1]]
    default_month_idx = max(0, len(valid_months) - 2)
    selected_month = st.selectbox("Recorded Month", options=valid_months, index=default_month_idx)

    y_sel, m_sel = map(int, selected_month.split("-"))
    days_in_month = int(pd.Period(f"{y_sel}-{m_sel:02d}").days_in_month)
    recorded_days = st.slider("Days Recorded So Far", min_value=1, max_value=days_in_month - 1, value=min(15, days_in_month - 1))
    reduction_pct = st.slider("What-If Usage Reduction (%)", min_value=0, max_value=40, value=0, step=5)

    st.divider()
    st.subheader("Add Your Own Meter Reading")
    with st.form("add_reading"):
        in_day = st.number_input("Day of Month", min_value=1, max_value=days_in_month, value=min(16, days_in_month))
        in_kwh = st.number_input("Actual kWh Used", min_value=0.0, max_value=500.0, value=58.5, step=0.5)
        submitted = st.form_submit_button("Save Daily Reading", use_container_width=True)
        if submitted:
            st.session_state["meter_overrides"].setdefault(selected_month, {})[int(in_day)] = float(in_kwh)
            st.success(f"Saved Day {int(in_day)} = {in_kwh:.1f} kWh")

    if st.session_state["meter_overrides"].get(selected_month):
        if st.button("Clear My Readings", use_container_width=True):
            st.session_state["meter_overrides"][selected_month] = {}
            st.rerun()


# ---------------------------------------------------------------------------
# 5. Header Banner
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div style="background:{NAVY}; color:white; padding:22px 26px; border-radius:6px; border-bottom:3px solid {BRASS}; margin-bottom:18px;">
        <div style="font-size:12px; color:#DFCDA0; letter-spacing:0.06em; text-transform:uppercase;">
            Smart Electricity Consumption Prediction · Active Model: {model_choice}
        </div>
        <div style="font-size:28px; font-weight:700; margin-top:4px;">
            Monthly Electricity Budget Predictor
        </div>
        <div style="font-size:13px; color:#E2E8F0; margin-top:4px;">
            Track actual recorded consumption against your monthly budget and forecast your end-of-month bill live.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(f"Data source: {res['audit']['Source']} · Synthetic starter records are for demonstration only, not live utility meter data.")


# ---------------------------------------------------------------------------
# 6. Compute Day-by-Day Budget Projection (Actual + ML Predicted Remaining)
# ---------------------------------------------------------------------------
daily_all = res["daily"]
weekday_avg = float(daily_all.loc[daily_all["is_weekend"] == 0, "total_kwh"].mean())
weekend_avg = float(daily_all.loc[daily_all["is_weekend"] == 1, "total_kwh"].mean())
month_df = daily_all[daily_all["month_key"] == selected_month].copy()
by_day = {int(r["date"].day): r for _, r in month_df.iterrows()}
overrides = st.session_state["meter_overrides"].get(selected_month, {})

# Trend adjustment from actual recorded days
rec_sum, base_sum = 0.0, 0.0
for d in range(1, recorded_days + 1):
    row = by_day.get(d)
    is_wk = bool(row["is_weekend"]) if row is not None else (pd.Timestamp(y_sel, m_sel, d).dayofweek >= 5)
    base = weekend_avg if is_wk else weekday_avg
    val = overrides.get(d, float(row["total_kwh"]) if row is not None else base)
    rec_sum += val
    base_sum += base
trend = float(np.clip(rec_sum / base_sum if base_sum > 0 else 1.0, 0.65, 1.45))

last_row = res["clean"].iloc[-1]
reduction_factor = 1.0 - reduction_pct / 100.0
ideal_per_day = monthly_budget / days_in_month
daily_target_kwh = ideal_per_day / rate_per_kwh

records = []
cum_actual, cum_proj = 0.0, 0.0
for d in range(1, days_in_month + 1):
    dt = pd.Timestamp(y_sel, m_sel, d)
    row = by_day.get(d)
    is_wk = bool(row["is_weekend"]) if row is not None else (dt.dayofweek >= 5)
    if d in overrides:
        src = "Your Entry"
        kwh = float(overrides[d])
    elif d <= recorded_days:
        src = "Actual Recorded"
        kwh = float(row["total_kwh"]) if row is not None else (weekend_avg if is_wk else weekday_avg)
    else:
        src = "ML Predicted"
        temp_anchor = float(row["avg_temp"]) if row is not None else float(last_row["temperature"])
        sample_in = pd.DataFrame([{
            "temperature": temp_anchor,
            "occupants": 4 if is_wk else 3,
            "active_appliance_count": 6 if is_wk else 5,
            "hour": 19,
            "day_of_week": dt.dayofweek,
            "is_weekend": int(is_wk),
            "sin_hour": np.sin(2 * np.pi * 19 / 24.0),
            "cos_hour": np.cos(2 * np.pi * 19 / 24.0),
            "lag_1h": float(last_row["lag_1h"]),
            "lag_24h": float(last_row["lag_24h"]),
            "lag_168h": float(last_row["lag_168h"]),
            "roll_mean_24h": float(last_row["roll_mean_24h"]),
            "roll_std_24h": float(last_row["roll_std_24h"]),
        }])[FEATURES]
        ml_peak = float(active_model.predict(sample_in)[0])
        ml_daily = max(12.0, ml_peak * 18.2)
        hist_base = float(row["total_kwh"]) if row is not None else (weekend_avg if is_wk else weekday_avg)
        kwh = max(4.0, (0.65 * hist_base + 0.35 * ml_daily) * (0.65 + 0.35 * trend) * reduction_factor)

    cost = kwh * rate_per_kwh
    if d <= recorded_days or d in overrides:
        cum_actual += cost
        cum_proj = cum_actual
    else:
        cum_proj += cost

    records.append({
        "Day": d,
        "Date": dt.strftime("%Y-%m-%d"),
        "Source": src,
        "kWh": round(kwh, 2),
        "Cost (₹)": round(cost, 2),
        "Actual Cum (₹)": round(cum_actual, 0) if d <= recorded_days else np.nan,
        "Predicted Cum (₹)": round(cum_proj, 0) if d >= recorded_days else np.nan,
        "Ideal Pace (₹)": round(ideal_per_day * d, 0),
    })

budget_df = pd.DataFrame(records)
actual_rows = budget_df[budget_df["Day"] <= recorded_days]
rem_rows = budget_df[budget_df["Day"] > recorded_days]
actual_cost = float(actual_rows["Cost (₹)"].sum())
actual_kwh = float(actual_rows["kWh"].sum())
rem_cost = float(rem_rows["Cost (₹)"].sum())
rem_kwh = float(rem_rows["kWh"].sum())
proj_total = actual_cost + rem_cost
diff = monthly_budget - proj_total
safe_daily_cost = max(0.0, monthly_budget - actual_cost) / max(1, len(rem_rows))
safe_daily_kwh = safe_daily_cost / rate_per_kwh
cut_needed = max(0.0, (rem_kwh / max(1, len(rem_rows))) - safe_daily_kwh)


# ---------------------------------------------------------------------------
# 7. Main Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "Monthly Budget Planner",
    "Live Hourly Forecast",
    "ML Models & Results",
    "Data Audit & Patterns",
])

with tab1:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Actual Spend So Far", f"₹{actual_cost:,.0f}", f"{actual_kwh:.1f} kWh ({recorded_days} days)")
    k2.metric("Predicted Remaining", f"₹{rem_cost:,.0f}", f"{rem_kwh:.1f} kWh ({len(rem_rows)} days)")
    k3.metric("Projected Monthly Bill", f"₹{proj_total:,.0f}", f"{(proj_total / monthly_budget) * 100:.1f}% of budget")
    k4.metric("Safe Daily Allowance", f"{safe_daily_kwh:.1f} kWh/day", f"~₹{safe_daily_cost:,.0f}/day left")

    if diff < 0:
        st.error(
            f"Projected to EXCEED your ₹{monthly_budget:,.0f} budget by ₹{abs(diff):,.0f}. "
            f"Trim ~{cut_needed:.1f} kWh/day across the remaining {len(rem_rows)} days to stay within budget."
        )
    else:
        st.success(
            f"On track — projected to finish ₹{diff:,.0f} UNDER your ₹{monthly_budget:,.0f} budget."
        )

    col_a, col_b = st.columns([3, 2])
    with col_a:
        fig, ax = plt.subplots(figsize=(8.2, 4.1))
        ax.plot(budget_df["Day"], budget_df["Ideal Pace (₹)"], color=FOREST, linestyle=":", linewidth=1.6, label="Ideal Budget Pace")
        ax.plot(budget_df["Day"], budget_df["Actual Cum (₹)"], color=NAVY, linewidth=2.4, marker="o", markersize=3, label="Actual Spend (Recorded)")
        ax.plot(budget_df["Day"], budget_df["Predicted Cum (₹)"], color=BRASS, linestyle="--", linewidth=2.2, label="Predicted Spend (Remaining)")
        ax.axhline(monthly_budget, color=CRIMSON, linestyle="--", linewidth=1.4, label=f"Budget Cap (₹{monthly_budget:,.0f})")
        ax.set_xlabel("Day of Month")
        ax.set_ylabel("Cumulative Cost (₹)")
        ax.set_title("Cumulative Monthly Spend vs. Budget Limit", color=NAVY, fontweight="bold")
        ax.grid(color=GRID, linestyle="--", linewidth=0.7)
        ax.legend(fontsize=8.5)
        st.pyplot(fig)
        plt.close(fig)

    with col_b:
        fig2, ax2 = plt.subplots(figsize=(5.5, 4.1))
        bar_colors = [NAVY if s != "ML Predicted" else BRASS for s in budget_df["Source"]]
        ax2.bar(budget_df["Day"], budget_df["kWh"], color=bar_colors, alpha=0.9)
        ax2.axhline(daily_target_kwh, color=CRIMSON, linestyle="--", linewidth=1.3, label=f"Target ({daily_target_kwh:.1f} kWh/d)")
        ax2.set_xlabel("Day of Month")
        ax2.set_ylabel("Daily Usage (kWh)")
        ax2.set_title("Daily Usage vs. Target", color=NAVY, fontweight="bold")
        ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7)
        ax2.legend(fontsize=8.5)
        st.pyplot(fig2)
        plt.close(fig2)

    st.subheader("Day-by-Day Budget Ledger")
    st.dataframe(budget_df[["Day", "Date", "Source", "kWh", "Cost (₹)", "Ideal Pace (₹)"]], use_container_width=True, height=280)
    st.download_button(
        "Download Monthly Budget Forecast (.csv)",
        data=budget_df.to_csv(index=False).encode("utf-8"),
        file_name=f"electricity_budget_{selected_month}.csv",
        mime="text/csv",
    )

with tab2:
    st.subheader("Interactive 1h–24h Forecast Sandbox")
    c1, c2, c3, c4, c5 = st.columns(5)
    f_temp = c1.slider("Temperature (°C)", 16.0, 44.0, 31.0, 0.5)
    f_occ = c2.slider("Occupants", 1, 8, 3)
    f_app = c3.slider("Active Appliances", 1, 12, 6)
    f_start = c4.slider("Start Hour", 0, 23, 18)
    f_horizon = c5.slider("Horizon (Hours)", 1, 24, 12)

    prev = float(last_row[TARGET])
    fc_rows = []
    for h in range(f_horizon):
        hour = (f_start + h) % 24
        row_in = pd.DataFrame([{
            "temperature": f_temp,
            "occupants": f_occ,
            "active_appliance_count": f_app,
            "hour": hour,
            "day_of_week": 2,
            "is_weekend": 0,
            "sin_hour": np.sin(2 * np.pi * hour / 24.0),
            "cos_hour": np.cos(2 * np.pi * hour / 24.0),
            "lag_1h": prev,
            "lag_24h": float(last_row["lag_24h"]),
            "lag_168h": float(last_row["lag_168h"]),
            "roll_mean_24h": float(last_row["roll_mean_24h"]),
            "roll_std_24h": float(last_row["roll_std_24h"]),
        }])[FEATURES]
        pred_kwh = float(active_model.predict(row_in)[0])
        prev = pred_kwh
        fc_rows.append({"Hour": f"{hour:02d}:00", "Predicted kWh": round(pred_kwh, 2), "Est. Cost (₹)": round(pred_kwh * rate_per_kwh, 2)})

    fc_df = pd.DataFrame(fc_rows)
    fig3, ax3 = plt.subplots(figsize=(9.5, 3.6))
    ax3.plot(fc_df["Hour"], fc_df["Predicted kWh"], color=NAVY, marker="o", linewidth=2.2)
    ax3.set_ylabel("Predicted Energy (kWh)")
    ax3.set_title(f"{f_horizon}-Hour Ahead Forecast ({model_choice})", color=NAVY, fontweight="bold")
    ax3.grid(color=GRID, linestyle="--", linewidth=0.7)
    plt.xticks(rotation=30)
    st.pyplot(fig3)
    plt.close(fig3)
    st.dataframe(fc_df, use_container_width=True)

with tab3:
    st.subheader("Chronological 70 / 15 / 15 Model Comparison")
    st.dataframe(res["metrics_df"], use_container_width=True)
    st.info(f"Selected by lowest Validation RMSE: **{res['best_name']}** · +2σ high-usage rule: **+{res['threshold']:.3f} kWh** residual ({len(res['anomalies'])} test hours flagged).")

    mc1, mc2 = st.columns(2)
    with mc1:
        mdf = res["metrics_df"]
        x = np.arange(len(mdf))
        fig4, ax4 = plt.subplots(figsize=(6, 3.6))
        ax4.bar(x - 0.18, mdf["Val RMSE"], width=0.36, color=NAVY, label="Val RMSE")
        ax4.bar(x + 0.18, mdf["Test RMSE"], width=0.36, color=FOREST, label="Test RMSE")
        ax4.set_xticks(x)
        ax4.set_xticklabels(mdf["Model"], rotation=12, fontsize=8.5)
        ax4.set_ylabel("RMSE (kWh)")
        ax4.set_title("Model Error Comparison (Lower is Better)", color=NAVY, fontweight="bold")
        ax4.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7)
        ax4.legend()
        st.pyplot(fig4)
        plt.close(fig4)

    with mc2:
        sl = min(96, len(res["test_df"]))
        fig5, ax5 = plt.subplots(figsize=(6, 3.6))
        ax5.plot(range(sl), res["test_df"][TARGET].values[:sl], color=NAVY, linewidth=1.6, label="Actual (kWh)")
        ax5.plot(range(sl), res["test_preds"][:sl], color=BRASS, linestyle="--", linewidth=1.5, label=f"Predicted ({res['best_name']})")
        ax5.set_xlabel("First 96 Unseen Test Hours")
        ax5.set_ylabel("Energy (kWh)")
        ax5.set_title("Actual vs. Predicted (Unseen Test Slice)", color=NAVY, fontweight="bold")
        ax5.grid(color=GRID, linestyle="--", linewidth=0.7)
        ax5.legend()
        st.pyplot(fig5)
        plt.close(fig5)

with tab4:
    st.subheader("Data Audit & K-Means Daily Usage Profiles")
    ac1, ac2 = st.columns(2)
    with ac1:
        st.json(res["audit"])
    with ac2:
        st.write(f"**K-Means (k = 3) Silhouette Score:** `{res['silhouette']:.4f}`")
        st.dataframe(res["cluster_summary"], use_container_width=True)
    st.write("**Sample High-Usage Hours Flagged (> +2σ residual, statistical alert — not a confirmed fault):**")
    st.dataframe(res["anomalies"][["timestamp", "energy_kwh", "predicted_kwh", "residual_kwh", "temperature", "active_appliance_count"]].head(15), use_container_width=True)