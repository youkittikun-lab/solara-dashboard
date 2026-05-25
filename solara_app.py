"""
☀️ SOLARA — Solar Operations & Loss Analysis with Real-time AI
Streamlit Dashboard | PTT OC Chonburi Project
Tech Stack: Streamlit + Plotly + scikit-learn + reportlab
"""

import io
import os
import warnings
import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from scipy.signal import savgol_filter
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SOLARA — Solar Intelligence Dashboard",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Main background */
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"]          { background: #161b22; border-right: 1px solid #30363d; }
[data-testid="stHeader"]           { background: transparent; }

/* Metric cards */
div[data-testid="metric-container"] {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 14px 18px;
}
div[data-testid="metric-container"] label { color: #8b949e !important; font-size: 12px; }
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color: #58a6ff !important; font-size: 24px; font-weight: 700;
}
div[data-testid="metric-container"] div[data-testid="stMetricDelta"] { font-size: 13px; }

/* Section headers */
.section-header {
    background: linear-gradient(90deg, #1f6feb 0%, #388bfd 100%);
    color: white; padding: 8px 18px; border-radius: 8px;
    font-size: 16px; font-weight: 700; margin: 16px 0 12px 0;
}
/* Carbon cards */
.carbon-card {
    background: #161b22; border: 1px solid #30363d; border-radius: 12px;
    padding: 20px; text-align: center;
}
.carbon-value { font-size: 36px; font-weight: 800; }
.carbon-label { font-size: 13px; color: #8b949e; margin-top: 4px; }
/* Health badge */
.badge-pass   { background:#1f4a2e; color:#56d364; border-radius:6px; padding:3px 10px; font-weight:700; }
.badge-watch  { background:#4a3a1a; color:#e3b341; border-radius:6px; padding:3px 10px; font-weight:700; }
.badge-action { background:#4a1f1f; color:#f85149; border-radius:6px; padding:3px 10px; font-weight:700; }
/* Plotly dark override */
.js-plotly-plot .plotly .modebar { background: transparent !important; }
</style>
""", unsafe_allow_html=True)

DARK = "plotly_dark"
ACCENT = "#58a6ff"


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 1 — Data Ingestion & Feature Engineering
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_engineer(uploaded_file) -> pd.DataFrame:
    """Load CSV and run full feature engineering pipeline."""
    df = pd.read_csv(uploaded_file, encoding="latin1")

    # Numeric cleaning (comma-formatted columns)
    str_cols = [
        "Theoretical Yield (kWh)", "PV Yield (kWh)", " Inverter Yield (kWh)",
        "Total Yield (kWh)", "Import (kWh)", "Consumption (kWh)", "Self-consumption (kWh)",
    ]
    for col in str_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(",", "").str.strip(), errors="coerce"
            )

    df["Statistical Period"] = pd.to_datetime(df["Statistical Period"], errors="coerce")
    df = df.dropna(subset=["Statistical Period"]).reset_index(drop=True)

    # ── Date features ──
    df["Day"]       = df["Statistical Period"].dt.day
    df["Week"]      = df["Statistical Period"].dt.isocalendar().week.astype(int)
    df["DayOfWeek"] = df["Statistical Period"].dt.dayofweek
    df["IsWeekend"] = df["DayOfWeek"].isin([5, 6]).astype(int)

    # ── Inverter ──
    inv_col = " Inverter Yield (kWh)"
    if inv_col in df.columns:
        df["Inverter_Efficiency(%)"] = (df[inv_col] / df["PV Yield (kWh)"] * 100).round(3)
        df["Inverter_Loss(kWh)"]     = (df["PV Yield (kWh)"] - df[inv_col]).round(3)

    # ── System Loss ──
    df["System_Loss(kWh)"] = (
        df["Theoretical Yield (kWh)"] - df["PV Yield (kWh)"]
    ).clip(lower=0).round(3)

    df["Yield_Ratio(%)"] = (
        df["PV Yield (kWh)"] / df["Theoretical Yield (kWh)"] * 100
    ).round(3)

    # ── Irradiance Utilization ──
    cap_kwp = df["Total String Capacity (kWp)"].mean()
    df["Irradiance_Utilization(%)"] = (
        df["PV Yield (kWh)"]
        / (df["Global Irradiation (kWh/?)"] * cap_kwp)
        * 100
    ).round(3)

    # ── Temperature Derating (STC=25°C, coeff=-0.38%/°C) ──
    df["Temp_Derating(%)"] = ((df["Average Temperature(?C)"] - 25) * -0.38).round(3)

    # ── Rolling MA ──
    df["PR_3d_MA"] = df["Performance Ratio(%)"].rolling(3, min_periods=1).mean().round(3)
    df["PV_3d_MA"] = df["PV Yield (kWh)"].rolling(3, min_periods=1).mean().round(3)

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 2 — Anomaly Detection
# ═══════════════════════════════════════════════════════════════════════════════

def run_anomaly_detection(df: pd.DataFrame):
    """Isolation Forest + Z-Score anomaly classification."""
    feature_cols = [
        "Global Irradiation (kWh/?)", "Average Temperature(?C)",
        "Performance Ratio(%)", "PV Yield (kWh)",
        "Irradiance_Utilization(%)", "System_Loss(kWh)",
    ]
    X = df[feature_cols].fillna(df[feature_cols].median())
    scaler  = StandardScaler()
    X_sc    = scaler.fit_transform(X)

    iso = IsolationForest(contamination=0.10, n_estimators=200, random_state=42)
    df["IF_Score"]         = iso.fit_predict(X_sc)
    df["IF_Anomaly_Score"] = iso.decision_function(X_sc)

    df["PR_ZScore"]  = np.abs(stats.zscore(
        df["Performance Ratio(%)"].fillna(df["Performance Ratio(%)"].median())
    ))
    df["PR_Anomaly"] = df["PR_ZScore"] > 2.0

    loss_q90 = df["System_Loss(kWh)"].quantile(0.90)

    def classify(row):
        flagged     = row["IF_Score"] == -1
        pr_critical = row["PR_ZScore"] > 3.0
        loss_crit   = row["System_Loss(kWh)"] > loss_q90
        if flagged and (pr_critical or loss_crit):
            return "CRITICAL"
        elif flagged:
            return "Anomaly (IF)"
        return "Normal"

    df["Status"] = df.apply(classify, axis=1)

    # Root Cause
    pr_q25    = df["Performance Ratio(%)"].quantile(0.25)
    pr_q90    = df["Performance Ratio(%)"].quantile(0.90)
    irr_q25   = df["Irradiance_Utilization(%)"].quantile(0.25)
    temp_q75  = df["Average Temperature(?C)"].quantile(0.75)
    irr_med75 = df["Global Irradiation (kWh/?)"].median() * 0.75

    def diagnose(row):
        issues = []
        if row["Performance Ratio(%)"] < pr_q25:
            issues.append("Low PR (Q1)")
        if row["Performance Ratio(%)"] > pr_q90 and row["Global Irradiation (kWh/?)"] < irr_med75:
            issues.append("Unusually High PR (low irr day)")
        if row["Irradiance_Utilization(%)"] < irr_q25:
            issues.append("Low Irr Util")
        if row["Average Temperature(?C)"] > temp_q75:
            issues.append("High Temp")
        if row["System_Loss(kWh)"] > loss_q90:
            issues.append("High System Loss")
        if row["PV Yield (kWh)"] < df["PV Yield (kWh)"].quantile(0.20):
            issues.append("Low PV Yield")
        return " | ".join(issues) if issues else "Normal Operation"

    df["Root_Cause"] = df.apply(diagnose, axis=1)
    return df


def compute_om_signals(df: pd.DataFrame) -> list[dict]:
    """5 Advanced O&M Engineering Signals."""
    alerts = []

    # Signal 1: Inverter Loss Spike
    if "Inverter_Loss(kWh)" in df.columns:
        inv_7d = df["Inverter_Loss(kWh)"].rolling(7, min_periods=3).mean()
        spike  = df["Inverter_Loss(kWh)"] > inv_7d * 1.25
        irr_ok = df["Global Irradiation (kWh/?)"] > df["Global Irradiation (kWh/?)"].median() * 0.80
        for _, r in df[spike & irr_ok].iterrows():
            alerts.append({
                "Signal": "Inverter Loss Spike",
                "Date":   r["Statistical Period"].strftime("%d %b"),
                "Value":  f'{r["Inverter_Loss(kWh)"]:.1f} kWh',
                "Action": "Check MPPT log + DC Cable inspection",
            })

    # Signal 2: Soiling Early Warning
    irr_3d = df["Irradiance_Utilization(%)"].rolling(3, min_periods=2).mean()
    irr_7d = df["Irradiance_Utilization(%)"].rolling(7, min_periods=4).mean()
    soil   = (irr_3d < irr_7d * 0.97) & (df["Performance Ratio(%)"] > df["Performance Ratio(%)"].quantile(0.35))
    if soil.sum() > 0:
        days = df[soil]["Statistical Period"].dt.strftime("%d %b").tolist()
        alerts.append({
            "Signal": "Soiling Early Warning",
            "Date":   days[0] + (f" (+{len(days)-1} more)" if len(days) > 1 else ""),
            "Value":  f"{len(days)} days declining Irr_Util",
            "Action": "Schedule panel cleaning within 3-5 days",
        })

    # Signal 3: Ventilation Issue
    td_7d   = df["Temp_Derating(%)"].rolling(7, min_periods=4).mean()
    t_7d    = df["Average Temperature(?C)"].rolling(7, min_periods=4).mean()
    vent    = (td_7d < td_7d.shift(3) * 1.05) & (df["Average Temperature(?C)"] < t_7d * 1.02)
    if vent.sum() > 3:
        alerts.append({
            "Signal": "Ventilation Issue Warning",
            "Date":   "Multiple days",
            "Value":  f"{vent.sum()} days derating without temp rise",
            "Action": "Inspect airflow behind panels (IEC 61215)",
        })

    # Signal 4: Cumulative Yield Gap
    cum_actual = df["PV Yield (kWh)"].cumsum().iloc[-1]
    lr = LinearRegression()
    x_ = df["Global Irradiation (kWh/?)"].values.reshape(-1, 1)
    y_ = df["PV Yield (kWh)"].values
    lr.fit(x_, y_)
    cum_exp   = lr.predict(x_).sum()
    gap_pct   = (cum_actual - cum_exp) / cum_exp * 100
    if gap_pct < -2:
        alerts.append({
            "Signal": "Cumulative Yield Gap",
            "Date":   "Monthly",
            "Value":  f"{gap_pct:+.2f}% vs expected",
            "Action": "Escalate to engineering — possible degradation" if gap_pct < -5 else "Monitor closely",
        })

    # Signal 5: Consecutive Low PR
    pr_thresh    = df["Performance Ratio(%)"].quantile(0.30)
    low_flag     = df["Performance Ratio(%)"] < pr_thresh
    consec_count = 0
    consec_start = None
    for idx, flag in low_flag.items():
        if flag:
            consec_count += 1
            if consec_count == 1:
                consec_start = df.loc[idx, "Statistical Period"]
            if consec_count >= 3:
                alerts.append({
                    "Signal": "Persistent Underperformance",
                    "Date":   consec_start.strftime("%d %b"),
                    "Value":  f"{consec_count} consecutive low-PR days",
                    "Action": "Field inspect — not transient (>3 days)",
                })
                break
        else:
            consec_count = 0

    return alerts


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 3 — Random Forest PR Forecasting
# ═══════════════════════════════════════════════════════════════════════════════

def run_ml_forecast(df: pd.DataFrame):
    """Walk-Forward validated Random Forest PR forecasting."""
    feat_cols = [
        "Global Irradiation (kWh/?)", "Average Temperature(?C)",
        "Sun Hours (H)", "Peak Power (kW)",
        "System_Loss(kWh)", "Irradiance_Utilization(%)",
        "Temp_Derating(%)", "DayOfWeek", "IsWeekend", "Day",
    ]
    target = "Performance Ratio(%)"

    avail = [c for c in feat_cols if c in df.columns]
    df_ml = df[avail + [target, "Statistical Period"]].dropna()

    X = df_ml[avail].values
    y = df_ml[target].values

    scaler_ml = StandardScaler()
    X_sc = scaler_ml.fit_transform(X)

    MIN_TRAIN = max(10, int(len(X_sc) * 0.4))
    y_pred_cv, y_true_cv, wf_dates = [], [], []

    for test_idx in range(MIN_TRAIN, len(X_sc)):
        rf_wf = RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42, n_jobs=-1)
        rf_wf.fit(X_sc[:test_idx], y[:test_idx])
        y_pred_cv.append(rf_wf.predict(X_sc[test_idx : test_idx + 1])[0])
        y_true_cv.append(y[test_idx])
        wf_dates.append(df_ml["Statistical Period"].iloc[test_idx])

    y_pred_cv = np.array(y_pred_cv)
    y_true_cv = np.array(y_true_cv)

    rf_full = RandomForestRegressor(n_estimators=300, max_depth=5, min_samples_leaf=2, random_state=42, n_jobs=-1)
    rf_full.fit(X_sc, y)

    df_ml = df_ml.copy()
    df_ml.loc[df_ml.index[MIN_TRAIN:], "PR_Predicted"]      = y_pred_cv
    df_ml.loc[df_ml.index[MIN_TRAIN:], "Prediction_Error"]  = y_true_cv - y_pred_cv

    mae  = mean_absolute_error(y_true_cv, y_pred_cv)
    rmse = np.sqrt(mean_squared_error(y_true_cv, y_pred_cv))
    r2   = r2_score(y_true_cv, y_pred_cv)

    feat_imp = pd.DataFrame({"Feature": avail, "Importance": rf_full.feature_importances_}).sort_values(
        "Importance", ascending=False
    )
    return df_ml, feat_imp, mae, rmse, r2, avail


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 4 — Degradation & Efficiency Analysis
# ═══════════════════════════════════════════════════════════════════════════════

def run_degradation(df: pd.DataFrame):
    df_deg = df[
        ["Statistical Period", "Performance Ratio(%)", "Global Irradiation (kWh/?)",
         "Average Temperature(?C)", "System_Loss(kWh)", "Irradiance_Utilization(%)", "PR_3d_MA"]
    ].dropna().copy()

    df_deg["Day_Num"] = (df_deg["Statistical Period"] - df_deg["Statistical Period"].min()).dt.days

    lr = LinearRegression()
    lr.fit(df_deg[["Day_Num"]], df_deg["Performance Ratio(%)"])
    slope     = lr.coef_[0]
    df_deg["PR_Trend"] = lr.predict(df_deg[["Day_Num"]])

    if len(df_deg) >= 7:
        df_deg["PR_Smooth"] = savgol_filter(df_deg["Performance Ratio(%)"], 7, 2)
    else:
        df_deg["PR_Smooth"] = df_deg["PR_3d_MA"]

    cluster_feat = df_deg[["Performance Ratio(%)", "Irradiance_Utilization(%)"]].fillna(0)
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    df_deg["Cluster"] = km.fit_predict(cluster_feat)
    clabel = df_deg.groupby("Cluster")["Performance Ratio(%)"].mean().sort_values()
    lmap   = {clabel.index[0]: "Below Avg", clabel.index[1]: "Normal", clabel.index[2]: "High Perf"}
    df_deg["Cluster_Label"] = df_deg["Cluster"].map(lmap)

    return df_deg, slope


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 5 — Power Curve
# ═══════════════════════════════════════════════════════════════════════════════

def run_power_curve(df: pd.DataFrame):
    cap_kwp = df["Total String Capacity (kWp)"].mean()
    df_pw   = df[
        ["Statistical Period", "Global Irradiation (kWh/?)", "PV Yield (kWh)",
         "Peak Power (kW)", "Performance Ratio(%)", "Average Temperature(?C)", "Status"]
    ].dropna().copy()

    df_pw["Specific_Yield"] = df_pw["PV Yield (kWh)"] / cap_kwp
    eta_sys = df_pw["Performance Ratio(%)"].mean() / 100
    df_pw["Expected_Yield"] = df_pw["Global Irradiation (kWh/?)"] * cap_kwp * eta_sys
    df_pw["Yield_Gap_Pct"]  = (
        (df_pw["PV Yield (kWh)"] - df_pw["Expected_Yield"]) / df_pw["Expected_Yield"] * 100
    ).round(2)

    lr_pw = LinearRegression()
    lr_pw.fit(df_pw[["Global Irradiation (kWh/?)"]].values, df_pw["PV Yield (kWh)"].values)
    x_line = np.linspace(df_pw["Global Irradiation (kWh/?)"].min(), df_pw["Global Irradiation (kWh/?)"].max(), 100)
    y_line = lr_pw.predict(x_line.reshape(-1, 1))
    r2_pw  = r2_score(df_pw["PV Yield (kWh)"], lr_pw.predict(df_pw[["Global Irradiation (kWh/?)"]]))

    return df_pw, x_line, y_line, r2_pw


# ═══════════════════════════════════════════════════════════════════════════════
# PDF Report Generator (MODULE 7)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_pdf(df, df_ml, feat_imp, mae, rmse, r2, slope, df_deg,
                 df_pw, r2_pw, om_alerts, cap_kwp) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        HRFlowable, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
        Spacer, Table, TableStyle,
    )

    W, H = A4
    buf  = io.BytesIO()

    CD  = colors.HexColor("#1A1A2E"); CB = colors.HexColor("#2980B9")
    CG  = colors.HexColor("#27AE60"); CO = colors.HexColor("#E67E22")
    CR  = colors.HexColor("#E74C3C"); CL = colors.HexColor("#ECF0F1")
    CY  = colors.HexColor("#F39C12"); CGR= colors.HexColor("#7F8C8D")

    def S(n, **kw): return ParagraphStyle(n, **kw)
    sTitle = S("t",  fontSize=22, textColor=CD, alignment=TA_CENTER, leading=28, fontName="Helvetica-Bold")
    sSub   = S("s",  fontSize=12, textColor=CB, alignment=TA_CENTER, leading=17, fontName="Helvetica")
    sMeta  = S("m",  fontSize=8,  textColor=CGR, alignment=TA_CENTER, leading=12, fontName="Helvetica")
    sH1    = S("h1", fontSize=12, textColor=CD, leading=17, fontName="Helvetica-Bold", spaceBefore=5, spaceAfter=3)
    sH2    = S("h2", fontSize=10, textColor=CB, leading=15, fontName="Helvetica-Bold", spaceBefore=3, spaceAfter=2)
    sBody  = S("b",  fontSize=9,  textColor=CD, leading=14, fontName="Helvetica", alignment=TA_JUSTIFY, spaceAfter=4)
    sCap   = S("c",  fontSize=8,  textColor=CGR, alignment=TA_CENTER, leading=12, fontName="Helvetica-Oblique", spaceAfter=5)
    sIns   = S("i",  fontSize=9,  textColor=colors.HexColor("#154360"), leading=14, fontName="Helvetica",
               leftIndent=8, rightIndent=8, backColor=colors.HexColor("#D6EAF8"),
               borderPadding=(5, 8, 5, 8), spaceAfter=6)
    sWarn  = S("w",  fontSize=9,  textColor=colors.HexColor("#7B241C"), leading=13, fontName="Helvetica",
               backColor=colors.HexColor("#FADBD8"), leftIndent=8, borderPadding=(5, 8, 5, 8), spaceAfter=4)
    sLim   = S("lm", fontSize=8, textColor=colors.HexColor("#4A235A"), leading=13, fontName="Helvetica",
               backColor=colors.HexColor("#F4ECF7"), leftIndent=8, borderPadding=(5, 8, 5, 8), spaceAfter=4)
    sKL    = S("kl", fontSize=8.5, textColor=CD, alignment=TA_CENTER, fontName="Helvetica-Bold")
    sKV    = S("kv", fontSize=14,  textColor=CB, alignment=TA_CENTER, fontName="Helvetica-Bold", leading=19)

    def kpi_box(pairs):
        n  = len(pairs)
        cw = [(W - 4*cm) / n] * n
        lb = [Paragraph(p[0], sKL) for p in pairs]
        vl = [Paragraph(f'<font color="{p[2]}">{p[1]}</font>', sKV) for p in pairs]
        t  = Table([lb, vl], colWidths=cw)
        t.setStyle(TableStyle([
            ("BOX", (0,0), (-1,-1), 0.5, CL), ("INNERGRID", (0,0), (-1,-1), 0.5, CL),
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#EBF5FB")),
            ("BACKGROUND", (0,1), (-1,1), colors.white),
            ("TOPPADDING", (0,0), (-1,-1), 6), ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ]))
        return t

    def sec(n, title):
        return [
            HRFlowable(width="100%", thickness=1.5, color=CB, spaceAfter=3),
            Paragraph(f"MODULE {n}  |  {title}", sH1),
            HRFlowable(width="100%", thickness=0.4, color=CL, spaceAfter=5),
        ]

    # Pre-compute KPIs
    total_yield  = df["PV Yield (kWh)"].sum()
    avg_pr       = df["Performance Ratio(%)"].mean()
    co2_col      = "CO? Avoided (t)"
    co2_vals     = pd.to_numeric(df[co2_col].astype(str).str.replace(",", ""), errors="coerce").fillna(0) \
                   if co2_col in df.columns else pd.Series([total_yield * 0.000474 / len(df)] * len(df))
    co2_total    = co2_vals.sum()
    anom_count   = (df["Status"] != "Normal").sum()
    crit_count   = (df["Status"] == "CRITICAL").sum()
    monthly_drift = slope * 30
    annual_drift  = slope * 365
    avg_loss      = df["System_Loss(kWh)"].mean()
    theo_mean     = df["Theoretical Yield (kWh)"].mean()
    trees_eq      = int(co2_total * 45)
    car_km        = int(co2_total * 4300)
    bulb_yrs      = int(co2_total * 1_000_000 / 0.1 / 0.233 / 8760)
    spec_yield    = df_pw["Specific_Yield"].mean() if "Specific_Yield" in df_pw.columns else 0
    health        = min(100, max(0, avg_pr * 0.5 + (1 - anom_count/len(df)) * 30 + (1 - avg_loss/theo_mean) * 20))
    health_label  = "Excellent" if health >= 90 else "Good" if health >= 80 else "Needs Attention"
    trend_en      = "positive (improving)" if slope >= 0 else "negative (declining)"

    story = []

    # ── COVER ──
    story += [
        Spacer(1, 1.8*cm),
        Paragraph("SOLAR PV PLANT", sTitle),
        Paragraph("Engineering Intelligence Report — SOLARA", sSub),
        Spacer(1, 0.3*cm),
        HRFlowable(width="75%", thickness=2, color=CY, spaceAfter=8),
        Paragraph(f"Generated: {datetime.datetime.now().strftime('%d %b %Y %H:%M')}", sMeta),
        Spacer(1, 0.7*cm),
        kpi_box([
            ("Total PV Yield", f"{total_yield:,.0f} kWh", "#2980B9"),
            ("Avg PR",         f"{avg_pr:.2f}%",          "#27AE60"),
            ("CO₂ Avoided",    f"{co2_total:.2f} t",      "#16A085"),
            ("Anomaly Days",   f"{anom_count} days",      "#E67E22"),
        ]),
        Spacer(1, 0.35*cm),
        kpi_box([
            ("System Capacity", f"{cap_kwp:.1f} kWp",        "#8E44AD"),
            ("Specific Yield",  f"{spec_yield:.3f} kWh/kWp", "#2980B9"),
            ("ML MAE",          f"{mae:.4f}%",                "#27AE60"),
            ("ML R²",           f"{r2:.4f}",                  "#2980B9"),
        ]),
        Spacer(1, 0.5*cm),
        HRFlowable(width="100%", thickness=0.6, color=CL),
        Spacer(1, 0.2*cm),
        Paragraph("Executive Summary", sH2),
        Paragraph(
            f"AI-powered engineering analysis covering <b>{len(df)}</b> operating days. "
            f"Installed capacity: <b>{cap_kwp:.1f} kWp</b>. "
            f"Total yield: <b>{total_yield:,.0f} kWh</b> at avg PR <b>{avg_pr:.2f}%</b>. "
            f"Isolation Forest: <b>{anom_count}</b> anomaly day(s). "
            f"Random Forest: R²=<b>{r2:.4f}</b>, MAE=<b>{mae:.4f}%</b> (Walk-Forward CV). "
            f"PR trend: <b>{slope:+.4f}%/day</b> — {trend_en}.",
            sBody),
        Paragraph(
            "<b>Disclaimer:</b> All values from system-recorded data. "
            "Field verification by qualified engineers required before corrective action.",
            sLim),
        PageBreak(),
    ]

    # ── ANOMALY PAGE ──
    story += sec(2, "Anomaly Detection & O&M Signals")
    anom_df = df[df["Status"] != "Normal"][[
        "Statistical Period", "Status", "Performance Ratio(%)", "System_Loss(kWh)",
        "IF_Anomaly_Score", "Root_Cause"]].copy()

    if len(anom_df) > 0:
        anom_df["Statistical Period"] = anom_df["Statistical Period"].dt.strftime("%d %b %Y")
        anom_df["Performance Ratio(%)"] = anom_df["Performance Ratio(%)"].map("{:.2f}%".format)
        anom_df["System_Loss(kWh)"]     = anom_df["System_Loss(kWh)"].map("{:,.0f}".format)
        anom_df["IF_Anomaly_Score"]     = anom_df["IF_Anomaly_Score"].map("{:.4f}".format)
        td = [["Date","Status","PR","Loss (kWh)","IF Score","Root Cause"]] + anom_df.values.tolist()
        at = Table(td, colWidths=[2.6*cm,2.0*cm,1.8*cm,2.2*cm,1.9*cm,6.5*cm], repeatRows=1)
        at.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), CR), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 8),
            ("ALIGN", (0,0), (-1,-1), "CENTER"),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#FDEDEC"), colors.white]),
            ("GRID", (0,0), (-1,-1), 0.4, CL),
            ("TOPPADDING", (0,0), (-1,-1), 4), ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ]))
        story += [Paragraph("Table 1 — Anomaly Days", sH2), at, Spacer(1, 0.4*cm)]
    else:
        story += [Paragraph("✅ No anomalous days detected — system operating within normal range.", sIns)]

    # O&M Signals table
    if om_alerts:
        sig_rows = [["Signal","Date","Value","Action"]] + [
            [a["Signal"], a["Date"], a["Value"], a["Action"]] for a in om_alerts
        ]
        sig_t = Table(sig_rows, colWidths=[3.5*cm,2*cm,4*cm,7*cm], repeatRows=1)
        sig_t.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), CO), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 8),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#FEF9E7"), colors.white]),
            ("GRID", (0,0), (-1,-1), 0.3, CL),
            ("TOPPADDING", (0,0), (-1,-1), 5), ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ]))
        story += [Paragraph("Table 2 — O&M Engineering Signals", sH2), sig_t, Spacer(1, 0.4*cm)]

    story.append(PageBreak())

    # ── ML FORECAST PAGE ──
    story += sec(3, "Performance Ratio Forecasting — Random Forest")
    story += [
        Paragraph(
            f"Random Forest (300 trees, max_depth=5) with Walk-Forward Cross-Validation. "
            f"MAE=<b>{mae:.4f}%</b>, RMSE=<b>{rmse:.4f}%</b>, R²=<b>{r2:.4f}</b>.",
            sBody),
        Paragraph(f"Top Feature: <b>{feat_imp.iloc[0]['Feature']}</b> (importance={feat_imp.iloc[0]['Importance']:.4f})", sIns),
        Spacer(1, 0.3*cm),
    ]

    # Feature importance table
    fi_rows = [["Feature","Importance"]] + [
        [row["Feature"], f"{row['Importance']:.4f}"] for _, row in feat_imp.iterrows()
    ]
    fi_t = Table(fi_rows, colWidths=[12*cm, 4*cm], repeatRows=1)
    fi_t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), CB), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 8.5),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#EBF5FB"), colors.white]),
        ("GRID", (0,0), (-1,-1), 0.4, CL),
        ("TOPPADDING", (0,0), (-1,-1), 5), ("BOTTOMPADDING", (0,0), (-1,-1), 5),
    ]))
    story += [Paragraph("Feature Importance Table", sH2), fi_t, Spacer(1, 0.4*cm)]
    story.append(PageBreak())

    # ── CARBON IMPACT PAGE ──
    story += sec(7, "Carbon Impact & Environmental Contribution")
    story += [
        Paragraph(
            f"Solar generation of <b>{total_yield:,.0f} kWh</b> avoided "
            f"<b>{co2_total:.2f} tonnes</b> CO₂.", sBody),
        Spacer(1, 0.3*cm),
        kpi_box([
            ("🌳 Trees Planted",       f"{trees_eq:,}",       "#27AE60"),
            ("🚗 Car km Avoided",      f"{car_km//1000:,}K km","#2980B9"),
            ("💡 100W Bulb Years",     f"{bulb_yrs:,}",       "#F39C12"),
        ]),
        Spacer(1, 0.5*cm),
    ]
    story.append(PageBreak())

    # ── HEALTH SCORECARD + O&M ACTION PLAN ──
    story += sec(8, "Health Scorecard & O&M Action Plan")

    score_data = [
        ["Metric","Value","Benchmark","Result"],
        ["Avg Performance Ratio",  f"{avg_pr:.2f}%",              "> 90% = Good",        "PASS" if avg_pr >= 90 else "WATCH"],
        ["Anomaly Days",           f"{anom_count} ({anom_count/len(df)*100:.0f}%)", "< 15% = OK", "PASS" if anom_count/len(df) < 0.15 else "WATCH"],
        ["CRITICAL Days",          f"{crit_count} days",          "0 = Perfect",        "PASS" if crit_count == 0 else "ACTION"],
        ["Avg System Loss",        f"{avg_loss:,.0f} kWh/day",    f"< {theo_mean*0.10:,.0f} = Good", "PASS" if avg_loss < theo_mean * 0.10 else "WATCH"],
        ["ML Forecast R²",         f"{r2:.4f}",                   "> 0.90 = OK",         "PASS" if r2 >= 0.90 else "WATCH"],
        ["Health Score",           f"{health:.0f}/100",           "> 90 = Excellent",    health_label],
    ]
    C_H = colors.HexColor("#D5F5E3"); C_M = colors.HexColor("#FDEBD0"); C_L = colors.HexColor("#FADBD8")
    badge_map = {"PASS": C_H, "WATCH": C_M, "ACTION": C_L,
                 "Excellent": C_H, "Good": C_M, "Needs Attention": C_L}
    row_bg = [("BACKGROUND", (3,i), (3,i), badge_map.get(r[3], colors.white))
              for i, r in enumerate(score_data[1:], start=1)]
    sc_t = Table(score_data, colWidths=[5.5*cm,3.5*cm,4*cm,3*cm], repeatRows=1)
    sc_t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), CD), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 9),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#F8F9FA"), colors.white]),
        ("GRID", (0,0), (-1,-1), 0.3, CL),
        ("ALIGN", (1,0), (-1,-1), "CENTER"),
        ("TOPPADDING", (0,0), (-1,-1), 6), ("BOTTOMPADDING", (0,0), (-1,-1), 6),
    ] + row_bg))
    story += [Paragraph("Health Scorecard", sH2), sc_t, Spacer(1, 0.5*cm)]

    # O&M Action Plan
    sM  = ParagraphStyle("m2", fontSize=8.5, fontName="Helvetica", textColor=CD, leading=12)
    sC2 = ParagraphStyle("c2", fontSize=8.5, fontName="Helvetica-Bold", textColor=CD, leading=12, alignment=TA_CENTER)
    sHW = ParagraphStyle("hw", fontSize=9,   fontName="Helvetica-Bold", textColor=colors.white, leading=13, alignment=TA_CENTER)
    maint_data = [[Paragraph("Priority",sHW), Paragraph("Timeline",sHW),
                   Paragraph("Action",sHW), Paragraph("Days",sHW)]]
    if crit_count > 0:
        maint_data.append([Paragraph("CRITICAL",sC2), Paragraph("24h",sC2),
            Paragraph("IV Curve + Thermal Imaging + MPPT log check",sM),
            Paragraph(", ".join(df[df["Status"]=="CRITICAL"]["Statistical Period"].dt.strftime("%d %b").tolist()),sC2)])
    anom_if = df[df["Status"]=="Anomaly (IF)"]
    if len(anom_if):
        maint_data.append([Paragraph("HIGH",sC2), Paragraph("3 days",sC2),
            Paragraph("Review Inverter logs + verify irradiation via Pyranometer",sM),
            Paragraph(", ".join(anom_if["Statistical Period"].dt.strftime("%d %b").tolist()),sC2)])
    maint_data += [
        [Paragraph("MEDIUM",sC2), Paragraph("Monthly",sC2), Paragraph("Evaluate soiling ratio + cleaning ROI",sM), Paragraph("Ongoing",sC2)],
        [Paragraph("LOW",sC2),    Paragraph("Quarterly",sC2), Paragraph(f"Retrain ML model (current R²={r2:.4f}). Update baseline.",sM), Paragraph("All data",sC2)],
        [Paragraph("ROUTINE",sC2),Paragraph("Annually",sC2), Paragraph("Assess 12-month degradation vs IEC 61724-1",sM), Paragraph("Full year",sC2)],
    ]
    pri_colors2 = {
        "CRITICAL": colors.HexColor("#FADBD8"), "HIGH": colors.HexColor("#FDEBD0"),
        "MEDIUM":   colors.HexColor("#FEF9E7"), "LOW":  colors.HexColor("#EBF5FB"),
        "ROUTINE":  colors.HexColor("#F4ECF7"),
    }
    p_bg = [("BACKGROUND",(0,i),(0,i), pri_colors2.get(r[0].text if hasattr(r[0],"text") else "ROUTINE", colors.white))
            for i, r in enumerate(maint_data[1:], start=1)]
    mt = Table(maint_data, colWidths=[2.2*cm,2.2*cm,10*cm,2*cm], repeatRows=1)
    mt.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),CD), ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#F8F9FA"),colors.white]),
        ("GRID",(0,0),(-1,-1),0.3,CL), ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("TOPPADDING",(0,0),(-1,-1),6), ("BOTTOMPADDING",(0,0),(-1,-1),6),
        ("LEFTPADDING",(0,0),(-1,-1),5), ("RIGHTPADDING",(0,0),(-1,-1),5),
    ]))
    story += [
        HRFlowable(width="100%", thickness=1, color=CR, spaceAfter=4),
        Paragraph("O&M Maintenance Action Plan", sH1),
        mt, Spacer(1, 0.4*cm),
        HRFlowable(width="100%", thickness=0.5, color=CL),
        Paragraph(
            f"SOLARA | {len(df)} days | Isolation Forest + Random Forest + K-Means | "
            f"IEC 61724-1, IEC 61215, IEC 62446 | All values from real system data.",
            sMeta),
    ]

    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm)
    doc.build(story)
    return buf.getvalue()


# ═══════════════════════════════════════════════════════════════════════════════
# Plotly Chart Helpers
# ═══════════════════════════════════════════════════════════════════════════════

COLOR_MAP    = {"Normal": "#00CC96", "Anomaly (IF)": "#FFA500", "CRITICAL": "#EF553B"}
SYMBOL_MAP   = {"Normal": "circle",  "Anomaly (IF)": "diamond", "CRITICAL": "x"}
SIZE_MAP     = {"Normal": 8,         "Anomaly (IF)": 12,        "CRITICAL": 16}
CLUSTER_COL  = {"Below Avg": "#EF553B", "Normal": "#FFA15A", "High Perf": "#00CC96"}


def fig_anomaly(df):
    fig = make_subplots(rows=2, cols=2,
        subplot_titles=["📈 Performance Ratio & Anomaly Detection",
                        "🌡 Irradiation vs PV Yield",
                        "📊 IF Anomaly Score Timeline",
                        "🔥 System Loss vs Temperature"],
        vertical_spacing=0.15, horizontal_spacing=0.1)

    fig.add_trace(go.Scatter(x=df["Statistical Period"], y=df["PR_3d_MA"],
        mode="lines", name="3-Day MA", line=dict(color=ACCENT, width=2)), row=1, col=1)
    for st in ["Normal", "Anomaly (IF)", "CRITICAL"]:
        m = df["Status"] == st
        if m.any():
            fig.add_trace(go.Scatter(x=df[m]["Statistical Period"], y=df[m]["Performance Ratio(%)"],
                mode="markers", name=st,
                marker=dict(color=COLOR_MAP[st], size=SIZE_MAP[st], symbol=SYMBOL_MAP[st],
                            line=dict(width=1.5, color="white"))), row=1, col=1)
    for st in ["Normal","Anomaly (IF)","CRITICAL"]:
        m = df["Status"] == st
        if m.any():
            fig.add_trace(go.Scatter(x=df[m]["Global Irradiation (kWh/?)"], y=df[m]["PV Yield (kWh)"],
                mode="markers", name=st, showlegend=False,
                marker=dict(color=COLOR_MAP[st], size=10, symbol=SYMBOL_MAP[st],
                            line=dict(width=1, color="white"))), row=1, col=2)
    bar_colors = [COLOR_MAP.get(s, ACCENT) for s in df["Status"]]
    fig.add_trace(go.Bar(x=df["Statistical Period"], y=df["IF_Anomaly_Score"],
        name="IF Score", marker_color=bar_colors), row=2, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="orange",
                  annotation_text="Anomaly Threshold", row=2, col=1)
    fig.add_trace(go.Scatter(x=df["Average Temperature(?C)"], y=df["System_Loss(kWh)"],
        mode="markers", name="Loss vs Temp", showlegend=False,
        marker=dict(color=[COLOR_MAP.get(s, ACCENT) for s in df["Status"]], size=10,
                    line=dict(width=1, color="white"))), row=2, col=2)
    fig.update_layout(height=680, template=DARK,
        title=dict(text="🔧 Anomaly Detection Dashboard", font=dict(size=16)),
        legend=dict(orientation="h", y=1.05, x=0))
    return fig


def fig_ml(df_ml, feat_imp, r2, mae):
    target = "Performance Ratio(%)"
    pred_df = df_ml.dropna(subset=["PR_Predicted"])
    fig = make_subplots(rows=2, cols=2,
        subplot_titles=["🎯 Actual vs Predicted PR",
                        "📊 Feature Importance",
                        "📉 Prediction Residuals",
                        "🌡 Actual vs Predicted Scatter"],
        vertical_spacing=0.15)
    fig.add_trace(go.Scatter(x=pred_df["Statistical Period"], y=pred_df[target],
        mode="lines+markers", name="Actual PR", line=dict(color="#00CC96", width=2),
        marker=dict(size=6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=pred_df["Statistical Period"], y=pred_df["PR_Predicted"],
        mode="lines+markers", name="Predicted PR",
        line=dict(color="#FFA500", width=2, dash="dash"),
        marker=dict(size=6, symbol="diamond")), row=1, col=1)
    fig.add_trace(go.Bar(y=feat_imp["Feature"], x=feat_imp["Importance"], orientation="h",
        marker_color=px.colors.sequential.Viridis[::-1][:len(feat_imp)],
        name="Importance"), row=1, col=2)
    fig.add_trace(go.Bar(x=pred_df["Statistical Period"], y=pred_df["Prediction_Error"],
        name="Residual",
        marker_color=["#00CC96" if e >= 0 else "#EF553B" for e in pred_df["Prediction_Error"]]),
        row=2, col=1)
    y_true = pred_df[target]
    y_pred = pred_df["PR_Predicted"]
    mn, mx = y_true.min(), y_true.max()
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers",
        marker=dict(color=pred_df["Prediction_Error"].abs(), colorscale="RdYlGn_r", size=9, showscale=True,
                    colorbar=dict(title="|Error|", x=1.02, len=0.45)),
        name="Pred vs Actual"), row=2, col=2)
    fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines",
        line=dict(color="white", dash="dash"), name="Perfect"), row=2, col=2)
    fig.update_layout(height=700, template=DARK,
        title=dict(text=f"🤖 ML Forecast | R²={r2:.4f} | MAE={mae:.3f}%", font=dict(size=16)))
    return fig


def fig_degradation(df_deg, slope):
    fig = make_subplots(rows=2, cols=2,
        subplot_titles=["📈 PR Trend + SG Smoothing",
                        "🏷 K-Means Efficiency Clusters",
                        "⚡ Daily System Loss",
                        "☀️ Irradiance Utilization"],
        vertical_spacing=0.18, horizontal_spacing=0.12)
    fig.add_trace(go.Scatter(x=df_deg["Statistical Period"], y=df_deg["Performance Ratio(%)"],
        mode="markers", name="Daily PR", marker=dict(color=ACCENT, size=7, opacity=0.8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_deg["Statistical Period"], y=df_deg["PR_Smooth"],
        mode="lines", name="SG Smooth", line=dict(color="#00CC96", width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_deg["Statistical Period"], y=df_deg["PR_Trend"],
        mode="lines", name=f"Trend ({slope:+.4f}%/d)", line=dict(color="#FF6B6B", width=2, dash="dot")),
        row=1, col=1)
    for label, color in CLUSTER_COL.items():
        m = df_deg["Cluster_Label"] == label
        if m.any():
            fig.add_trace(go.Scatter(x=df_deg[m]["Irradiance_Utilization(%)"],
                y=df_deg[m]["Performance Ratio(%)"], mode="markers",
                name=label, marker=dict(color=color, size=12, line=dict(color="white", width=1))),
                row=1, col=2)
    loss_vals = df_deg["System_Loss(kWh)"]
    q75 = loss_vals.quantile(0.75); mu = loss_vals.mean()
    lc  = ["#EF553B" if v > q75 else "#FFA15A" if v > mu else "#FFD580" for v in loss_vals]
    fig.add_trace(go.Bar(x=df_deg["Statistical Period"], y=loss_vals,
        name="System Loss", marker_color=lc), row=2, col=1)
    fig.add_hline(y=mu, line_dash="dash", line_color="orange",
                  annotation_text=f"Mean: {mu:,.0f} kWh", row=2, col=1)
    irr_util = df_deg["Irradiance_Utilization(%)"]
    fig.add_trace(go.Scatter(x=df_deg["Statistical Period"], y=irr_util,
        mode="lines+markers", fill="tozeroy", fillcolor="rgba(99,110,250,0.12)",
        line=dict(color=ACCENT, width=2), name="Irr. Util"), row=2, col=2)
    fig.add_hline(y=irr_util.mean(), line_dash="dash", line_color="#00CC96",
                  annotation_text=f"Mean: {irr_util.mean():.1f}%", row=2, col=2)
    fig.update_layout(height=720, template=DARK,
        title=dict(text=f"📉 Degradation & Efficiency | Trend: {slope:+.4f}%/day", font=dict(size=16)))
    return fig


def fig_power_curve(df_pw, x_line, y_line, r2_pw):
    fig = make_subplots(rows=2, cols=2,
        subplot_titles=["⚡ Power Curve (Irradiation vs Yield)",
                        "📊 Actual vs Expected Yield",
                        "🌡 Peak Power vs Temperature",
                        "📈 Specific Yield Timeline"],
        vertical_spacing=0.15)
    fig.add_trace(go.Scatter(x=df_pw["Global Irradiation (kWh/?)"], y=df_pw["PV Yield (kWh)"],
        mode="markers",
        marker=dict(color=df_pw["Performance Ratio(%)"], colorscale="RdYlGn", size=10,
                    showscale=True, colorbar=dict(title="PR %", x=0.46, len=0.5)),
        name="Daily Data"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_line, y=y_line, mode="lines",
        line=dict(color="#FFA500", width=2, dash="dash"),
        name=f"Fit R²={r2_pw:.3f}"), row=1, col=1)
    fig.add_trace(go.Bar(x=df_pw["Statistical Period"], y=df_pw["PV Yield (kWh)"],
        name="Actual", marker_color="#00CC96"), row=1, col=2)
    fig.add_trace(go.Scatter(x=df_pw["Statistical Period"], y=df_pw["Expected_Yield"],
        mode="lines+markers", name="Expected", line=dict(color="#FFA500", dash="dot")), row=1, col=2)
    fig.add_trace(go.Scatter(x=df_pw["Average Temperature(?C)"], y=df_pw["Peak Power (kW)"],
        mode="markers+text", text=df_pw["Statistical Period"].dt.strftime("%d"),
        textposition="top center", marker=dict(color="#AB63FA", size=9),
        name="Peak Power"), row=2, col=1)
    fig.add_trace(go.Scatter(x=df_pw["Statistical Period"], y=df_pw["Specific_Yield"],
        mode="lines+markers", fill="tozeroy", line=dict(color="#19D3F3", width=2),
        name="Specific Yield"), row=2, col=2)
    fig.add_hline(y=df_pw["Specific_Yield"].mean(), line_dash="dash", line_color="orange",
                  annotation_text=f"Mean: {df_pw['Specific_Yield'].mean():.3f}", row=2, col=2)
    fig.update_layout(height=720, template=DARK,
        title=dict(text="⚡ Power Curve & Yield Analysis", font=dict(size=16)))
    return fig


def fig_kpi(df, df_pw):
    fig = make_subplots(rows=1, cols=3,
        specs=[[{"type":"indicator"},{"type":"indicator"},{"type":"indicator"}]])
    avg_pr   = df["Performance Ratio(%)"].mean()
    anom_pct = (df["Status"] != "Normal").sum() / len(df) * 100
    spec_y   = df_pw["Specific_Yield"].mean() if "Specific_Yield" in df_pw.columns else 0

    fig.add_trace(go.Indicator(mode="gauge+number+delta", value=avg_pr,
        delta={"reference": 90, "valueformat": ".2f"}, title={"text": "Avg PR (%)"},
        gauge={"axis":{"range":[80,100]}, "bar":{"color":"#00CC96"},
               "threshold":{"line":{"color":"red","width":3},"thickness":0.75,"value":88},
               "steps":[{"range":[80,86],"color":"#3D1A1A"},{"range":[86,92],"color":"#3D3D1A"},
                        {"range":[92,100],"color":"#1A3D1A"}]}), row=1, col=1)
    fig.add_trace(go.Indicator(mode="gauge+number", value=spec_y,
        title={"text": "Specific Yield (kWh/kWp)"},
        gauge={"axis":{"range":[3,8]}, "bar":{"color":ACCENT},
               "steps":[{"range":[3,4.5],"color":"#1A1A3D"},{"range":[4.5,6],"color":"#1A2A3D"},
                        {"range":[6,8],"color":"#1A3D3D"}]}), row=1, col=2)
    fig.add_trace(go.Indicator(mode="gauge+number", value=anom_pct,
        number={"suffix":"%"}, title={"text": "Anomaly Rate"},
        gauge={"axis":{"range":[0,30]},
               "bar":{"color":"#E67E22" if anom_pct <= 15 else "#EF553B"},
               "steps":[{"range":[0,10],"color":"#1A3D1A"},{"range":[10,20],"color":"#3D3D1A"},
                        {"range":[20,30],"color":"#3D1A1A"}]}), row=1, col=3)
    fig.update_layout(height=320, template=DARK,
        title=dict(text="☀️ Engineering KPI Gauges", font=dict(size=15)))
    return fig


def fig_co2(df):
    co2_col = "CO? Avoided (t)"
    if co2_col not in df.columns:
        return None
    co2v = pd.to_numeric(df[co2_col].astype(str).str.replace(",",""), errors="coerce").fillna(0)
    co2_cum = co2v.cumsum()
    fig = make_subplots(rows=1, cols=2,
        subplot_titles=[f"CO₂ Avoided per Day (Total: {co2v.sum():.2f} t)",
                        "Cumulative CO₂ Avoided"])
    mu = co2v.mean()
    bar_cols = ["#2ECC71" if v >= mu else "#1E8449" for v in co2v]
    fig.add_trace(go.Bar(x=df["Statistical Period"], y=co2v, name="CO₂/day (t)",
        marker_color=bar_cols), row=1, col=1)
    fig.add_hline(y=mu, line_dash="dash", line_color="#F1C40F",
                  annotation_text=f"Mean: {mu:.3f} t/day", row=1, col=1)
    fig.add_trace(go.Scatter(x=df["Statistical Period"], y=co2_cum,
        mode="lines+markers", fill="tozeroy", fillcolor="rgba(39,174,96,0.18)",
        line=dict(color="#2ECC71", width=2.5), name="Cumulative"), row=1, col=2)
    fig.update_layout(height=380, template=DARK,
        title=dict(text="🌱 CO₂ Avoided Dashboard", font=dict(size=15)))
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# STREAMLIT UI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/sun.png", width=64)
        st.markdown("## ☀️ SOLARA")
        st.markdown("**Solar Operations & Loss Analysis with Real-time AI**")
        st.divider()
        uploaded = st.file_uploader(
            "📂 Upload Plant CSV", type=["csv"],
            help="Monthly plant data CSV file from solar monitoring system"
        )
        st.divider()
        st.markdown("**About**")
        st.caption(
            "SOLARA converts raw plant data into an AI-powered engineering intelligence "
            "dashboard. Modules: Anomaly Detection · PR Forecasting · Degradation Analysis · "
            "Power Curve · Carbon Impact · PDF Report"
        )
        st.caption("Stack: Streamlit · Plotly · scikit-learn · reportlab")

    # ── Header ───────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="background:linear-gradient(90deg,#0d1117 0%,#161b22 100%);
                border-bottom:1px solid #30363d;padding:20px 8px 14px 8px;margin-bottom:20px;">
        <h1 style="color:#58a6ff;margin:0;font-size:28px;">
            ☀️ SOLARA — Solar Intelligence Dashboard
        </h1>
        <p style="color:#8b949e;margin:4px 0 0 0;font-size:14px;">
            AI-Powered Engineering Analysis | Isolation Forest · Random Forest · K-Means
        </p>
    </div>
    """, unsafe_allow_html=True)

    if uploaded is None:
        # Welcome state
        st.info("👈 **Upload your monthly plant CSV file** in the sidebar to start analysis.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Module 1", "Data Ingestion",       "Feature Engineering")
        c2.metric("Module 2", "Anomaly Detection",    "Isolation Forest")
        c3.metric("Module 3", "PR Forecasting",       "Random Forest")
        c4.metric("Module 4", "Degradation",          "Savitzky-Golay")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Module 5", "Power Curve",          "Irr-to-Power")
        c2.metric("Module 6", "KPI Dashboard",        "Gauge Charts")
        c3.metric("Module 7", "Carbon Impact",        "Trees / km / kWh")
        c4.metric("Module 8", "PDF Report",           "Health Scorecard")

        st.markdown("""
        ---
        ### 📋 Expected CSV Columns
        | Column | Description |
        |--------|-------------|
        | `Statistical Period` | Date (daily) |
        | `Performance Ratio(%)` | Daily PR |
        | `PV Yield (kWh)` | Actual generation |
        | `Theoretical Yield (kWh)` | Expected generation |
        | `Global Irradiation (kWh/?)` | Irradiation |
        | `Average Temperature(?C)` | Ambient temperature |
        | `Total String Capacity (kWp)` | Installed capacity |
        | `Sun Hours (H)` | Peak sun hours |
        | `Peak Power (kW)` | Peak power |
        | ` Inverter Yield (kWh)` | Inverter output (leading space) |
        | `CO? Avoided (t)` | CO₂ avoided (optional) |
        """)
        return

    # ── Run pipeline ─────────────────────────────────────────────────────────
    with st.spinner("🔄 Loading & engineering features..."):
        try:
            df = load_and_engineer(uploaded)
        except Exception as e:
            st.error(f"❌ Failed to load CSV: {e}")
            return

    with st.spinner("🤖 Running anomaly detection..."):
        df = run_anomaly_detection(df)
        om_alerts = compute_om_signals(df)

    with st.spinner("🎯 Training Random Forest (Walk-Forward CV)..."):
        df_ml, feat_imp, mae, rmse, r2, avail = run_ml_forecast(df)

    with st.spinner("📉 Degradation & power curve analysis..."):
        df_deg, slope   = run_degradation(df)
        df_pw, x_line, y_line, r2_pw = run_power_curve(df)

    cap_kwp = df["Total String Capacity (kWp)"].mean()

    # ─────────────────────────────────────────────────────────────────────────
    # TOP KPI ROW
    # ─────────────────────────────────────────────────────────────────────────
    total_yield = df["PV Yield (kWh)"].sum()
    avg_pr      = df["Performance Ratio(%)"].mean()
    co2_col     = "CO? Avoided (t)"
    if co2_col in df.columns:
        co2_total = pd.to_numeric(df[co2_col].astype(str).str.replace(",",""), errors="coerce").fillna(0).sum()
    else:
        co2_total = total_yield * 0.000474
    anom_count  = (df["Status"] != "Normal").sum()
    crit_count  = (df["Status"] == "CRITICAL").sum()
    avg_loss    = df["System_Loss(kWh)"].mean()

    st.markdown('<div class="section-header">📊 Summary KPIs</div>', unsafe_allow_html=True)
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.metric("Total PV Yield",    f"{total_yield:,.0f} kWh")
    c2.metric("Avg PR",            f"{avg_pr:.2f}%",        delta=f"{avg_pr-90:.2f}% vs 90% target")
    c3.metric("CO₂ Avoided",       f"{co2_total:.2f} t")
    c4.metric("Anomaly Days",      f"{anom_count}",         delta=f"{crit_count} CRITICAL", delta_color="inverse")
    c5.metric("ML R² (Walk-Fwd)", f"{r2:.4f}",             delta=f"MAE {mae:.3f}%")
    c6.metric("PR Trend",          f"{slope:+.4f}%/day",    delta=f"{slope*30:+.2f}%/mo")

    st.divider()

    # ─────────────────────────────────────────────────────────────────────────
    # TABS
    # ─────────────────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "📥 Data",
        "🔍 Anomaly",
        "🤖 ML Forecast",
        "📉 Degradation",
        "⚡ Power Curve",
        "📊 KPI Dashboard",
        "🌱 Carbon",
        "🏥 Health Score",
        "📄 PDF Report",
    ])

    # ── TAB 1: DATA ──────────────────────────────────────────────────────────
    with tabs[0]:
        st.markdown('<div class="section-header">📥 MODULE 1 — Data Ingestion & Feature Engineering</div>',
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows Loaded",    len(df))
        c2.metric("Columns",        df.shape[1])
        c3.metric("Date Range",     f"{df['Statistical Period'].min().strftime('%d %b')} – "
                                    f"{df['Statistical Period'].max().strftime('%d %b %Y')}")

        st.markdown("**Engineered Features:** System_Loss · Yield_Ratio · Irradiance_Utilization · "
                    "Temp_Derating · Inverter_Efficiency · PR_3d_MA · PV_3d_MA")

        st.subheader("📋 Processed Data Preview")
        show_cols = ["Statistical Period","Performance Ratio(%)","PV Yield (kWh)",
                     "Theoretical Yield (kWh)","System_Loss(kWh)","Irradiance_Utilization(%)",
                     "Temp_Derating(%)","Global Irradiation (kWh/?)","Average Temperature(?C)"]
        show_cols = [c for c in show_cols if c in df.columns]
        st.dataframe(df[show_cols].style.format({
            "Performance Ratio(%)": "{:.2f}%",
            "PV Yield (kWh)": "{:,.0f}",
            "Theoretical Yield (kWh)": "{:,.0f}",
            "System_Loss(kWh)": "{:,.0f}",
            "Irradiance_Utilization(%)": "{:.2f}%",
            "Temp_Derating(%)": "{:+.2f}%",
            "Global Irradiation (kWh/?)": "{:.3f}",
            "Average Temperature(?C)": "{:.1f}°C",
        }), use_container_width=True, height=400)

    # ── TAB 2: ANOMALY ──────────────────────────────────────────────────────
    with tabs[1]:
        st.markdown('<div class="section-header">🔍 MODULE 2 — Anomaly Detection</div>',
                    unsafe_allow_html=True)
        c1,c2,c3 = st.columns(3)
        c1.metric("🟢 Normal",       (df["Status"]=="Normal").sum())
        c2.metric("🟠 Anomaly (IF)", (df["Status"]=="Anomaly (IF)").sum(), delta_color="inverse")
        c3.metric("🔴 CRITICAL",     crit_count, delta_color="inverse")

        st.plotly_chart(fig_anomaly(df), use_container_width=True)

        # Anomaly table
        anom_df = df[df["Status"] != "Normal"]
        if len(anom_df):
            st.subheader("📋 Anomaly Days Detail")
            disp = anom_df[["Statistical Period","Status","Performance Ratio(%)","System_Loss(kWh)","IF_Anomaly_Score","Root_Cause"]].copy()
            disp["Statistical Period"] = disp["Statistical Period"].dt.strftime("%d %b %Y")
            st.dataframe(disp.reset_index(drop=True), use_container_width=True)
        else:
            st.success("✅ No anomalous days detected.")

        # O&M Signals
        st.subheader("🔧 Advanced O&M Engineering Signals (5 Indicators)")
        if om_alerts:
            df_signals = pd.DataFrame(om_alerts)
            st.warning(f"⚠️ {len(om_alerts)} O&M signal(s) detected")
            st.dataframe(df_signals, use_container_width=True)
        else:
            st.success("✅ All 5 O&M signals clear — system in optimal condition.")

    # ── TAB 3: ML FORECAST ──────────────────────────────────────────────────
    with tabs[2]:
        st.markdown('<div class="section-header">🤖 MODULE 3 — PR Forecasting (Random Forest + Walk-Forward)</div>',
                    unsafe_allow_html=True)
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("MAE",  f"{mae:.4f}%")
        c2.metric("RMSE", f"{rmse:.4f}%")
        c3.metric("R²",   f"{r2:.4f}")
        c4.metric("Accuracy", f"{(1-mae/df['Performance Ratio(%)'].mean())*100:.2f}%")

        st.plotly_chart(fig_ml(df_ml, feat_imp, r2, mae), use_container_width=True)

        with st.expander("📊 Feature Importance Table"):
            st.dataframe(feat_imp.reset_index(drop=True), use_container_width=True)

    # ── TAB 4: DEGRADATION ──────────────────────────────────────────────────
    with tabs[3]:
        st.markdown('<div class="section-header">📉 MODULE 4 — Degradation & Efficiency Analysis</div>',
                    unsafe_allow_html=True)
        monthly_drift  = slope * 30
        annual_drift   = slope * 365
        c1,c2,c3 = st.columns(3)
        c1.metric("PR Trend (slope)", f"{slope:+.4f}%/day")
        c2.metric("Monthly Drift",    f"{monthly_drift:+.3f}%/mo")
        c3.metric("Annual (indicative)", f"{annual_drift:+.2f}%/yr",
                  help="Indicative only — based on ~1 month of data")

        st.plotly_chart(fig_degradation(df_deg, slope), use_container_width=True)

        with st.expander("⚠️ Note on Annualised Degradation"):
            st.warning("Annualised rate is **indicative only** from 1-month data. "
                       "Minimum 12 months required for statistically valid IEC 61724-1 rate.")

    # ── TAB 5: POWER CURVE ──────────────────────────────────────────────────
    with tabs[4]:
        st.markdown('<div class="section-header">⚡ MODULE 5 — Irradiance-to-Power Correlation</div>',
                    unsafe_allow_html=True)
        c1,c2,c3 = st.columns(3)
        c1.metric("Power Curve R²",      f"{r2_pw:.4f}")
        c2.metric("Avg Specific Yield",  f"{df_pw['Specific_Yield'].mean():.3f} kWh/kWp")
        c3.metric("Avg Yield Gap",       f"{df_pw['Yield_Gap_Pct'].mean():+.2f}%")
        st.plotly_chart(fig_power_curve(df_pw, x_line, y_line, r2_pw), use_container_width=True)

    # ── TAB 6: KPI DASHBOARD ────────────────────────────────────────────────
    with tabs[5]:
        st.markdown('<div class="section-header">📊 MODULE 6 — Engineering KPI Dashboard</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(fig_kpi(df, df_pw), use_container_width=True)

        # PR Timeline
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(x=df["Statistical Period"], y=df["Performance Ratio(%)"],
            mode="lines+markers", fill="tozeroy", fillcolor="rgba(0,204,150,0.12)",
            line=dict(color="#00CC96", width=2), name="PR Daily"))
        fig_pr.add_trace(go.Scatter(x=df["Statistical Period"], y=df["PR_3d_MA"],
            mode="lines", line=dict(color="#FFA500", width=2, dash="dash"), name="3-Day MA"))
        fig_pr.add_hline(y=avg_pr, line_dash="dot", line_color=ACCENT,
                         annotation_text=f"Mean: {avg_pr:.2f}%")
        fig_pr.update_layout(height=350, template=DARK,
            title="📅 PR Timeline with 3-Day Moving Average",
            xaxis_title="Date", yaxis_title="Performance Ratio (%)")
        st.plotly_chart(fig_pr, use_container_width=True)

        # Inverter loss
        if "Inverter_Loss(kWh)" in df.columns:
            inv_loss = df["Inverter_Loss(kWh)"].fillna(0)
            inv_mu   = inv_loss.mean()
            inv_q75  = inv_loss.quantile(0.75)
            inv_cols = ["#EF553B" if v > inv_q75 else "#FFA500" if v > inv_mu else "#FFA15A" for v in inv_loss]
            fig_inv  = go.Figure(go.Bar(x=df["Statistical Period"], y=inv_loss,
                marker_color=inv_cols, name="Inverter Loss"))
            fig_inv.add_hline(y=inv_mu, line_dash="dash", line_color="#FFA500",
                              annotation_text=f"Mean: {inv_mu:.1f} kWh/day")
            fig_inv.update_layout(height=320, template=DARK,
                title=f"🔋 Inverter Loss | Total: {inv_loss.sum():,.0f} kWh | Max: {inv_loss.max():.1f} kWh",
                xaxis_title="Date", yaxis_title="Inverter Loss (kWh)")
            st.plotly_chart(fig_inv, use_container_width=True)

    # ── TAB 7: CARBON ───────────────────────────────────────────────────────
    with tabs[6]:
        st.markdown('<div class="section-header">🌱 MODULE 7 — Carbon Impact Cards</div>',
                    unsafe_allow_html=True)

        trees_eq = int(co2_total * 45)
        car_km   = int(co2_total * 4300)
        bulb_yrs = int(co2_total * 1_000_000 / 0.1 / 0.233 / 8760)

        st.markdown(f"### 🌍 {total_yield:,.0f} kWh generated this period avoided **{co2_total:.2f} tonnes CO₂**")
        c1,c2,c3 = st.columns(3)
        with c1:
            st.markdown(f"""
            <div class="carbon-card" style="border-top:4px solid #2ECC71;">
                <div class="carbon-value" style="color:#2ECC71;">🌳 {trees_eq:,}</div>
                <div class="carbon-label">Trees planted equivalent</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="carbon-card" style="border-top:4px solid #3498DB;">
                <div class="carbon-value" style="color:#3498DB;">🚗 {car_km//1000:,}K</div>
                <div class="carbon-label">km of car travel avoided</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="carbon-card" style="border-top:4px solid #F39C12;">
                <div class="carbon-value" style="color:#F39C12;">💡 {bulb_yrs:,}</div>
                <div class="carbon-label">years of 100W bulb off</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("")
        fig_c = fig_co2(df)
        if fig_c:
            st.plotly_chart(fig_c, use_container_width=True)
        else:
            st.info("CO₂ column not found in CSV — calculated from yield (0.474 kgCO₂/kWh).")

    # ── TAB 8: HEALTH SCORECARD ──────────────────────────────────────────────
    with tabs[7]:
        st.markdown('<div class="section-header">🏥 MODULE 8 — Health Scorecard & O&M Action Plan</div>',
                    unsafe_allow_html=True)

        theo_mean = df["Theoretical Yield (kWh)"].mean()
        health = min(100, max(0,
            avg_pr * 0.5 + (1 - anom_count/len(df)) * 30 + (1 - avg_loss/theo_mean) * 20))
        health_label = "Excellent" if health >= 90 else "Good" if health >= 80 else "Needs Attention"
        health_color = "#2ECC71" if health >= 90 else "#F39C12" if health >= 80 else "#E74C3C"

        st.markdown(f"""
        <div style="text-align:center;padding:24px;background:#161b22;border-radius:16px;
                    border:2px solid {health_color};margin-bottom:20px;">
            <div style="font-size:56px;font-weight:800;color:{health_color};">{health:.0f}<span style="font-size:24px;">/100</span></div>
            <div style="font-size:18px;color:{health_color};font-weight:600;">{health_label}</div>
            <div style="color:#8b949e;font-size:13px;margin-top:6px;">Overall Plant Health Score</div>
        </div>
        """, unsafe_allow_html=True)

        # Scorecard table
        def badge(result):
            cls = {"PASS":"badge-pass","WATCH":"badge-watch","ACTION":"badge-action",
                   "Excellent":"badge-pass","Good":"badge-watch","Needs Attention":"badge-action"}.get(result,"badge-watch")
            return f'<span class="{cls}">{result}</span>'

        scorecard = [
            ("Avg Performance Ratio",  f"{avg_pr:.2f}%",      "> 90% = Good",  "PASS" if avg_pr >= 90 else "WATCH"),
            ("Anomaly Days",           f"{anom_count} ({anom_count/len(df)*100:.0f}%)", "< 15% = OK", "PASS" if anom_count/len(df) < 0.15 else "WATCH"),
            ("CRITICAL Days",          f"{crit_count} days",   "0 = Perfect",   "PASS" if crit_count == 0 else "ACTION"),
            ("Avg System Loss",        f"{avg_loss:,.0f} kWh/day", f"< {theo_mean*0.10:,.0f} = Good", "PASS" if avg_loss < theo_mean * 0.10 else "WATCH"),
            ("ML Forecast R²",         f"{r2:.4f}",            "> 0.90 = OK",   "PASS" if r2 >= 0.90 else "WATCH"),
            ("PR Trend",               f"{slope:+.4f}%/day",   ">= 0 = Good",   "PASS" if slope >= 0 else "WATCH"),
        ]
        html_rows = "".join(
            f"<tr><td style='padding:10px 16px;color:#e6edf3'>{m}</td>"
            f"<td style='padding:10px 16px;color:#58a6ff;font-weight:700'>{v}</td>"
            f"<td style='padding:10px 16px;color:#8b949e'>{b}</td>"
            f"<td style='padding:10px 16px'>{badge(r)}</td></tr>"
            for m, v, b, r in scorecard
        )
        st.markdown(f"""
        <table style="width:100%;border-collapse:collapse;background:#161b22;border-radius:10px;overflow:hidden;margin-bottom:20px;">
            <thead>
                <tr style="background:#1f6feb;">
                    <th style="padding:12px 16px;text-align:left;color:white">Metric</th>
                    <th style="padding:12px 16px;text-align:left;color:white">Value</th>
                    <th style="padding:12px 16px;text-align:left;color:white">Benchmark</th>
                    <th style="padding:12px 16px;text-align:left;color:white">Result</th>
                </tr>
            </thead>
            <tbody>{html_rows}</tbody>
        </table>
        """, unsafe_allow_html=True)

        # O&M Action Plan
        st.subheader("🔧 O&M Maintenance Action Plan")
        actions = []
        if crit_count > 0:
            crit_dates = ", ".join(df[df["Status"]=="CRITICAL"]["Statistical Period"].dt.strftime("%d %b").tolist())
            actions.append({"Priority":"🔴 CRITICAL","Timeline":"Within 24h",
                            "Action":"IV Curve Tracing + Thermal Imaging + MPPT log check",
                            "Days Affected": crit_dates})
        anom_if = df[df["Status"]=="Anomaly (IF)"]
        if len(anom_if):
            anom_dates = ", ".join(anom_if["Statistical Period"].dt.strftime("%d %b").tolist())
            actions.append({"Priority":"🟠 HIGH","Timeline":"Within 3 days",
                            "Action":"Review Inverter logs + verify irradiation via Pyranometer",
                            "Days Affected": anom_dates})
        actions += [
            {"Priority":"🟡 MEDIUM","Timeline":"Monthly",
             "Action":"Evaluate soiling ratio + schedule panel cleaning","Days Affected":"Ongoing"},
            {"Priority":"🔵 LOW","Timeline":"Quarterly",
             "Action":f"Retrain ML model (current R²={r2:.4f}). Update seasonal baseline.","Days Affected":"All data"},
            {"Priority":"⚪ ROUTINE","Timeline":"Annually",
             "Action":"Assess 12-month degradation vs IEC 61724-1 (-1%/yr threshold)","Days Affected":"Full year"},
        ]
        st.dataframe(pd.DataFrame(actions), use_container_width=True, hide_index=True)

    # ── TAB 9: PDF REPORT ───────────────────────────────────────────────────
    with tabs[8]:
        st.markdown('<div class="section-header">📄 MODULE 9 — PDF Engineering Report</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        **Report Contents:**
        - Cover page with KPI summary
        - Anomaly detection table + root cause
        - 5 O&M Engineering signals
        - ML model performance metrics + feature importance
        - Carbon impact cards (Trees / Car km / Light bulb)
        - Health scorecard
        - O&M Action Plan by priority
        """)

        if st.button("🚀 Generate PDF Report", type="primary", use_container_width=True):
            with st.spinner("📄 Building PDF report..."):
                try:
                    pdf_bytes = generate_pdf(
                        df, df_ml, feat_imp, mae, rmse, r2,
                        slope, df_deg, df_pw, r2_pw, om_alerts, cap_kwp
                    )
                    st.success(f"✅ PDF generated successfully! ({len(pdf_bytes)//1024} KB)")
                    st.download_button(
                        label="⬇️ Download PDF Report",
                        data=pdf_bytes,
                        file_name=f"SOLARA_Report_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                except Exception as e:
                    st.error(f"❌ PDF generation failed: {e}")
                    st.exception(e)


if __name__ == "__main__":
    main()
