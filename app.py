"""
app.py  -  Developer Salary Negotiator  (Streamlit)
Launch:  streamlit run app.py
"""
import os, sys
import joblib, numpy as np, pandas as pd, streamlit as st

sys.path.insert(0, os.path.dirname(__file__))
from src.utils import (
    format_currency, format_lpa, negotiation_tips, india_negotiation_tips,
    percentile_label, salary_range, salary_range_lpa,
)

st.set_page_config(page_title="Developer Salary Negotiator", page_icon="💼", layout="wide", initial_sidebar_state="collapsed")

# ── Theme state ───────────────────────────────────────────────────────────────
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

def toggle_theme():
    st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"

is_light = st.session_state.theme == "light"

# ── CSS (shared + theme-specific) ─────────────────────────────────────────────
BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif}
.hero-banner{background:#141415;border:1px solid #232326;border-radius:20px;padding:2.4rem 2rem;margin-bottom:1.5rem;text-align:center}
.hero-banner h1{font-family:'Fraunces',serif;font-size:2.4rem;font-weight:700;color:#fff;margin:0;text-shadow:0 0 30px rgba(255,255,255,0.2)}
.hero-banner p{font-size:1.05rem;color:#9a9aa2;margin:.5rem 0 0}
.hero-india{background:#141415 !important}
.stButton>button{background:#e8e8ea!important;color:#0a0a0b!important;border:none!important;border-radius:10px!important;font-weight:700!important;padding:.6rem 2rem!important;font-size:1rem!important;transition:transform .15s ease,box-shadow .15s ease!important;box-shadow:0 4px 15px rgba(255,255,255,0.08)!important}
.stButton>button:hover{transform:translateY(-2px)!important;box-shadow:0 8px 25px rgba(255,255,255,0.15)!important}
.chart-label{font-size:.78rem;margin-top:-.5rem}
/* Theme toggle button override */
.theme-btn button{background:none!important;box-shadow:none!important;padding:.4rem .8rem!important;font-size:1.3rem!important;border:1px solid rgba(128,128,128,0.3)!important;border-radius:10px!important;min-height:0!important}
.theme-btn button:hover{transform:none!important;box-shadow:none!important;opacity:.8!important}
"""

DARK_CSS = """
.stApp{background:#0a0a0b;color:#e8e8ea}
.theme-btn button{color:#e8e8ea!important}
.glass-card{background:#141415;border:1px solid #232326;border-radius:16px;padding:1.6rem 1.8rem;margin-bottom:1rem}
.metric-card{background:#141415;border:1px solid #232326;border-radius:16px;padding:1.4rem 1.6rem;text-align:center;margin-bottom:1rem}
.metric-card .label{font-size:.78rem;color:#7d7d86;text-transform:uppercase;letter-spacing:1px;font-weight:600}
.metric-card .value{font-family:'Fraunces',serif;font-size:2rem;font-weight:700;color:#fff;line-height:1.1;text-shadow:0 0 24px rgba(255,255,255,0.25)}
.metric-card .sub{font-size:.85rem;color:#8d8d96;margin-top:.25rem}
.metric-card-india{background:#141415!important;border:1px solid #232326!important}
.metric-card-india .value{color:#fff!important}
.section-header{font-family:'Fraunces',serif;font-size:1.15rem;font-weight:700;color:#fff;border-left:3px solid #e8e8ea;padding-left:.7rem;margin:1.2rem 0 .8rem}
.tip-card{background:#141415;border-left:3px solid #e8e8ea;border-radius:0 10px 10px 0;padding:.7rem 1rem;margin-bottom:.5rem;font-size:.9rem;color:#c4c4ca}
.chart-label{color:#7d7d86}
div[data-testid="stSlider"]>label{color:#9a9aa2!important}
div[data-testid="stSelectbox"] label{color:#9a9aa2!important}
.stMultiSelect>label,.stRadio>label{color:#9a9aa2!important}
div[data-baseweb="select"]>div{background:#1b1b1d!important;border:1px solid #2a2a2e!important;border-radius:12px!important}
div[data-testid="stAlert"]{background:#141415!important;border:1px solid #232326!important;color:#c4c4ca!important}
hr{border-color:#232326!important}
.stSpinner{color:#e8e8ea!important}
"""

LIGHT_CSS = """
.stApp{background:linear-gradient(135deg,#e8edf5 0%,#dce4f0 40%,#d0daea 100%);color:#1e293b}
.glass-card{background:rgba(255,255,255,0.7);border:1px solid rgba(26,115,232,0.15);border-radius:16px;padding:1.6rem 1.8rem;backdrop-filter:blur(10px);margin-bottom:1rem;color:#1e293b}
.metric-card{background:linear-gradient(135deg,rgba(26,115,232,0.08),rgba(106,13,173,0.06));border:1px solid rgba(255,255,255,0.12);border-radius:16px;padding:1.4rem 1.6rem;text-align:center;margin-bottom:1rem}
.metric-card .label{font-size:.78rem;color:#475569;text-transform:uppercase;letter-spacing:1px}
.metric-card .value{font-size:2rem;font-weight:800;color:#1a56db;line-height:1.1}
.metric-card .sub{font-size:.85rem;color:#64748b;margin-top:.25rem}
.metric-card-india{background:linear-gradient(135deg,rgba(230,81,0,0.08),rgba(255,111,0,0.06))!important;border:1px solid rgba(230,81,0,0.25)!important}
.metric-card-india .value{color:#c75000!important}
.section-header{font-size:1.1rem;font-weight:700;color:#1a56db;border-left:3px solid #1a73e8;padding-left:.7rem;margin:1.2rem 0 .8rem}
.tip-card{background:rgba(26,115,232,0.06);border-left:3px solid #1a73e8;border-radius:0 10px 10px 0;padding:.7rem 1rem;margin-bottom:.5rem;font-size:.9rem;color:#334155}
.chart-label{color:#64748b}
div[data-testid="stSlider"]>label{color:#475569!important}
div[data-testid="stSelectbox"] label{color:#475569!important}
.stMultiSelect>label,.stRadio>label{color:#475569!important}
.stRadio div[role="radiogroup"] label p,.stRadio div[role="radiogroup"] label span,.stRadio div[role="radiogroup"] label{color:#1e293b!important}
.stCheckbox label span{color:#1e293b!important}
div[data-testid="stMarkdownContainer"] p,div[data-testid="stMarkdownContainer"] span{color:#1e293b}
hr{border-color:rgba(0,0,0,0.08)!important}
.stSpinner{color:#1a73e8!important}

/* --- OVERRIDES FOR LIGHT MODE --- */
/* Lighter Hero Banner */
.hero-banner{background:linear-gradient(120deg,#e0e7ff 0%,#dbeafe 50%,#f3e8ff 100%) !important;box-shadow:0 8px 32px rgba(59,130,246,0.1) !important}
.hero-banner h1{color:#1e3a8a !important}
.hero-banner p{color:#334155 !important}
.hero-india{background:linear-gradient(120deg,#ffedd5 0%,#ffedd5 40%,#dbeafe 100%) !important}

/* Lighter Buttons */
.stButton>button{background:linear-gradient(135deg,#60a5fa,#818cf8)!important;color:#ffffff!important;box-shadow:0 4px 15px rgba(59,130,246,0.15)!important}
.stButton>button:hover{box-shadow:0 8px 25px rgba(59,130,246,0.25)!important;transform:translateY(-2px)!important}

/* Light Translucent Blue for Dropdowns & Inputs */
div[data-baseweb="select"] {
    background-color: transparent !important;
}
div[data-baseweb="select"] > div {
    background-color: rgba(219, 234, 254, 0.65) !important;
    border-color: rgba(30, 41, 59, 0.15) !important;
}
div[data-baseweb="select"] span {
    color: #1e293b !important;
}
ul[role="listbox"] {background-color:rgba(219, 234, 254, 0.95) !important; border:1px solid rgba(30, 41, 59, 0.15) !important;}
ul[role="listbox"] li {color:#1e293b !important; background-color:transparent !important;}
ul[role="listbox"] li:hover {background-color:rgba(191, 219, 254, 0.8) !important;}

/* Checkboxes */
div[data-baseweb="checkbox"] > div {
    background-color: rgba(219, 234, 254, 0.65) !important;
    border-color: rgba(30, 41, 59, 0.15) !important;
}
div[data-baseweb="checkbox"] input:checked + div {
    background-color: #1a73e8 !important;
    border-color: #1a73e8 !important;
}

/* Static Table Styling (Light Translucent Blue Background) */
div[data-testid="stTable"] {
    background-color: rgba(219, 234, 254, 0.65) !important;
    border-radius: 12px;
    padding: 6px;
    border: 1px solid rgba(30, 41, 59, 0.1) !important;
}
div[data-testid="stTable"] table {
    background-color: transparent !important;
    margin-bottom: 0px !important;
}
div[data-testid="stTable"] th, div[data-testid="stTable"] td {
    color: #1e293b !important;
    border: none !important;
}
div[data-testid="stTable"] thead tr {
    background-color: rgba(191, 219, 254, 0.8) !important;
}
div[data-testid="stTable"] tbody tr {
    background-color: transparent !important;
}
/* Hide table index column */
div[data-testid="stTable"] table tbody th {
    display: none !important;
}
div[data-testid="stTable"] table thead th:first-child {
    display: none !important;
}

/* Vega-Lite Chart Styling (Light Translucent Blue Background & Dark Text/Grid Lines) */
div[data-testid="stVegaLiteChart"] {
    background-color: rgba(219, 234, 254, 0.65) !important;
    border-radius: 12px;
    padding: 12px;
    border: 1px solid rgba(30, 41, 59, 0.1) !important;
}
div[data-testid="stVegaLiteChart"] svg {
    background: transparent !important;
}
div[data-testid="stVegaLiteChart"] svg rect.background {
    fill: transparent !important;
}
div[data-testid="stVegaLiteChart"] svg text {
    fill: #1e293b !important;
    font-family: 'Inter', sans-serif !important;
}
div[data-testid="stVegaLiteChart"] svg line {
    stroke: rgba(30, 41, 59, 0.15) !important;
}
div[data-testid="stVegaLiteChart"] svg path {
    stroke: rgba(30, 41, 59, 0.2) !important;
}
/* -------------------------------- */
"""

theme_css = LIGHT_CSS if is_light else DARK_CSS
st.markdown(f"<style>{BASE_CSS}\n{theme_css}</style>", unsafe_allow_html=True)

# ── Load Models ───────────────────────────────────────────────────────────────
BASE = os.path.dirname(__file__)

@st.cache_resource(show_spinner="Loading Global model ...")
def load_global():
    p = joblib.load(os.path.join(BASE, "models/salary_equity_pipeline.pkl"))
    m = joblib.load(os.path.join(BASE, "models/salary_meta.pkl"))
    f = joblib.load(os.path.join(BASE, "models/feature_names.pkl"))
    return p, m, f

@st.cache_resource(show_spinner="Loading India model ...")
def load_india():
    p = joblib.load(os.path.join(BASE, "models/india_salary_pipeline.pkl"))
    m = joblib.load(os.path.join(BASE, "models/india_salary_meta.pkl"))
    f = joblib.load(os.path.join(BASE, "models/india_feature_names.pkl"))
    return p, m, f

try:
    global_pipeline, global_meta, global_feat = load_global()
    global_ok = True
except FileNotFoundError:
    global_ok = False

try:
    india_pipeline, india_meta, india_feat = load_india()
    india_ok = True
except FileNotFoundError:
    india_ok = False

# ── Top Bar: Market Toggle + Theme Toggle ────────────────────────────────────
top_left, top_right = st.columns([4, 1])
with top_left:
    market = st.radio(
        "Choose Market",
        ["🌍 Global (USD)", "🇮🇳 India (INR)"],
        horizontal=True,
        label_visibility="collapsed",
    )
with top_right:
    icon = "☀️" if not is_light else "🌙"
    st.markdown('<div class="theme-btn">', unsafe_allow_html=True)
    st.button(f"{icon} {'Light' if not is_light else 'Dark'}", on_click=toggle_theme, key="theme_toggle")
    st.markdown('</div>', unsafe_allow_html=True)
is_india = "India" in market

# ── Hero Banner ───────────────────────────────────────────────────────────────
if is_india:
    st.markdown("""
    <div class="hero-banner hero-india">
      <h1>🇮🇳 India Salary Negotiator</h1>
      <p>AI-powered compensation analysis trained on 32,000+ Indian job postings</p>
    </div>""", unsafe_allow_html=True)
    if not india_ok:
        st.error("India model not found. Run `python train_india_model.py` first.")
        st.stop()
else:
    st.markdown("""
    <div class="hero-banner">
      <h1>💼 Developer Salary Negotiator</h1>
      <p>AI-powered compensation analysis trained on real Glassdoor market data</p>
    </div>""", unsafe_allow_html=True)
    if not global_ok:
        st.error("Global model not found. Run `python train_model.py` first.")
        st.stop()

left, right = st.columns([1, 1.1], gap="large")

# ══════════════════════════════════════════════════════════════════════════════
#  INDIA MODE
# ══════════════════════════════════════════════════════════════════════════════
if is_india:
    with left:
        st.markdown('<div class="section-header">🧑‍💻 Your Profile</div>', unsafe_allow_html=True)

        in_seniority = st.selectbox("Seniority Level", ["Junior", "Mid", "Senior"], index=1, key="in_sen")
        in_region = st.selectbox("City / Region", [
            "Bengaluru", "Hyderabad", "Chennai", "Pune", "Mumbai",
            "Delhi NCR", "Kolkata", "Ahmedabad", "Jaipur", "Remote", "Other"
        ], index=0, key="in_reg")
        in_exp = st.slider("Years of Experience", 0, 25, 3, key="in_exp")
        in_rating = st.slider("Company Rating", 1.0, 5.0, 3.8, 0.1, key="in_rat")

        st.markdown('<div class="section-header">🛠 Technical Skills</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            sk_py   = int(st.checkbox("🐍 Python", True, key="in_py"))
            sk_java = int(st.checkbox("☕ Java", False, key="in_java"))
            sk_react= int(st.checkbox("⚛️ React", False, key="in_react"))
        with c2:
            sk_aws  = int(st.checkbox("☁️ AWS", False, key="in_aws"))
            sk_sql  = int(st.checkbox("🗄️ SQL", True, key="in_sql"))
            sk_dock = int(st.checkbox("🐳 Docker/K8s", False, key="in_dock"))
        with c3:
            sk_ml   = int(st.checkbox("🤖 ML/AI", False, key="in_ml"))
            sk_js   = int(st.checkbox("📜 JavaScript", False, key="in_js"))
            sk_excel= int(st.checkbox("📊 Excel/BI", False, key="in_excel"))

        predict_btn = st.button("🚀 Predict My CTC", type="primary", use_container_width=True, key="in_btn")

    input_df = pd.DataFrame([{
        "avg_exp": float(in_exp), "rating": in_rating,
        "region": in_region, "seniority": in_seniority,
        "skill_python": sk_py, "skill_java": sk_java, "skill_react": sk_react,
        "skill_aws": sk_aws, "skill_sql": sk_sql, "skill_docker": sk_dock,
        "skill_machine_learning": sk_ml, "skill_javascript": sk_js, "skill_excel": sk_excel,
    }])

    with right:
        st.markdown('<div class="section-header">📊 Compensation Estimate (INR)</div>', unsafe_allow_html=True)
        if predict_btn:
            with st.spinner("Analysing Indian market data ..."):
                pred_lpa = float(india_pipeline.predict(input_df)[0])
            pred_lpa = max(pred_lpa, 1.0)

            low_lpa, high_lpa = salary_range_lpa(pred_lpa, 0.12)
            position = percentile_label(pred_lpa, india_meta["p25"], india_meta["p75"])
            mc = "metric-card metric-card-india"

            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                st.markdown(f'<div class="{mc}"><div class="label">Estimated CTC</div><div class="value">{format_lpa(pred_lpa)}</div><div class="sub">Per Annum</div></div>', unsafe_allow_html=True)
            with mc2:
                st.markdown(f'<div class="{mc}"><div class="label">Negotiation Range</div><div class="value" style="font-size:1.2rem">{format_lpa(low_lpa)} - {format_lpa(high_lpa)}</div><div class="sub">+-12% Band</div></div>', unsafe_allow_html=True)
            with mc3:
                st.markdown(f'<div class="{mc}"><div class="label">Market Position</div><div class="value" style="font-size:1.1rem;color:#f8fafc">{position}</div><div class="sub">vs. Indian data</div></div>', unsafe_allow_html=True)

            st.markdown('<div class="section-header">📈 Market Benchmarks (India)</div>', unsafe_allow_html=True)
            bench = pd.DataFrame({
                "Percentile": ["P25 (Entry)", "P50 (Median)", "P75 (Senior)", "Your Estimate"],
                "Annual CTC (LPA)": [india_meta["p25"], india_meta["p50"], india_meta["p75"], round(pred_lpa, 1)],
            })
            def hl(row):
                return ["background-color:rgba(255,255,255,0.12)"] * len(row) if row["Percentile"] == "Your Estimate" else [""] * len(row)
            st.table(bench.style.apply(hl, axis=1).format({"Annual CTC (LPA)": "{:.1f} LPA"}))

            st.markdown('<div class="section-header">🏆 Top Salary Drivers</div>', unsafe_allow_html=True)
            imp = pd.Series(india_pipeline.named_steps["regressor"].feature_importances_, index=india_feat["all_features"]).sort_values(ascending=False).head(8)
            st.bar_chart(pd.DataFrame({"Feature": imp.index, "Importance": imp.values}).set_index("Feature"), color="#e8e8ea")
            st.markdown('<div class="chart-label">Feature importance (higher = bigger salary driver in India)</div>', unsafe_allow_html=True)

            st.markdown('<div class="section-header">💡 India Negotiation Tips</div>', unsafe_allow_html=True)
            tips = india_negotiation_tips(in_region, in_exp, sk_py, sk_aws, sk_ml)
            for t in tips:
                st.markdown(f'<div class="tip-card">{t}</div>', unsafe_allow_html=True)
            st.success("Estimate generated from 32K+ Indian job postings. Update fields and re-run to compare.")
        else:
            st.info("👈 Fill in your profile and click **Predict My CTC** to see your India compensation estimate.", icon="💡")
            st.markdown('<div class="section-header">📊 India Market Overview</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="glass-card">
              <b>Indian Job Market Stats (32K+ postings)</b><br><br>
              🔵 P25 (entry) &nbsp;→&nbsp; <b>{format_lpa(india_meta["p25"])}</b><br>
              🟡 P50 (median) &nbsp;→&nbsp; <b>{format_lpa(india_meta["p50"])}</b><br>
              🟢 P75 (senior) &nbsp;→&nbsp; <b>{format_lpa(india_meta["p75"])}</b>
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  GLOBAL MODE
# ══════════════════════════════════════════════════════════════════════════════
else:
    with left:
        st.markdown('<div class="section-header">🧑‍💻 Your Profile</div>', unsafe_allow_html=True)
        seniority = st.selectbox("Seniority Level", ["Junior", "Mid", "Senior"], index=1, help="Junior=0-2yrs, Mid=3-6yrs, Senior=7+yrs")
        region = st.selectbox("Job Location / Region", ["West Coast", "Northeast", "South", "Midwest", "Other"], index=0)
        company_size = st.select_slider("Company Size", options=["1-50","51-200","201-500","501-1,000","1,001-5,000","5,001-10,000","10,000+"], value="501-1,000")
        size_map = {"1-50":1,"51-200":2,"201-500":3,"501-1,000":4,"1,001-5,000":5,"5,001-10,000":6,"10,000+":7}
        size_ord = size_map[company_size]
        ownership = st.selectbox("Company Type", ["Private","Public","Nonprofit","Government","Other"])
        rating = st.slider("Company Glassdoor Rating", 1.0, 5.0, 3.8, 0.1)
        company_age = st.slider("Company Age (years)", 0, 100, 12)

        st.markdown('<div class="section-header">🛠 Technical Skills</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            python_yn = int(st.checkbox("🐍 Python", True))
            R_yn = int(st.checkbox("📊 R", False))
            spark = int(st.checkbox("⚡ Spark", False))
        with c2:
            aws = int(st.checkbox("☁️ AWS", False))
            excel = int(st.checkbox("📋 Excel/SQL", True))

        st.markdown('<div class="section-header">🏭 Industry</div>', unsafe_allow_html=True)
        sector = st.selectbox("Sector", ["Information Technology","Business Services","Finance","Health Care","Insurance","Retail","Biotech & Pharmaceuticals","Education","Other"])
        predict_btn = st.button("🚀 Predict My Market Value", type="primary", use_container_width=True)

    input_df = pd.DataFrame([{
        "size_ord": size_ord, "company_age": company_age, "rating": rating,
        "python_yn": python_yn, "R_yn": R_yn, "spark": spark, "aws": aws, "excel": excel,
        "region": region, "ownership": ownership, "sector": sector, "seniority": seniority,
    }])

    with right:
        st.markdown('<div class="section-header">📊 Compensation Estimate</div>', unsafe_allow_html=True)
        if predict_btn:
            with st.spinner("Analysing market data ..."):
                pred_k = float(global_pipeline.predict(input_df)[0])
            low, high = salary_range(pred_k, 0.10)
            mid_full = pred_k * 1_000
            position = percentile_label(pred_k, global_meta["p25"], global_meta["p75"])

            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                st.markdown(f'<div class="metric-card"><div class="label">Estimated Base</div><div class="value">{format_currency(mid_full)}</div><div class="sub">Annual</div></div>', unsafe_allow_html=True)
            with mc2:
                st.markdown(f'<div class="metric-card"><div class="label">Negotiation Range</div><div class="value" style="font-size:1.3rem">{format_currency(low)} - {format_currency(high)}</div><div class="sub">+-10% Band</div></div>', unsafe_allow_html=True)
            with mc3:
                st.markdown(f'<div class="metric-card"><div class="label">Market Position</div><div class="value" style="font-size:1.1rem;color:#f8fafc">{position}</div><div class="sub">vs. Glassdoor data</div></div>', unsafe_allow_html=True)

            st.markdown('<div class="section-header">📈 Market Benchmarks</div>', unsafe_allow_html=True)
            bench = pd.DataFrame({"Percentile":["P25 (Entry)","P50 (Median)","P75 (Senior)","Your Estimate"],"Annual Salary ($K)":[global_meta["p25"],global_meta["p50"],global_meta["p75"],round(pred_k,1)]})
            def hl(row):
                return ["background-color:rgba(255,255,255,0.12)"]*len(row) if row["Percentile"]=="Your Estimate" else [""]*len(row)
            st.table(bench.style.apply(hl,axis=1).format({"Annual Salary ($K)":"${:.1f}K"}))

            st.markdown('<div class="section-header">🏆 Top Salary Drivers</div>', unsafe_allow_html=True)
            imp = pd.Series(global_pipeline.named_steps["regressor"].feature_importances_, index=global_feat["all_features"]).sort_values(ascending=False).head(8)
            st.bar_chart(pd.DataFrame({"Feature":imp.index,"Importance":imp.values}).set_index("Feature"), color="#e8e8ea")
            st.markdown('<div class="chart-label">Feature importance from GradientBoosting model (higher = bigger salary driver)</div>', unsafe_allow_html=True)

            st.markdown('<div class="section-header">💡 Personalised Negotiation Tips</div>', unsafe_allow_html=True)
            tips = negotiation_tips(region, {"Junior":1,"Mid":4,"Senior":9}[seniority], python_yn, aws)
            for t in tips:
                st.markdown(f'<div class="tip-card">{t}</div>', unsafe_allow_html=True)
            st.success("Estimate generated from Glassdoor market data. Update any field and re-run to compare scenarios.")
        else:
            st.info("👈 Fill in your profile on the left and click **Predict My Market Value** to see your compensation estimate.", icon="💡")
            st.markdown('<div class="section-header">📊 Market Overview (All Data)</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="glass-card">
              <b>Glassdoor Market Stats (combined dataset)</b><br><br>
              🔵 P25 (entry-level) &nbsp;→&nbsp; <b>{format_currency(global_meta["p25"]*1000)} / yr</b><br>
              🟡 P50 (median) &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;→&nbsp; <b>{format_currency(global_meta["p50"]*1000)} / yr</b><br>
              🟢 P75 (senior) &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;→&nbsp; <b>{format_currency(global_meta["p75"]*1000)} / yr</b>
            </div>""", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
ft = "Indian job market data (Naukri)" if is_india else "Glassdoor salary data"
st.markdown(f"<center style='color:#475569;font-size:.8rem'>Built with Streamlit · Trained on {ft} · Estimates are indicative only</center>", unsafe_allow_html=True)
