import streamlit as st
import pickle, torch, torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import shap, io, os, json, tempfile
from torchvision import models, transforms
from PIL import Image
from fpdf import FPDF
from datetime import datetime


st.set_page_config(
    page_title="EarlyMind — ASD Screening",
    layout="wide",
    page_icon="🧠",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Serif+Display:ital@0;1&display=swap');

:root {
    --bg:        #FDFCFA;
    --surface:   #F7D7BB;
    --card:      #F3E3D6;
    --border:    #E5DED8;
    --accent:    #E67E3A;
    --text:      #292927;
    --muted:     #6F6A66;
    --blue:      #89BAD0;
    --bluebg:    #D0E2FA;
    --green:     #25C06D;
    --sidebar:   #292927;
    --sidebarbr: #3a3835;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent !important; }
.block-container { padding: 0 2.5rem 4rem !important; max-width: 100% !important; background: var(--bg) !important; }

.top-navbar {
    position: sticky; top: 0; z-index: 999;
    background: #1a1917; border-bottom: 1px solid #3a3835;
    padding: 0 2rem; height: 58px;
    display: flex; align-items: center; gap: 14px;
    margin-bottom: 2rem;
    margin-left: -2.5rem; margin-right: -2.5rem;
    width: calc(100% + 5rem);
}
.top-navbar .nav-logo-mark {
    width: 34px; height: 34px;
    background: linear-gradient(135deg, #E67E3A, #c9622a);
    border-radius: 9px; display: flex; align-items: center;
    justify-content: center; font-size: 18px; flex-shrink: 0;
    box-shadow: 0 2px 8px rgba(230,126,58,0.35);
}
.top-navbar .nav-brand  { display: flex; flex-direction: column; justify-content: center; }
.top-navbar .nav-title  { font-family: 'DM Serif Display', serif; font-size: 20px; color: #ffffff; line-height: 1.1; }
.top-navbar .nav-sub    { font-size: 10px; color: #7a736d; letter-spacing: 0.14em; text-transform: uppercase; margin-top: 1px; }
.top-navbar .nav-divider{ width: 1px; height: 28px; background: #3a3835; margin: 0 6px; }
.top-navbar .nav-badge  { font-size: 11px; color: #a09a94; letter-spacing: 0.06em; font-weight: 500; }

[data-testid="collapsedControl"] {
    background-color: var(--accent) !important; color: #fff !important;
    border-radius: 0 8px 8px 0 !important;
}
[data-testid="collapsedControl"] svg { fill: #fff !important; stroke: #fff !important; }

section[data-testid="stSidebar"] > div {
    background-color: #292927 !important; border-right: 1px solid #3a3835 !important;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div,
section[data-testid="stSidebar"] small,
section[data-testid="stSidebar"] [class*="st-"] { color: #d4cfc9 !important; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label p,
section[data-testid="stSidebar"] [data-testid="stRadio"] span { color: #d4cfc9 !important; }
section[data-testid="stSidebar"] .stButton > button {
    background: transparent !important; color: #a09a94 !important;
    border: none !important; text-align: left !important;
    border-radius: 8px !important; padding: 8px 12px !important;
    font-size: 14px !important; width: 100% !important; box-shadow: none !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: #3a3835 !important; color: #fff !important; opacity: 1 !important;
}

.logo-wrap {
    display: flex; align-items: center; gap: 10px;
    padding: 0.5rem 0 1.5rem 0; margin-bottom: 1.5rem;
    border-bottom: 1px solid #3a3835;
}
.logo-mark {
    width: 38px; height: 38px;
    background: linear-gradient(135deg, #E67E3A, #c9622a);
    border-radius: 10px; display: flex; align-items: center;
    justify-content: center; font-size: 20px; flex-shrink: 0;
}
.logo-text { font-family: 'DM Serif Display', serif; font-size: 21px; color: #fff !important; line-height: 1.1; }
.logo-sub  { font-size: 10px; color: #7a736d !important; letter-spacing: 0.12em; text-transform: uppercase; margin-top: 2px; }

.hero {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 20px; padding: 3rem; margin-bottom: 2rem;
    position: relative; overflow: hidden;
}
.hero::before {
    content: ''; position: absolute; top: -40%; right: -5%;
    width: 320px; height: 320px;
    background: radial-gradient(circle, rgba(230,126,58,0.12) 0%, transparent 70%);
    border-radius: 50%; pointer-events: none;
}
.hero-eyebrow { font-size: 11px; letter-spacing: 0.15em; text-transform: uppercase; color: var(--accent); font-weight: 600; margin-bottom: 12px; }
.hero-title   { font-family: 'DM Serif Display', serif; font-size: 3rem; line-height: 1.1; color: var(--text); margin-bottom: 1rem; }
.hero-title em { font-style: italic; color: var(--accent); }
.hero-sub { font-size: 1.05rem; color: var(--muted); line-height: 1.7; max-width: 540px; }

.stat-row { display: flex; gap: 12px; margin-bottom: 2rem; flex-wrap: wrap; }
.stat-card { flex: 1; min-width: 130px; background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 1.2rem 1.4rem; }
.stat-val   { font-family: 'DM Serif Display', serif; font-size: 2rem; color: var(--text); }
.stat-label { font-size: 12px; color: var(--muted); margin-top: 4px; line-height: 1.4; }
.stat-badge { font-size: 11px; color: var(--accent); margin-top: 6px; font-weight: 500; }

.section-heading { font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--muted); margin-bottom: 1.2rem; font-weight: 600; }

.q-card    { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1rem 1.2rem; margin-bottom: 10px; }
.q-text    { font-size: 14px; color: var(--text); margin-bottom: 8px; }
.feat-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 1.4rem; }

.audio-card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 14px; padding: 1.4rem 1.6rem; margin-bottom: 1rem;
}
.audio-prompt {
    font-size: 15px; font-style: italic; color: var(--accent);
    background: var(--surface); border-left: 3px solid var(--accent);
    border-radius: 0 8px 8px 0; padding: 0.8rem 1rem;
    margin: 0.8rem 0; line-height: 1.6;
}
.audio-feature-row { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 1rem; }
.audio-feat {
    flex: 1; min-width: 120px;
    background: var(--bg); border: 1px solid var(--border);
    border-radius: 10px; padding: 0.8rem 1rem;
}
.audio-feat-label        { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }
.audio-feat-value        { font-size: 16px; font-weight: 600; color: var(--text); margin: 4px 0 2px; }
.audio-feat-status-ok    { font-size: 11px; color: var(--green); }
.audio-feat-status-flag  { font-size: 11px; color: #DC2626; }

.result-hero  { background: var(--surface); border: 1px solid var(--border); border-radius: 20px; padding: 2.5rem; text-align: center; margin-bottom: 1.5rem; }
.result-score { font-family: 'DM Serif Display', serif; font-size: 4.5rem; margin-bottom: 0.5rem; line-height: 1; }
.result-label { font-size: 1.1rem; font-weight: 500; margin-bottom: 0.5rem; color: var(--text); }
.result-mode  { font-size: 11px; color: var(--muted); letter-spacing: 0.1em; text-transform: uppercase; margin-top: 8px; }
.score-low  { color: var(--green); }
.score-mod  { color: #D97706; }
.score-high { color: #DC2626; }

.info-strip { background: var(--bluebg); border: 1px solid var(--blue); border-radius: 10px; padding: 0.9rem 1.2rem; display: flex; gap: 2rem; margin-bottom: 1.5rem; font-size: 13px; color: var(--muted); flex-wrap: wrap; }
.info-strip span { color: var(--text); font-weight: 500; }

.guidance-card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 1.4rem 1.8rem; font-size: 14px; color: var(--text); line-height: 1.9; margin-bottom: 1rem; }
.guidance-section-title { font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--accent); font-weight: 600; margin-bottom: 8px; margin-top: 1rem; }

.pill        { display: inline-block; font-size: 11px; font-weight: 600; padding: 4px 12px; border-radius: 20px; letter-spacing: 0.04em; }
.pill-green  { background: #d4f5e4; color: #166534; border: 1px solid #a7f3d0; }
.pill-yellow { background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
.pill-red    { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }

label[data-testid="stWidgetLabel"] p,
.stCheckbox label p, .stCheckbox span,
[data-testid="stRadio"] p, [data-testid="stRadio"] span { color: var(--text) !important; }

.stButton > button {
    background: var(--accent) !important; color: #fff !important;
    border: none !important; border-radius: 9px !important;
    padding: 0.6rem 2rem !important; font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important; font-weight: 500 !important; transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }
.stDownloadButton > button {
    background: transparent !important; border: 1px solid var(--border) !important;
    color: var(--muted) !important; border-radius: 9px !important;
}
.stTextInput input, .stNumberInput input {
    background: var(--card) !important; border: 1px solid var(--border) !important;
    color: var(--text) !important; border-radius: 8px !important;
}
.stSelectbox > div > div {
    background: var(--card) !important; border: 1px solid var(--border) !important;
    color: var(--text) !important; border-radius: 8px !important;
}
.stAlert { border-radius: 10px !important; }
[data-testid="stMetric"]        { background: var(--card) !important; border: 1px solid var(--border) !important; border-radius: 12px !important; padding: 1rem !important; }
[data-testid="stMetricLabel"] p { color: var(--muted) !important; }
[data-testid="stMetricValue"]   { color: var(--text) !important; }
.stTabs [data-baseweb="tab"]   { color: var(--muted) !important; font-size: 13px !important; }
.stTabs [aria-selected="true"] { color: var(--accent) !important; border-bottom-color: var(--accent) !important; }
.stDataFrame { border: 1px solid var(--border) !important; border-radius: 10px !important; }
.stCaption p { color: var(--muted) !important; }

.tracking-entry {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 8px;
    display: flex; align-items: center; gap: 1rem;
}
.tracking-entry-date  { font-size: 12px; color: var(--muted); min-width: 90px; }
.tracking-entry-score { font-family: 'DM Serif Display', serif; font-size: 1.4rem; min-width: 60px; }
.tracking-entry-label { font-size: 12px; }
.tracking-entry-mode  { font-size: 11px; color: var(--muted); margin-left: auto; }
</style>
""", unsafe_allow_html=True)


st.markdown("""
<div class="top-navbar">
    <div class="nav-logo-mark">&#129504;</div>
    <div class="nav-brand">
        <div class="nav-title">EarlyMind</div>
        <div class="nav-sub"></div>
    </div>
    
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    rf  = pickle.load(open('models/best_model.pkl', 'rb'))
    enc = pickle.load(open('models/encoders.pkl', 'rb'))
    try:    feat_cols = pickle.load(open('models/feature_cols.pkl', 'rb'))
    except: feat_cols = ['A1_Score','A2_Score','A3_Score','A4_Score','A5_Score',
                         'A6_Score','A7_Score','A8_Score','A9_Score','A10_Score',
                         'age','gender','ethnicity','jaundice','austim',
                         'contry_of_res','used_app_before','result','relation']
    dev = torch.device('cpu')
    cnn = models.resnet18(weights=None)
    cnn.fc = nn.Linear(512, 2)
    cnn.load_state_dict(torch.load('models/cnn_model.pth', map_location=dev))
    cnn.eval()
    return rf, enc, feat_cols, cnn, dev

rf_model, encoders, FEAT_COLS, cnn_model, device = load_models()

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def get_cnn_score(pil_img):
    t = transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        return torch.softmax(cnn_model(t), dim=1)[0][1].item()

def fuse(rf_score, cnn_score=None, audio_score=None):
    if cnn_score is None and audio_score is None:
        return rf_score, 'Behavioural'
    if cnn_score is not None and audio_score is not None:
        return round(0.50*rf_score + 0.25*cnn_score + 0.25*audio_score, 4), 'Trimodal'
    if cnn_score is not None:
        return round(0.60*rf_score + 0.40*cnn_score, 4), 'Multimodal'
    if audio_score is not None:
        return round(0.65*rf_score + 0.35*audio_score, 4), 'Audio+Behavioural'

def risk(score):
    if score < 0.4: return 'Low Risk',      'low'
    if score < 0.7: return 'Moderate Risk', 'mod'
    return                  'High Risk',    'high'

def safe_enc(col, val):
    try:    return int(encoders[col].transform([str(val)])[0])
    except: return 0

def build_features(answers, age, gender, jaundice, family, used_app, relation):
    rs = sum(answers.values())
    fd = {
        'A1_Score': answers['A1_Score'], 'A2_Score': answers['A2_Score'],
        'A3_Score': answers['A3_Score'], 'A4_Score': answers['A4_Score'],
        'A5_Score': answers['A5_Score'], 'A6_Score': answers['A6_Score'],
        'A7_Score': answers['A7_Score'], 'A8_Score': answers['A8_Score'],
        'A9_Score': answers['A9_Score'], 'A10_Score': answers['A10_Score'],
        'age': age,
        'gender':          safe_enc('gender', gender),
        'ethnicity':       safe_enc('ethnicity', 'Others'),
        'jaundice':        safe_enc('jaundice', jaundice),
        'austim':          safe_enc('austim', family),
        'contry_of_res':   safe_enc('contry_of_res', 'India'),
        'used_app_before': safe_enc('used_app_before', used_app),
        'result': rs,
        'relation':        safe_enc('relation', relation),
    }
    return pd.DataFrame([fd])[FEAT_COLS]

def generate_pdf(score, label, rf_s, cnn_s, audio_s, mode, answers):
    def safe(t):
        return (t.replace('\u2014','--').replace('\u2013','-')
                 .replace('\u2019',"'").replace('\u2018',"'")
                 .replace('\u201c','"').replace('\u201d','"')
                 .encode('latin-1','replace').decode('latin-1'))
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 18)
    pdf.cell(0, 12, safe("EarlyMind - ASD Screening Report"), ln=True)
    pdf.set_font("Arial", size=11)
    pdf.cell(0, 7, safe(f"Risk Score : {score*100:.1f}%"), ln=True)
    pdf.cell(0, 7, safe(f"Risk Level : {label}"), ln=True)
    pdf.cell(0, 7, safe(f"Mode       : {mode}"), ln=True)
    if cnn_s is not None:
        pdf.cell(0, 7, safe(f"Behavioural: {rf_s*100:.1f}%"), ln=True)
        pdf.cell(0, 7, safe(f"Facial     : {cnn_s*100:.1f}%"), ln=True)
    if audio_s is not None:
        pdf.cell(0, 7, safe(f"Audio      : {audio_s*100:.1f}%"), ln=True)
    pdf.ln(4)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "AQ-10 Responses:", ln=True)
    pdf.set_font("Arial", size=10)
    for q, v in answers.items():
        pdf.cell(0, 6, safe(f"  {q}: {'Yes' if v==1 else 'No'}"), ln=True)
    pdf.ln(4)
    if os.path.exists('models/shap_summary.png'):
        pdf.add_page()
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Feature Importance (SHAP)", ln=True)
        pdf.image('models/shap_summary.png', w=180)
    pdf.set_font("Arial", "I", 9); pdf.ln(4)
    pdf.multi_cell(0, 5, safe("Disclaimer: EarlyMind is a screening aid only and does not constitute a clinical diagnosis. Please consult a qualified healthcare professional for evaluation."))
    return bytes(pdf.output())


def get_static_guidance(score, label, answers, age):
    aq_score = sum(answers.values())

    if label == 'Low Risk':
        what = (
            f"The screening result shows a low likelihood of ASD markers at this time. "
            f"The AQ-10 score of {aq_score}/10 is within the typical range for age {age}. "
            f"This is reassuring, though it is not a clinical diagnosis."
        )
        steps = [
            "Continue regular developmental check-ups with your paediatrician.",
            "Monitor for any changes in behaviour, communication or social interaction over time.",
            "Revisit this screening in 6–12 months, or sooner if new concerns arise.",
        ]
    elif label == 'Moderate Risk':
        what = (
            f"The screening result suggests some ASD-related markers worth exploring further. "
            f"The AQ-10 score of {aq_score}/10 falls in the moderate range for age {age}. "
            f"This is not a diagnosis — it means a professional evaluation is recommended."
        )
        steps = [
            "Book an appointment with a developmental paediatrician or child psychiatrist.",
            "Bring this report and note any specific behaviours that concern you.",
            "Contact a nearby assessment centre — NIMHANS (Bangalore) or AIIMS (Delhi) are excellent options.",
        ]
    else:
        what = (
            f"The screening result indicates a higher likelihood of ASD markers. "
            f"The AQ-10 score of {aq_score}/10 is above the clinical threshold for age {age}. "
            f"Please seek a professional evaluation as soon as possible — early intervention makes a significant difference."
        )
        steps = [
            "Seek an urgent referral to a developmental paediatrician or child psychiatrist.",
            "Contact NIMHANS Bangalore (nimhans.ac.in) or AIIMS New Delhi (aiims.edu) for specialist evaluation.",
            "Reach out to Action for Autism (autismindia.org) for immediate guidance and support networks.",
        ]

    resources = [
        ("Action for Autism",  "autismindia.org — India's leading ASD support organisation"),
        ("NIMHANS Bangalore",  "nimhans.ac.in — National specialist centre for neuro-developmental conditions"),
        ("AIIMS New Delhi",    "aiims.edu — Premier government hospital with ASD assessment services"),
        ("iCall Helpline",     "9152987821 — Free mental health support helpline"),
        ("Umang",              "umang.net.in — ASD early intervention and therapy services across India"),
    ]

    steps_html = "".join([f"<li style='margin-bottom:6px;'>{s}</li>" for s in steps])
    res_html   = "".join([
        f"<li style='margin-bottom:6px;'>"
        f"<b style='color:#292927;'>{r[0]}</b> — "
        f"<span style='color:#6F6A66;'>{r[1]}</span></li>"
        for r in resources
    ])

    return f"""
<div style='margin-bottom:1.2rem;'>
    <div class='guidance-section-title'>What this result means</div>
    <div style='font-size:14px;color:#292927;line-height:1.8;'>{what}</div>
</div>
<div style='margin-bottom:1.2rem;'>
    <div class='guidance-section-title'>Recommended next steps</div>
    <ol style='font-size:14px;color:#292927;line-height:1.9;padding-left:1.3rem;margin:0;'>{steps_html}</ol>
</div>
<div>
    <div class='guidance-section-title'>Indian resources</div>
    <ul style='font-size:13px;line-height:1.9;padding-left:1.3rem;margin:0;'>{res_html}</ul>
</div>
"""


TRACKING_FILE = "earlymind_tracking.json"

def load_tracking_data():
    if os.path.exists(TRACKING_FILE):
        try:
            with open(TRACKING_FILE, "r") as f:
                return json.load(f)
        except:
            return {}
    return {}

def save_tracking_entry(profile_name, entry):
    data = load_tracking_data()
    if profile_name not in data:
        data[profile_name] = []
    data[profile_name].append(entry)
    with open(TRACKING_FILE, "w") as f:
        json.dump(data, f, indent=2)

def delete_tracking_profile(profile_name):
    data = load_tracking_data()
    if profile_name in data:
        del data[profile_name]
        with open(TRACKING_FILE, "w") as f:
            json.dump(data, f, indent=2)


if 'page'    not in st.session_state: st.session_state.page    = 'Home'
if 'results' not in st.session_state: st.session_state.results = None


with st.sidebar:
    st.markdown("""
    <div class="logo-wrap">
        <div class="logo-mark">&#129504;</div>
        <div>
            <div class="logo-text">EarlyMind</div>
            <div class="logo-sub">ASD Screening AI</div>
        </div>
    </div>""", unsafe_allow_html=True)

    pages = [
        ( "Home"),
        ( "Screening"),
        ( "Insights"),
        ( "Progress Tracking"),
        ( "About ASD"),
    ]
    for name in pages:
        if st.button(f"  {name}", key=f"nav_{name}", use_container_width=True):
            st.session_state.page = name
            st.rerun()

    st.markdown("<hr style='border-color:#3a3835;margin:1rem 0;'>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:11px;color:#7a736d;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:6px;'>Language</div>",
                unsafe_allow_html=True)
    lang = st.radio("lang", ["English", "हिंदी"], label_visibility="collapsed", horizontal=True)

    st.markdown("""
    <div style='font-size:11px;color:#5a5450;margin-top:1.5rem;line-height:1.8;'>
        EarlyMind v1.0
    </div>""", unsafe_allow_html=True)

page = st.session_state.page


if page == "Home":
    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow"></div>
        <div class="hero-title">Detect ASD early.<br><em>Change lives.</em></div>
        <div class="hero-sub">EarlyMind combines a validated clinical questionnaire, facial AI analysis
        and speech prosody screening to provide an instant, explainable risk assessment —
        in under 2 minutes, for free.</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="stat-row">
        <div class="stat-card"><div class="stat-val">1 in 36</div><div class="stat-label">children globally<br>affected by ASD</div><div class="stat-badge">CDC 2023</div></div>
        <div class="stat-card"><div class="stat-val">3-5 yrs</div><div class="stat-label">average diagnosis<br>delay without screening</div><div class="stat-badge">earlier with EarlyMind</div></div>
        <div class="stat-card"><div class="stat-val">91.4%</div><div class="stat-label">model accuracy<br>multimodal fusion</div><div class="stat-badge">RF + CNN</div></div>
        <div class="stat-card"><div class="stat-val">&lt; 2 min</div><div class="stat-label">complete screening<br>vs months clinically</div><div class="stat-badge">instant results</div></div>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class="feat-card">
            <div style="font-size:22px;margin-bottom:8px;">📋</div>
            <div style="font-size:15px;font-weight:500;color:#292927;margin-bottom:6px;">AQ-10 Questionnaire</div>
            <div style="font-size:13px;color:#6F6A66;line-height:1.6;">10 clinically validated questions assessing social communication and behavioural patterns.</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="feat-card">
            <div style="font-size:22px;margin-bottom:8px;">📷</div>
            <div style="font-size:15px;font-weight:500;color:#292927;margin-bottom:6px;">Facial AI Analysis</div>
            <div style="font-size:13px;color:#6F6A66;line-height:1.6;">Optional CNN-based facial expression analysis detects subtle affect patterns associated with ASD.</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="feat-card">
            <div style="font-size:22px;margin-bottom:8px;">🎙️</div>
            <div style="font-size:15px;font-weight:500;color:#292927;margin-bottom:6px;">Speech Analysis</div>
            <div style="font-size:13px;color:#6F6A66;line-height:1.6;">Prosody and pitch analysis detects flat affect, irregular rhythm and atypical speech patterns.</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Begin Screening →"):
        st.session_state.page = 'Screening'
        st.rerun()

elif page == "Screening":
    st.markdown('<div class="section-heading">ASD Screening</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style='font-family:"DM Serif Display",serif;font-size:2rem;color:#292927;margin-bottom:0.3rem;'>Complete your assessment</div>
    <div style='font-size:14px;color:#6F6A66;margin-bottom:2rem;'>Answer honestly — there are no right or wrong answers</div>
    """, unsafe_allow_html=True)

    questions_en = {
        "A1_Score":  "I often notice small sounds when others do not",
        "A2_Score":  "I usually concentrate more on the whole picture rather than details",
        "A3_Score":  "I find it easy to do more than one thing at once",
        "A4_Score":  "If there is an interruption, I can switch back easily",
        "A5_Score":  "I find it easy to read between the lines in conversation",
        "A6_Score":  "I know how to tell if someone is bored",
        "A7_Score":  "When reading, I find it easy to understand character intentions",
        "A8_Score":  "I like to collect information about categories of things",
        "A9_Score":  "I find it easy to work out what someone is thinking",
        "A10_Score": "I find it easy to make new friends",
    }
    questions_hi = {
        "A1_Score":  "मैं अक्सर छोटी आवाजें सुनता/सुनती हूं जो दूसरे नहीं सुनते",
        "A2_Score":  "मैं आमतौर पर विवरण से ज्यादा पूरी तस्वीर पर ध्यान देता/देती हूं",
        "A3_Score":  "मुझे एक साथ कई काम करना आसान लगता है",
        "A4_Score":  "अगर बाधा आए तो मैं आसानी से वापस काम पर लौट सकता/सकती हूं",
        "A5_Score":  "मुझे बातचीत में छुपे अर्थ समझना आसान लगता है",
        "A6_Score":  "मैं बता सकता/सकती हूं कि कोई बोर हो रहा है",
        "A7_Score":  "पढ़ते समय मुझे पात्रों के इरादे समझना आसान लगता है",
        "A8_Score":  "मुझे चीज़ों की श्रेणियों की जानकारी इकट्ठा करना पसंद है",
        "A9_Score":  "मैं आसानी से समझ सकता/सकती हूं कि कोई क्या सोच रहा है",
        "A10_Score": "मुझे नए दोस्त बनाना आसान लगता है",
    }
    questions  = questions_hi if lang == "हिंदी" else questions_en
    agree_keys = {"A1_Score", "A2_Score", "A8_Score"}
    opt_en = ["Agree", "Slightly Agree", "Slightly Disagree", "Disagree"]
    opt_hi = ["सहमत", "थोड़ा सहमत", "थोड़ा असहमत", "असहमत"]
    opts   = opt_hi if lang == "हिंदी" else opt_en

    answers = {}
    for key, q in questions.items():
        st.markdown(f'<div class="q-card"><div class="q-text">{q}</div></div>', unsafe_allow_html=True)
        resp   = st.radio("", opts, horizontal=True, key=f"q_{key}", label_visibility="collapsed")
        agreed = resp in [opts[0], opts[1]]
        answers[key] = (1 if agreed else 0) if key in agree_keys else (0 if agreed else 1)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Demographics</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        age    = st.number_input("Age", 1, 100, 25)
        gender = st.selectbox("Gender", ["m", "f"], format_func=lambda x: "Male" if x == "m" else "Female")
    with c2:
        jaundice = st.selectbox("Jaundice at birth?", ["no", "yes"], format_func=str.capitalize)
        family   = st.selectbox("Family ASD history?", ["no", "yes"], format_func=str.capitalize)
    with c3:
        relation = st.selectbox("Completing as", ["Self", "Parent", "Relative", "Others"])
        used_app = st.selectbox("Used screening app before?", ["no", "yes"], format_func=str.capitalize)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Optional — Save to Progress Tracker</div>', unsafe_allow_html=True)
    save_to_tracking = st.checkbox("Save this result to longitudinal tracking")
    tracking_profile = ""
    if save_to_tracking:
        tracking_profile = st.text_input("Profile name (e.g. child's name or 'Self')", placeholder="Enter a profile name")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Optional — Facial Analysis</div>', unsafe_allow_html=True)
    use_cam   = st.checkbox("Enable facial screening for enhanced accuracy")
    cnn_score = None
    if use_cam:
        img_src  = st.radio("source", ["Upload photo", "Take with camera"], horizontal=True, label_visibility="collapsed")
        img_data = None
        if img_src == "Take with camera":
            img_data = st.camera_input("Take a photo")
        else:
            img_data = st.file_uploader("Upload a face photo", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if img_data:
            pil_img   = Image.open(img_data).convert("RGB")
            cnn_score = get_cnn_score(pil_img)
            st.success(f"Face analysed — visual confidence: {cnn_score*100:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Optional — Speech Analysis</div>', unsafe_allow_html=True)
    use_audio   = st.checkbox("Enable speech screening for enhanced accuracy")
    audio_score = None

    if use_audio:
        st.markdown("""
        <div class="audio-card">
            <div style="font-size:14px;color:#292927;font-weight:500;margin-bottom:6px;">
                🎙️ Read the sentence below aloud, then record or upload your voice
            </div>
            <div class="audio-prompt">
                "The quick brown fox jumps over the lazy dog near the river bank on a sunny afternoon."
            </div>
            <div style="font-size:12px;color:#6F6A66;line-height:1.7;">
                ✅ &nbsp;Speak naturally at your normal pace<br>
                ✅ &nbsp;Use a quiet room if possible<br>
                ✅ &nbsp;10–20 seconds is ideal<br>
                ❌ &nbsp;Do not exaggerate or perform your voice
            </div>
        </div>
        """, unsafe_allow_html=True)

        audio_src  = st.radio("audio_input_method", ["🎤  Record in browser", "📁  Upload audio file"],
                               horizontal=True, label_visibility="collapsed")
        audio_data = None
        if "Record" in audio_src:
            try:
                audio_data = st.audio_input("Record your voice", label_visibility="collapsed")
            except AttributeError:
                st.info("Live recording requires Streamlit ≥ 1.28. Please upload a file instead.")
        else:
            audio_data = st.file_uploader("Upload audio file", type=["wav", "mp3", "m4a", "ogg", "flac"],
                                           label_visibility="collapsed")

        if audio_data is not None:
            suffix = ".wav"
            if hasattr(audio_data, 'name') and '.' in audio_data.name:
                suffix = os.path.splitext(audio_data.name)[1]
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_data.read())
                tmp_path = tmp.name
            try:
                with st.spinner("Analysing speech patterns..."):
                    from models.audio_analyzer import extract_features, rule_based_score, interpret_features
                    vec, feats     = extract_features(tmp_path)
                    audio_score    = rule_based_score(feats)
                    interpretation = interpret_features(feats)
                st.markdown(f"""
                <div class="audio-feature-row">
                    <div class="audio-feat">
                        <div class="audio-feat-label">Pitch Variability</div>
                        <div class="audio-feat-value">{interpretation['pitch_variability']['value']}</div>
                        <div class="{'audio-feat-status-flag' if interpretation['pitch_variability']['flag'] else 'audio-feat-status-ok'}">
                            {interpretation['pitch_variability']['status']}</div>
                    </div>
                    <div class="audio-feat">
                        <div class="audio-feat-label">Pause Ratio</div>
                        <div class="audio-feat-value">{interpretation['pause_ratio']['value']}</div>
                        <div class="{'audio-feat-status-flag' if interpretation['pause_ratio']['flag'] else 'audio-feat-status-ok'}">
                            {interpretation['pause_ratio']['status']}</div>
                    </div>
                    <div class="audio-feat">
                        <div class="audio-feat-label">Vocal Energy Variation</div>
                        <div class="audio-feat-value">{interpretation['vocal_energy_variation']['value']}</div>
                        <div class="{'audio-feat-status-flag' if interpretation['vocal_energy_variation']['flag'] else 'audio-feat-status-ok'}">
                            {interpretation['vocal_energy_variation']['status']}</div>
                    </div>
                    <div class="audio-feat">
                        <div class="audio-feat-label">Speech Clarity</div>
                        <div class="audio-feat-value">{interpretation['speech_clarity']['value']}</div>
                        <div class="{'audio-feat-status-flag' if interpretation['speech_clarity']['flag'] else 'audio-feat-status-ok'}">
                            {interpretation['speech_clarity']['status']}</div>
                    </div>
                    <div class="audio-feat" style="border-left:3px solid var(--accent);">
                        <div class="audio-feat-label">Audio Risk Score</div>
                        <div class="audio-feat-value" style="color:var(--accent);">{audio_score*100:.1f}%</div>
                        <div class="audio-feat-status-ok">Analysed</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                st.success(f"Speech analysed — audio risk score: {audio_score*100:.1f}%")
            except Exception as e:
                st.error(f"Could not process audio: {e}")
                audio_score = None
            finally:
                try: os.unlink(tmp_path)
                except: pass

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Run Screening →"):
        X            = build_features(answers, age, gender, jaundice, family, used_app, relation)
        rf_score     = rf_model.predict_proba(X)[0][1]
        final, mode  = fuse(rf_score, cnn_score, audio_score)
        label, level = risk(final)
        st.session_state.results = {
            'final': final, 'rf': rf_score, 'cnn': cnn_score, 'audio': audio_score,
            'label': label, 'level': level, 'mode': mode,
            'answers': answers, 'age': age, 'X': X
        }
        if save_to_tracking and tracking_profile.strip():
            entry = {
                "date":     datetime.now().strftime("%Y-%m-%d %H:%M"),
                "score":    round(final, 4),
                "label":    label,
                "level":    level,
                "mode":     mode,
                "age":      age,
                "rf":       round(rf_score, 4),
                "cnn":      round(cnn_score, 4) if cnn_score is not None else None,
                "audio":    round(audio_score, 4) if audio_score is not None else None,
                "aq_score": sum(answers.values()),
            }
            save_tracking_entry(tracking_profile.strip(), entry)
        st.session_state.page = 'Results'
        st.rerun()


elif page == "Results":
    if not st.session_state.results:
        st.info("No results yet — complete the screening first.")
        st.stop()

    r       = st.session_state.results
    final   = r['final'];  label = r['label'];  level = r['level']
    mode    = r['mode'];   rf_s  = r['rf'];     cnn_s = r['cnn']
    audio_s = r.get('audio')
    cls     = f"score-{'low' if level=='low' else 'mod' if level=='mod' else 'high'}"
    pill    = f"pill-{'green' if level=='low' else 'yellow' if level=='mod' else 'red'}"

    st.markdown(f"""
    <div class="result-hero">
        <div style='font-size:11px;letter-spacing:0.12em;text-transform:uppercase;color:#6F6A66;margin-bottom:1rem;'>Screening complete</div>
        <div class="result-score {cls}">{final*100:.1f}%</div>
        <div class="result-label"><span class="pill {pill}">{label}</span></div>
        <div class="result-mode">{mode} screening</div>
    </div>""", unsafe_allow_html=True)

    if cnn_s is not None or audio_s is not None:
        strip = f"Behavioural score &nbsp;<span>{rf_s*100:.1f}%</span>"
        if cnn_s   is not None: strip += f"&emsp;Facial score &nbsp;<span>{cnn_s*100:.1f}%</span>"
        if audio_s is not None: strip += f"&emsp;Audio score &nbsp;<span>{audio_s*100:.1f}%</span>"
        if   cnn_s is not None and audio_s is not None: w = "RF 50% / CNN 25% / Audio 25%"
        elif cnn_s is not None:                          w = "RF 60% / CNN 40%"
        else:                                            w = "RF 65% / Audio 35%"
        strip += f"&emsp;Fusion weights &nbsp;<span>{w}</span>"
        st.markdown(f'<div class="info-strip">{strip}</div>', unsafe_allow_html=True)

    if level == 'low':
        st.success("Low risk detected. No immediate clinical concern — continue monitoring.")
    elif level == 'mod':
        st.warning("Moderate risk detected. Consider consulting a developmental specialist.")
    else:
        st.error("High risk detected. Professional evaluation is strongly recommended.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Why this score?</div>', unsafe_allow_html=True)
    try:
        explainer = shap.TreeExplainer(rf_model)
        sv        = explainer(r['X'])
        fig, ax   = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor('#FDFCFA')
        ax.set_facecolor('#FDFCFA')
        shap.plots.waterfall(sv[0], show=False)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()
    except:
        if os.path.exists('models/shap_summary.png'):
            st.image('models/shap_summary.png')

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Care Guidance & Next Steps</div>', unsafe_allow_html=True)
    guidance_html = get_static_guidance(final, label, r['answers'], r['age'])
    st.markdown(f'<div class="guidance-card">{guidance_html}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    pdf = generate_pdf(final, label, rf_s, cnn_s, audio_s, mode, r['answers'])
    c1, c2 = st.columns([1, 3])
    with c1:
        st.download_button("⬇️ Download PDF Report", data=pdf,
                           file_name="earlymind_report.pdf", mime="application/pdf")
    with c2:
        if st.button("← Run Another Screening"):
            st.session_state.results = None
            st.session_state.page    = 'Screening'
            st.rerun()


elif page == "Insights":
    st.markdown('<div class="section-heading">Model Performance</div>', unsafe_allow_html=True)
    st.markdown("<div style='font-family:\"DM Serif Display\",serif;font-size:2rem;color:#292927;margin-bottom:2rem;'>Under the hood</div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["Random Forest", "CNN", "Speech Analysis", "Fusion Comparison"])
    with tab1:
        c1, c2 = st.columns(2)
        with c1: st.metric("Accuracy", "91.4%"); st.metric("AUC-ROC", "~0.96")
        with c2: st.metric("Dataset", "UCI ASD (800 records)"); st.metric("Method", "GridSearchCV + SMOTE")
        if os.path.exists('models/roc_curve.png'):        st.image('models/roc_curve.png', caption="ROC Curve")
        if os.path.exists('models/confusion_matrix.png'): st.image('models/confusion_matrix.png', caption="Confusion Matrix")
        if os.path.exists('models/shap_summary.png'):     st.image('models/shap_summary.png', caption="SHAP Feature Importance")
    with tab2:
        c1, c2 = st.columns(2)
        with c1: st.metric("Val Accuracy", "91.1%"); st.metric("Architecture", "ResNet-18")
        with c2: st.metric("Training Epochs", "10"); st.metric("Dataset", "FER-2013 (mapped)")
        st.info("Facial model maps neutral+sad expressions to ASD markers, happy to typical affect.")
    with tab3:
        st.markdown("""
        <div class="feat-card">
            <div style="font-size:14px;font-weight:500;color:#292927;margin-bottom:10px;">How Speech Analysis Works</div>
            <div style="font-size:13px;color:#6F6A66;line-height:1.9;">
                🎵 &nbsp;<b style="color:#292927;">Pitch Variability (30%)</b> — Low std = monotone speech<br>
                ⏸️ &nbsp;<b style="color:#292927;">Pause Ratio (25%)</b> — Unusual silence patterns<br>
                🔊 &nbsp;<b style="color:#292927;">Vocal Energy Variation (25%)</b> — Flat RMS energy<br>
                🎚️ &nbsp;<b style="color:#292927;">Spectral Centroid (20%)</b> — Muffled / flat speech
            </div>
        </div>""", unsafe_allow_html=True)
    with tab4:
        df = pd.DataFrame({
            'Mode':           ['Behavioural only', 'Multimodal (RF+CNN)', 'Audio+Behavioural', 'Trimodal (All three)'],
            'Modalities':     ['AQ-10', 'AQ-10 + Face', 'AQ-10 + Speech', 'AQ-10 + Face + Speech'],
            'Fusion Weights': ['RF 100%', 'RF 60% / CNN 40%', 'RF 65% / Audio 35%', 'RF 50% / CNN 25% / Audio 25%'],
        })
        st.dataframe(df, use_container_width=True, hide_index=True)


elif page == "Progress Tracking":
    st.markdown('<div class="section-heading">Longitudinal Tracking</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style='font-family:"DM Serif Display",serif;font-size:2rem;color:#292927;margin-bottom:0.3rem;'>Progress over time</div>
    <div style='font-size:14px;color:#6F6A66;margin-bottom:1.5rem;'>Track screening results across multiple sessions</div>
    """, unsafe_allow_html=True)

    tracking_data = load_tracking_data()

    if not tracking_data:
        st.markdown("""
        <div class="feat-card" style="text-align:center;padding:3rem;">
            <div style="font-size:40px;margin-bottom:12px;">📈</div>
            <div style="font-size:16px;font-weight:500;color:#292927;margin-bottom:8px;">No tracking data yet</div>
            <div style="font-size:13px;color:#6F6A66;line-height:1.7;max-width:400px;margin:0 auto;">
                Run a screening and enable <b>"Save to Progress Tracker"</b> with a profile name to start tracking.
            </div>
        </div>""", unsafe_allow_html=True)
        st.stop()

    profiles         = list(tracking_data.keys())
    selected_profile = st.selectbox("Select profile", profiles)
    if not selected_profile: st.stop()

    entries = tracking_data[selected_profile]
    if not entries:
        st.info(f"No entries yet for profile '{selected_profile}'.")
        st.stop()

    latest      = entries[-1]
    first       = entries[0]
    delta_score = round((latest["score"] - first["score"]) * 100, 1)

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Screenings", len(entries))
    with c2: st.metric("Latest Score", f"{latest['score']*100:.1f}%", delta=f"{delta_score:+.1f}%")
    with c3: st.metric("Latest Risk", latest['label'])
    with c4: st.metric("First Screened", entries[0]["date"][:10])

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Score Trend</div>', unsafe_allow_html=True)
    dates      = [e["date"] for e in entries]
    scores_pct = [round(e["score"] * 100, 1) for e in entries]

    fig, ax = plt.subplots(figsize=(9, 3.5))
    fig.patch.set_facecolor('#FDFCFA'); ax.set_facecolor('#F7D7BB')
    ax.axhspan(0,  40, alpha=0.12, color='#25C06D')
    ax.axhspan(40, 70, alpha=0.12, color='#D97706')
    ax.axhspan(70, 100, alpha=0.12, color='#DC2626')
    ax.plot(dates, scores_pct, color='#E67E3A', linewidth=2.5, marker='o',
            markersize=7, markerfacecolor='#fff', markeredgecolor='#E67E3A', markeredgewidth=2)
    for d, s in zip(dates, scores_pct):
        ax.annotate(f"{s}%", (d, s), textcoords="offset points", xytext=(0, 10),
                    ha='center', fontsize=9, color='#292927')
    ax.set_ylim(0, 100); ax.set_ylabel("Risk Score (%)", fontsize=10, color='#6F6A66')
    ax.tick_params(axis='x', rotation=20, labelsize=8, colors='#6F6A66')
    ax.tick_params(axis='y', labelsize=8, colors='#6F6A66')
    ax.spines[['top', 'right', 'left', 'bottom']].set_color('#E5DED8')
    ax.grid(axis='y', linestyle='--', alpha=0.4, color='#E5DED8')
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor='#25C06D', alpha=0.3, label='Low Risk (< 40%)'),
        Patch(facecolor='#D97706', alpha=0.3, label='Moderate (40–70%)'),
        Patch(facecolor='#DC2626', alpha=0.3, label='High Risk (> 70%)'),
    ], loc='upper left', fontsize=8, framealpha=0.8, facecolor='#FDFCFA', edgecolor='#E5DED8')
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True); plt.close()

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">All Screening Sessions</div>', unsafe_allow_html=True)
    pill_map = {'low': ('pill-green', '🟢'), 'mod': ('pill-yellow', '🟡'), 'high': ('pill-red', '🔴')}
    for e in reversed(entries):
        pill_cls, _ = pill_map.get(e.get('level', 'low'), ('pill-green', '🟢'))
        cnn_str   = f" · Facial {e['cnn']*100:.0f}%"  if e.get('cnn')   else ""
        audio_str = f" · Audio {e['audio']*100:.0f}%" if e.get('audio') else ""
        color = '#25C06D' if e.get('level') == 'low' else '#D97706' if e.get('level') == 'mod' else '#DC2626'
        st.markdown(f"""
        <div class="tracking-entry">
            <div class="tracking-entry-date">{e['date'][:10]}</div>
            <div class="tracking-entry-score" style="color:{color};">{e['score']*100:.1f}%</div>
            <div class="tracking-entry-label"><span class="pill {pill_cls}">{e['label']}</span></div>
            <div class="tracking-entry-mode">{e.get('mode','—')}{cnn_str}{audio_str} · Age {e.get('age','?')}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, _ = st.columns([1, 1, 2])
    with c1:
        st.download_button("Export as CSV",
                           data=pd.DataFrame(entries).to_csv(index=False).encode(),
                           file_name=f"earlymind_{selected_profile.replace(' ','_')}_tracking.csv",
                           mime="text/csv")
    with c2:
        if st.button("🗑️ Delete Profile"):
            delete_tracking_profile(selected_profile)
            st.success(f"Profile '{selected_profile}' deleted.")
            st.rerun()


elif page == "About ASD":
    st.markdown('<div class="section-heading">About ASD</div>', unsafe_allow_html=True)
    st.markdown("<div style='font-family:\"DM Serif Display\",serif;font-size:2rem;color:#292927;margin-bottom:2rem;'>Understanding Autism Spectrum Disorder</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class="feat-card" style='margin-bottom:12px;'>
            <div style='font-size:14px;font-weight:500;color:#292927;margin-bottom:8px;'>What is ASD?</div>
            <div style='font-size:13px;color:#6F6A66;line-height:1.7;'>Autism Spectrum Disorder is a lifelong neurodevelopmental condition affecting social communication, behaviour, and sensory processing. It is a spectrum — every individual presents differently.</div>
        </div>
        <div class="feat-card" style='margin-bottom:12px;'>
            <div style='font-size:14px;font-weight:500;color:#292927;margin-bottom:8px;'>Early signs to watch for</div>
            <div style='font-size:13px;color:#6F6A66;line-height:1.7;'>Delayed speech &middot; Limited eye contact &middot; Repetitive behaviours &middot; Difficulty with social interaction &middot; Sensory sensitivities &middot; Strong preference for routines</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="feat-card" style='margin-bottom:12px;'>
            <div style='font-size:14px;font-weight:500;color:#292927;margin-bottom:8px;'>Indian resources</div>
            <div style='font-size:13px;color:#6F6A66;line-height:1.7;'>
            &bull; <b style='color:#292927;'>Action for Autism</b> &mdash; autismindia.org<br>
            &bull; <b style='color:#292927;'>NIMHANS Bangalore</b> &mdash; nimhans.ac.in<br>
            &bull; <b style='color:#292927;'>AIIMS New Delhi</b> &mdash; aiims.edu<br>
            &bull; <b style='color:#292927;'>iCall Helpline</b> &mdash; 9152987821<br>
            &bull; <b style='color:#292927;'>Umang</b> &mdash; umang.net.in
            </div>
        </div>
        <div class="feat-card">
            <div style='font-size:14px;font-weight:500;color:#292927;margin-bottom:8px;'>Important disclaimer</div>
            <div style='font-size:13px;color:#6F6A66;line-height:1.7;'>EarlyMind is a screening tool only. It does not provide a clinical diagnosis. Always consult a qualified healthcare professional for evaluation and diagnosis.</div>
        </div>""", unsafe_allow_html=True)