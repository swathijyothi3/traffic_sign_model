"""
Traffic Sign Recognition — Final Fixed Version
Prediction card uses st.components.v1.html() to bypass Streamlit's
markdown sanitizer that was stripping/breaking complex nested HTML.
"""

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import joblib
from PIL import Image
from skimage.feature import hog, local_binary_pattern

st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Global CSS (works for simple elements) ───────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Syne:wght@700;800&display=swap');
*, *::before, *::after { box-sizing: border-box; }
html, body, [data-testid="stAppViewContainer"] {
    background: #0A0E1A !important;
    font-family: 'Inter', sans-serif;
    color: #E8EDF5;
}
[data-testid="stSidebar"] { display: none; }
[data-testid="collapsedControl"] { display: none; }
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
[data-testid="stAppViewContainer"] > section:first-child { padding-top: 0 !important; }
[data-testid="block-container"] { padding: 0 2rem 3rem !important; max-width: 1280px; }

.hero {
    background: linear-gradient(135deg, #0D1B2A 0%, #132240 50%, #0D1B2A 100%);
    border-bottom: 2px solid rgba(230,160,0,0.25);
    padding: 3rem 2.5rem 2.5rem; margin: 0 -2rem 2.5rem;
}
.hero-badge {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(230,160,0,0.12); border: 1px solid rgba(230,160,0,0.35);
    border-radius: 999px; padding: 5px 14px;
    font-size: 0.72rem; font-weight: 600; color: #E6A000;
    letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 1rem;
}
.hero-title {
    font-family: 'Syne', sans-serif; font-size: 3rem; font-weight: 800;
    line-height: 1.1; margin: 0 0 0.75rem;
    background: linear-gradient(135deg, #FFFFFF, #C8D8F0);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.hero-sub  { font-size: 1.05rem; color: #8FA3C0; line-height: 1.6; max-width: 560px; margin: 0 0 1.5rem; }
.hero-stats { display: flex; gap: 2rem; flex-wrap: wrap; }
.stat-pill  { display: flex; flex-direction: column; }
.stat-num   { font-size: 1.6rem; font-weight: 700; color: #E6A000; line-height: 1; }
.stat-label { font-size: 0.72rem; font-weight: 500; color: #5A7498; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 2px; }

.card { background: #111827; border: 1px solid rgba(255,255,255,0.07); border-radius: 16px; padding: 1.75rem; }
.card-title {
    font-size: 0.7rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase;
    color: #5A7498; margin-bottom: 1.25rem; display: flex; align-items: center; gap: 8px;
}
.card-title::before { content: ""; display: inline-block; width: 16px; height: 2px; background: #E6A000; border-radius: 1px; }

.upload-hint { font-size: 0.85rem; color: #5A7498; line-height: 1.6; margin-top: 0.75rem; }
[data-testid="stFileUploaderDropzone"] {
    background: rgba(17,24,39,0.6) !important;
    border: 2px dashed rgba(230,160,0,0.3) !important;
    border-radius: 12px !important;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: rgba(230,160,0,0.7) !important; }

/* probability bars */
.prob-row  { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
.prob-name { font-size: 0.78rem; font-weight: 500; color: #8FA3C0; min-width: 128px; text-align: right; }
.prob-track { flex: 1; background: rgba(255,255,255,0.05); border-radius: 4px; height: 8px; overflow: hidden; }
.prob-fill     { height: 100%; border-radius: 4px; background: linear-gradient(90deg, #1A3A6B, #2563EB); }
.prob-fill-top { height: 100%; border-radius: 4px; background: linear-gradient(90deg, #7A4000, #E6A000); }
.prob-pct  { font-size: 0.75rem; font-weight: 600; color: #5A7498; min-width: 40px; }

/* step list */
.step-row  { display: flex; align-items: flex-start; gap: 1rem; margin-bottom: 1.25rem; }
.step-num  {
    width: 32px; height: 32px; flex-shrink: 0; border-radius: 50%;
    background: rgba(37,99,235,0.15); border: 1px solid rgba(37,99,235,0.35);
    display: flex; align-items: center; justify-content: center;
    font-size: 0.8rem; font-weight: 700; color: #60A5FA;
}
.step-body p { margin: 2px 0 0; font-size: 0.83rem; color: #5A7498; }
.step-body strong { color: #E8EDF5; }

/* signs grid */
.signs-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(112px,1fr)); gap: 10px; margin-top: 0.5rem; }
.sign-tile  { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.06); border-radius: 10px; padding: 12px 8px; text-align: center; }
.sign-tile .ti { font-size: 1.5rem; display: block; margin-bottom: 6px; }
.sign-tile .tc { font-size: 0.72rem; font-weight: 500; color: #8FA3C0; }
.sign-tile .tt { font-size: 0.63rem; color: #3D5475; margin-top: 2px; }

.waiting-box { background: rgba(255,255,255,0.02); border: 2px dashed rgba(255,255,255,0.08); border-radius: 16px; padding: 3rem; text-align: center; }
.waiting-icon  { font-size: 3.5rem; margin-bottom: 1rem; }
.waiting-title { font-size: 1.1rem; font-weight: 600; color: #3D5475; margin-bottom: 0.4rem; }
.waiting-hint  { font-size: 0.85rem; color: #2A3D56; }
.divider { border: none; border-top: 1px solid rgba(255,255,255,0.06); margin: 2rem 0; }
</style>
""", unsafe_allow_html=True)

# ── Sign metadata ────────────────────────────────────────
SIGN_META = {
    "aheadonly":    {"name": "Ahead Only",          "icon": "⬆️",  "color": "#2563EB", "action": "Drive straight ahead",            "tip": "No turning allowed at this intersection."},
    "caution":      {"name": "Caution",              "icon": "⚠️",  "color": "#EA580C", "action": "Slow down and stay alert",         "tip": "Hazard ahead — reduce speed and be ready to stop."},
    "keepright":    {"name": "Keep Right",           "icon": "↪️",  "color": "#2563EB", "action": "Stay on the right side",           "tip": "Keep to the right of the divider or obstruction."},
    "noentry":      {"name": "No Entry",             "icon": "🚫",  "color": "#DC2626", "action": "Do NOT enter this road",           "tip": "Entry is prohibited — wrong-way on a one-way road."},
    "priorityroad": {"name": "Priority Road",        "icon": "🔷",  "color": "#D97706", "action": "You have right of way",            "tip": "Traffic on this road has priority over side roads."},
    "speed30":      {"name": "Speed Limit 30 km/h",  "icon": "3️⃣0️⃣", "color": "#3B82F6", "action": "Max speed is 30 km/h",            "tip": "Common in school zones and residential streets."},
    "speed50":      {"name": "Speed Limit 50 km/h",  "icon": "5️⃣0️⃣", "color": "#3B82F6", "action": "Max speed is 50 km/h",            "tip": "Standard urban speed limit in most countries."},
    "speed60":      {"name": "Speed Limit 60 km/h",  "icon": "6️⃣0️⃣", "color": "#3B82F6", "action": "Max speed is 60 km/h",            "tip": "Typical for suburban or transitional zones."},
    "speed80":      {"name": "Speed Limit 80 km/h",  "icon": "8️⃣0️⃣", "color": "#3B82F6", "action": "Max speed is 80 km/h",            "tip": "Common on rural roads and approach highways."},
    "stop":         {"name": "Stop",                 "icon": "🛑",  "color": "#B91C1C", "action": "STOP completely before proceeding", "tip": "Full stop required — do not slow and roll."},
    "turnleft":     {"name": "Turn Left",            "icon": "↩️",  "color": "#2563EB", "action": "Turn left here",                   "tip": "Left turn is mandatory or permitted at this point."},
    "turnright":    {"name": "Turn Right",           "icon": "↪️",  "color": "#2563EB", "action": "Turn right here",                  "tip": "Right turn is mandatory or permitted at this point."},
    "yield":        {"name": "Yield",                "icon": "🔺",  "color": "#DC2626", "action": "Give way to oncoming traffic",      "tip": "Slow down and yield — stop only if traffic requires."},
}

IMG_SIZE = 64

# ── Model ────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    return (joblib.load("traffic_sign_rf.pkl"),
            joblib.load("scaler.pkl"),
            joblib.load("class_names.pkl"))

def preprocess_image(img_bgr):
    r   = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
    g   = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
    hf  = hog(g, orientations=9, pixels_per_cell=(8,8),
               cells_per_block=(2,2), block_norm="L2-Hys",
               visualize=False, feature_vector=True)
    lbp = local_binary_pattern(g, P=24, R=3, method="uniform")
    lh, _ = np.histogram(lbp.ravel(), bins=26, range=(0,26))
    lh  = lh.astype(float); lh /= (lh.sum()+1e-7)
    hsv = cv2.cvtColor(r, cv2.COLOR_BGR2HSV)
    hh = cv2.calcHist([hsv],[0],None,[18],[0,180]).flatten(); hh/=(hh.sum()+1e-7)
    sh = cv2.calcHist([hsv],[1],None,[32],[0,256]).flatten(); sh/=(sh.sum()+1e-7)
    vh = cv2.calcHist([hsv],[2],None,[32],[0,256]).flatten(); vh/=(vh.sum()+1e-7)
    return np.concatenate([hf, lh, hh, sh, vh])

def pil_to_bgr(pil_img):
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

def run_predict(img_bgr, model, scaler, class_names):
    feat   = preprocess_image(img_bgr)
    scaled = scaler.transform([feat])
    pred   = model.predict(scaled)[0]
    proba  = model.predict_proba(scaled)[0]
    pd     = dict(zip(class_names, proba))
    return pred, pd[pred]*100, pd

def hex_to_rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return f"rgba({r},{g},{b},{alpha})"

def prob_bars_html(proba_dict, top_class):
    rows = []
    for cls, prob in sorted(proba_dict.items(), key=lambda x: x[1], reverse=True):
        pct   = prob * 100
        label = SIGN_META.get(cls,{}).get("name", cls)
        fill  = "prob-fill-top" if cls == top_class else "prob-fill"
        rows.append(f"""
        <div class="prob-row">
            <span class="prob-name">{label}</span>
            <div class="prob-track"><div class="{fill}" style="width:{pct:.1f}%"></div></div>
            <span class="prob-pct">{pct:.1f}%</span>
        </div>""")
    return "\n".join(rows)

# ════════════════════════════════════════════
# HERO
# ════════════════════════════════════════════
st.markdown("""
<div class="hero">
    <div class="hero-badge">🚦 Computer Vision · Random Forest · 93.6% Accuracy</div>
    <h1 class="hero-title">Traffic Sign<br>Recognition</h1>
    <p class="hero-sub">Upload a traffic sign photo and get an instant AI-powered classification — including what the sign means and what action to take.</p>
    <div class="hero-stats">
        <div class="stat-pill"><span class="stat-num">93.6%</span><span class="stat-label">Test Accuracy</span></div>
        <div class="stat-pill"><span class="stat-num">13</span><span class="stat-label">Sign Classes</span></div>
        <div class="stat-pill"><span class="stat-num">2,496</span><span class="stat-label">Training Images</span></div>
        <div class="stat-pill"><span class="stat-num">1,872</span><span class="stat-label">Features / Image</span></div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Load model ───────────────────────────────────────────
try:
    model, scaler, class_names = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Model load failed: {e}\nEnsure traffic_sign_rf.pkl, scaler.pkl, class_names.pkl are in the same folder.")

# ════════════════════════════════════════════
# TWO COLUMNS
# ════════════════════════════════════════════
left_col, right_col = st.columns([1, 1.15], gap="large")

# ── LEFT COLUMN ──────────────────────────────────────────
with left_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">Upload a Traffic Sign</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Drop image here", type=["jpg","jpeg","png","bmp","webp"],
        label_visibility="collapsed"
    )
    st.markdown("""
    <p class="upload-hint">
        <b style="color:#8FA3C0">Accepted:</b> JPG · PNG · BMP · WebP<br>
        Best results with a <b style="color:#8FA3C0">clear, front-facing</b> photo where the sign fills most of the frame.
    </p>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Your Image</div>', unsafe_allow_html=True)
        pil_img = Image.open(uploaded_file)
        st.image(pil_img, use_container_width=True, caption="")
        st.markdown(f'<p style="font-size:0.78rem;color:#3D5475;margin-top:6px">'
                    f'{pil_img.width} × {pil_img.height} px · {uploaded_file.type.split("/")[1].upper()}</p>',
                    unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">Supported Sign Classes</div>', unsafe_allow_html=True)
    tiles = "".join(f"""
    <div class="sign-tile">
        <span class="ti">{m["icon"]}</span>
        <div class="tc">{m["name"]}</div>
        <div class="tt"><code style="color:#2A3D56;font-size:0.6rem">{k}</code></div>
    </div>""" for k, m in SIGN_META.items())
    st.markdown(f'<div class="signs-grid">{tiles}</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ── RIGHT COLUMN ─────────────────────────────────────────
with right_col:
    if not uploaded_file:
        st.markdown("""
        <div class="waiting-box">
            <div class="waiting-icon">🚦</div>
            <div class="waiting-title">Awaiting your image</div>
            <div class="waiting-hint">Upload a traffic sign photo on the left to see the prediction here.</div>
        </div>
        """, unsafe_allow_html=True)

    elif model_loaded:
        pil_img  = Image.open(uploaded_file)
        img_bgr  = pil_to_bgr(pil_img)
        pred_cls, conf, proba = run_predict(img_bgr, model, scaler, class_names)
        meta  = SIGN_META.get(pred_cls, {
            "name": pred_cls, "icon": "🪧", "color": "#4B5563",
            "action": "—", "tip": "Unknown sign type."
        })
        color = meta["color"]
        bg_rgba  = hex_to_rgba(color, 0.12)
        brd_rgba = hex_to_rgba(color, 0.33)
        glow_rgba = hex_to_rgba(color, 0.25)

        # ════════════════════════════════════
        #  PREDICTION CARD — rendered via
        #  components.v1.html() so it NEVER
        #  goes through Streamlit's markdown
        #  sanitizer. 100% reliable HTML/CSS.
        # ════════════════════════════════════
        card_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ background: #0A0E1A; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #E8EDF5; }}
.card {{
    background: linear-gradient(135deg, #111827 0%, #0F1E35 100%);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
}}
.icon-ring {{
    width: 88px; height: 88px; border-radius: 50%;
    background: {bg_rgba};
    border: 3px solid {color};
    display: flex; align-items: center; justify-content: center;
    font-size: 2.6rem;
    margin: 0 auto 1.2rem;
    box-shadow: 0 0 28px {glow_rgba};
}}
.pred-lbl {{ font-size: 0.68rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase; color: #5A7498; margin-bottom: 0.35rem; }}
.pred-name {{ font-size: 1.9rem; font-weight: 700; color: #fff; margin-bottom: 0.3rem; }}
.pred-tip  {{ font-size: 0.88rem; color: #8FA3C0; line-height: 1.55; margin-bottom: 1.4rem; }}
.bar-track {{ background: rgba(255,255,255,0.07); border-radius: 999px; height: 10px; overflow: hidden; margin-bottom: 0.4rem; }}
.bar-fill  {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg, #E6A000, #FFD84D); width: {conf:.1f}%; }}
.conf-text {{ text-align: right; font-size: 0.82rem; color: #8FA3C0; }}
.conf-num  {{ font-size: 2rem; font-weight: 700; color: #E6A000; display: block; line-height: 1.1; }}
.badge {{
    display: inline-block; padding: 6px 18px; border-radius: 999px;
    margin-top: 1.1rem; font-size: 0.78rem; font-weight: 600;
    background: {bg_rgba}; border: 1px solid {brd_rgba}; color: {color};
}}
</style>
</head>
<body>
<div class="card">
    <div class="icon-ring">{meta['icon']}</div>
    <div class="pred-lbl">Predicted Sign</div>
    <div class="pred-name">{meta['name']}</div>
    <div class="pred-tip">{meta['tip']}</div>
    <div class="bar-track"><div class="bar-fill"></div></div>
    <div class="conf-text">
        <span class="conf-num">{conf:.1f}%</span>
        Model confidence
    </div>
    <div><span class="badge">&#10145; {meta['action']}</span></div>
</div>
</body>
</html>"""
        components.html(card_html, height=455, scrolling=False)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Confidence quality banner ─────────
        if conf >= 85:
            b_bg, b_bd, b_col, b_ic = "rgba(21,128,61,0.12)","rgba(21,128,61,0.35)","#4ADE80","✅"
            b_txt = "High confidence — reliable prediction"
        elif conf >= 65:
            b_bg, b_bd, b_col, b_ic = "rgba(161,98,7,0.12)","rgba(161,98,7,0.35)","#FCD34D","⚠️"
            b_txt = "Moderate confidence — try a clearer or closer image"
        else:
            b_bg, b_bd, b_col, b_ic = "rgba(185,28,28,0.12)","rgba(185,28,28,0.35)","#FCA5A5","❌"
            b_txt = "Low confidence — sign may not be clearly visible"

        st.markdown(
            f'<div style="background:{b_bg};border:1px solid {b_bd};border-radius:10px;'
            f'padding:12px 18px;font-size:0.85rem;color:{b_col};display:flex;align-items:center;gap:10px;">'
            f'{b_ic}&nbsp;{b_txt}</div>',
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Probability breakdown ─────────────
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Class Probability Breakdown</div>', unsafe_allow_html=True)
        st.markdown(
            '<p style="font-size:0.8rem;color:#5A7498;margin-bottom:1rem">'
            'Confidence the model assigns to each of the 13 sign classes — sorted highest to lowest.</p>',
            unsafe_allow_html=True
        )
        st.markdown(prob_bars_html(proba, pred_cls), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ════════════════════════════════════════════
# HOW IT WORKS
# ════════════════════════════════════════════
st.markdown('<hr class="divider">', unsafe_allow_html=True)
how_col, model_col = st.columns(2, gap="large")

with how_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">How to Use This App</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="step-row"><div class="step-num">1</div><div class="step-body">
        <strong>Take or select a traffic sign photo</strong>
        <p>Clear, well-lit, front-facing photos give the best results.</p>
    </div></div>
    <div class="step-row"><div class="step-num">2</div><div class="step-body">
        <strong>Upload the image</strong>
        <p>Use the uploader on the left — JPG, PNG, BMP and WebP accepted.</p>
    </div></div>
    <div class="step-row"><div class="step-num">3</div><div class="step-body">
        <strong>Read the prediction</strong>
        <p>See the predicted class, confidence score, and what action to take.</p>
    </div></div>
    <div class="step-row"><div class="step-num">4</div><div class="step-body">
        <strong>Check the probability chart</strong>
        <p>Review confidence for all 13 classes — useful for borderline cases.</p>
    </div></div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with model_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">Model & Feature Pipeline</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="step-row"><div class="step-num">①</div><div class="step-body">
        <strong>HOG — Shape Features (1,764)</strong>
        <p>Captures edge directions — tells apart octagon (Stop), triangle (Yield), circle (Speed) and arrow shapes.</p>
    </div></div>
    <div class="step-row"><div class="step-num">②</div><div class="step-body">
        <strong>LBP — Texture Features (26)</strong>
        <p>Captures numeral micro-texture — critical for telling 30 / 50 / 60 / 80 apart inside speed-limit circles.</p>
    </div></div>
    <div class="step-row"><div class="step-num">③</div><div class="step-body">
        <strong>HSV Colour Histogram (82)</strong>
        <p>Encodes sign colour: red = Stop/No Entry, yellow = Caution/Priority, blue = direction signs.</p>
    </div></div>
    <div class="step-row"><div class="step-num">④</div><div class="step-body">
        <strong>Random Forest — 300 Trees</strong>
        <p>Trained on 1,996 images, tested on 500. Achieves <b style="color:#E6A000">93.6% accuracy</b>.</p>
    </div></div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ── Footer ───────────────────────────────────────────────
st.markdown('<hr class="divider">', unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center;padding:1rem 0 2rem">
    <p style="font-size:0.78rem;color:#2A3D56;margin:0">
        Traffic Sign Recognition · Random Forest + HOG + LBP + HSV · Built with Streamlit
    </p>
    <p style="font-size:0.72rem;color:#1E2D40;margin:4px 0 0">
        2,496 training images · 13 classes · 80/20 stratified split
    </p>
</div>
""", unsafe_allow_html=True)