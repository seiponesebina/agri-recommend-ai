from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st


# ==================================================
# 1. Project paths
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "crop_model.joblib"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_COMPARISON_IMAGE = OUTPUT_DIR / "model_comparison.png"
MODEL_COMPARISON_CSV = OUTPUT_DIR / "model_comparison.csv"
METRICS_JSON = OUTPUT_DIR / "metrics.json"


# ==================================================
# 2. Page config
# ==================================================

st.set_page_config(
    page_title="AgriRecommend AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ==================================================
# 3. Styling
# ==================================================
# Note: Streamlit styling relies on internal CSS selectors that can change
# between Streamlit versions. If the look breaks after an upgrade, this block
# is the first place to check.

st.markdown(
    """
    <link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --soil:        #2c2118;
            --bark:        #4a3826;
            --clay:        #b6552f;
            --clay-deep:   #93421f;
            --wheat:       #d9a441;
            --leaf:        #4f7a3a;
            --leaf-deep:   #355626;
            --paper:       #f7f3ea;
            --paper-2:     #efe7d6;
            --line:        rgba(74, 56, 38, 0.14);
            --muted:       #6f6453;
        }

        .stApp {
            background:
                radial-gradient(1200px 500px at 12% -5%, rgba(217,164,65,0.16), transparent 60%),
                radial-gradient(1000px 600px at 100% 0%, rgba(79,122,58,0.12), transparent 55%),
                linear-gradient(180deg, var(--paper) 0%, var(--paper-2) 100%);
        }

        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 4rem;
            max-width: 1180px;
        }

        h1, h2, h3, h4 { font-family: 'Fraunces', Georgia, serif !important; color: var(--soil); }
        html, body, [class*="css"], p, label, span, div { font-family: 'Inter', sans-serif; }

        /* ---------- Hero ---------- */
        .hero {
            position: relative;
            background:
                radial-gradient(700px 240px at 88% 12%, rgba(217,164,65,0.30), transparent 70%),
                linear-gradient(135deg, var(--leaf-deep) 0%, var(--leaf) 58%, #6b9450 100%);
            color: #fbfaf4;
            padding: 2.6rem 2.4rem;
            border-radius: 26px;
            box-shadow: 0 24px 50px rgba(44, 33, 24, 0.26);
            overflow: hidden;
            margin-bottom: 1.6rem;
        }
        .hero::after {
            content: "🌾";
            position: absolute;
            right: 1.6rem; bottom: -1.2rem;
            font-size: 7rem; opacity: 0.16;
            transform: rotate(-12deg);
        }
        .hero-eyebrow {
            font-size: 0.78rem; font-weight: 700; letter-spacing: 0.22em;
            text-transform: uppercase; opacity: 0.85; margin-bottom: 0.5rem;
        }
        .hero-title {
            font-family: 'Fraunces', serif !important;
            font-size: 3.1rem; font-weight: 700; line-height: 1.02;
            letter-spacing: -1px; margin-bottom: 0.5rem; color: #fbfaf4;
        }
        .hero-sub {
            font-size: 1.05rem; max-width: 660px; line-height: 1.6; opacity: 0.95;
        }
        .hero-pills { margin-top: 1rem; }
        .hero-pill {
            display: inline-block; background: rgba(255,255,255,0.16);
            border: 1px solid rgba(255,255,255,0.28); padding: 0.4rem 0.8rem;
            border-radius: 999px; margin-right: 0.4rem; margin-bottom: 0.4rem;
            font-size: 0.8rem; font-weight: 600;
        }

        /* ---------- Cards ---------- */
        .card {
            background: rgba(255,255,255,0.78);
            border: 1px solid var(--line);
            border-radius: 22px; padding: 1.5rem 1.6rem;
            box-shadow: 0 10px 28px rgba(44, 33, 24, 0.07);
            backdrop-filter: blur(4px);
            margin-bottom: 1rem;
        }
        .section-label {
            font-family: 'Fraunces', serif !important;
            font-size: 1.15rem; font-weight: 600; color: var(--bark);
            margin-bottom: 0.2rem;
        }
        .muted { color: var(--muted); line-height: 1.6; font-size: 0.92rem; }

        /* ---------- Result ---------- */
        .result {
            background: linear-gradient(135deg, #ffffff 0%, #fbf6ea 100%);
            border: 1px solid var(--line);
            border-left: 8px solid var(--clay);
            border-radius: 22px; padding: 1.7rem 1.8rem;
            box-shadow: 0 18px 38px rgba(44, 33, 24, 0.12);
        }
        .result-eyebrow {
            font-size: 0.74rem; font-weight: 700; letter-spacing: 0.18em;
            text-transform: uppercase; color: var(--clay-deep); margin-bottom: 0.3rem;
        }
        .result-crop {
            font-family: 'Fraunces', serif !important;
            font-size: 2.6rem; font-weight: 700; color: var(--soil);
            line-height: 1.05; margin-bottom: 0.5rem;
        }
        .conf-bar-track {
            height: 10px; background: rgba(74,56,38,0.10);
            border-radius: 999px; overflow: hidden; margin: 0.5rem 0 0.3rem;
        }
        .conf-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, var(--wheat), var(--clay));
            border-radius: 999px;
        }

        /* ---------- Eval strip ---------- */
        .stat {
            background: rgba(255,255,255,0.7);
            border: 1px solid var(--line); border-radius: 18px;
            padding: 1rem 1.1rem; text-align: left; height: 100%;
        }
        .stat-num {
            font-family: 'Fraunces', serif !important;
            font-size: 1.9rem; font-weight: 700; color: var(--leaf-deep); line-height: 1;
        }
        .stat-label {
            font-size: 0.78rem; font-weight: 600; letter-spacing: 0.06em;
            text-transform: uppercase; color: var(--muted); margin-top: 0.35rem;
        }

        .note {
            background: #fcf3df; border: 1px solid rgba(217,164,65,0.4);
            border-left: 6px solid var(--wheat); color: #5a4715;
            padding: 0.9rem 1.1rem; border-radius: 14px; line-height: 1.55;
            font-size: 0.9rem;
        }

        /* ---------- Buttons ---------- */
        div.stButton > button {
            width: 100%; border-radius: 13px; padding: 0.7rem 1rem;
            font-weight: 700; font-family: 'Inter', sans-serif;
            background: var(--soil); color: #f7f3ea;
            border: 1px solid var(--bark); transition: 0.18s ease;
        }
        div.stButton > button:hover {
            background: var(--bark); color: #fff; transform: translateY(-1px);
            box-shadow: 0 10px 22px rgba(44,33,24,0.2);
        }
        /* Primary predict button */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, var(--clay) 0%, var(--clay-deep) 100%);
            border: none; color: #fff; font-size: 1.02rem; padding: 0.85rem;
        }
        div.stButton > button[kind="primary"]:hover {
            box-shadow: 0 14px 30px rgba(147,66,31,0.35);
        }

        #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# 4. Load model + helpers
# ==================================================

@st.cache_resource
def load_model_bundle():
    if not MODEL_PATH.exists():
        st.error("Model file not found. Run `python train_model.py` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


def load_json_if_exists(path):
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    return None


# Realistic preset profiles (illustrative single-crop conditions, so the demo
# starts from a sensible real-world point rather than the meaningless
# all-crop average). Values are typical of each crop in the source dataset.
PRESETS = {
    "Maize":  {"N": 78,  "P": 48, "K": 20,  "temperature": 23.0, "humidity": 65.0, "ph": 6.2, "rainfall": 85.0},
    "Rice":   {"N": 80,  "P": 48, "K": 40,  "temperature": 24.0, "humidity": 82.0, "ph": 6.4, "rainfall": 230.0},
    "Cotton": {"N": 118, "P": 46, "K": 20,  "temperature": 24.0, "humidity": 80.0, "ph": 6.9, "rainfall": 80.0},
    "Banana": {"N": 100, "P": 82, "K": 50,  "temperature": 27.0, "humidity": 80.0, "ph": 6.0, "rainfall": 105.0},
}


def crop_guidance(crop_name):
    crop = crop_name.lower()
    guidance = {
        "rice": "Rice usually needs high water availability. Check whether rainfall and irrigation are realistic for your area.",
        "maize": "Maize is widely grown across Africa, but yield depends strongly on rainfall timing, soil fertility, and drought management.",
        "chickpea": "Chickpea can suit drier conditions, but soil drainage and disease monitoring still matter.",
        "kidneybeans": "Beans need careful moisture management and can be sensitive to heat during flowering.",
        "pigeonpeas": "Pigeon peas are hardy and fit semi-arid systems better than many high-water crops.",
        "mothbeans": "Moth beans are drought-tolerant legumes, useful in dryland farming contexts.",
        "mungbean": "Mung beans are short-duration legumes, often useful where rainfall windows are limited.",
        "blackgram": "Black gram benefits from warm conditions but still needs appropriate soil moisture.",
        "lentil": "Lentils prefer cooler growing conditions and may not suit all warm climates.",
        "pomegranate": "Pomegranate tolerates drier conditions but needs proper orchard management.",
        "banana": "Banana usually needs high moisture and is unsuited to dry regions without reliable irrigation.",
        "mango": "Mango suits warm climates, but long-term orchard planning and water access matter.",
        "grapes": "Grapes require careful climate, soil, and disease management; validate local suitability.",
        "watermelon": "Watermelon grows well in warm conditions but needs water during fruit development.",
        "muskmelon": "Muskmelon prefers warm conditions and controlled water management.",
        "apple": "Apple typically needs cooler conditions and may not suit hot semi-arid climates.",
        "orange": "Orange depends on temperature, irrigation, and disease management.",
        "papaya": "Papaya prefers warm, humid conditions and is sensitive to cold and water stress.",
        "coconut": "Coconut needs humid tropical conditions, unlikely to suit semi-arid regions.",
        "cotton": "Cotton tolerates heat but needs careful pest and water management.",
        "jute": "Jute needs warm, humid conditions with high water availability.",
        "coffee": "Coffee requires specific altitude, temperature, moisture, and shade conditions.",
    }
    return guidance.get(
        crop,
        "Use this as a starting point only. Validate with local soil tests, climate data, and extension advice.",
    )


bundle = load_model_bundle()
model = bundle["model"]
features = bundle["features"]
ranges = bundle["feature_ranges"]
metrics = bundle.get("metrics", {}) or load_json_if_exists(METRICS_JSON) or {}
acc = metrics.get("test_accuracy", bundle.get("accuracy"))
mf1 = metrics.get("test_macro_f1", bundle.get("macro_f1"))
n_classes = metrics.get("number_of_classes", len(getattr(model, "classes_", [])))
selected_model = metrics.get("selected_model", "Random Forest")


# Initialise slider state from a sensible preset (not the all-crop mean)
for key, val in PRESETS["Maize"].items():
    st.session_state.setdefault(key, val)


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


# ==================================================
# 5. Hero
# ==================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-eyebrow">Machine Learning · Crop Recommendation</div>
        <div class="hero-title">AgriRecommend&nbsp;AI</div>
        <div class="hero-sub">
            Enter soil nutrients and climate conditions, and a trained classifier suggests
            the most suitable crop — with its confidence and a plain-language caveat.
        </div>
        <div class="hero-pills">
            <span class="hero-pill">Scikit-learn</span>
            <span class="hero-pill">Random Forest</span>
            <span class="hero-pill">Streamlit</span>
            <span class="hero-pill">Cross-validated</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# 6. Main: inputs (left) + result (right)
# ==================================================

left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown('<div class="section-label">Try a starting point</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="muted">Load typical conditions for one crop, then adjust the sliders.</p>',
        unsafe_allow_html=True,
    )
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.button("Maize", on_click=apply_preset, args=("Maize",))
    with p2:
        st.button("Rice", on_click=apply_preset, args=("Rice",))
    with p3:
        st.button("Cotton", on_click=apply_preset, args=("Cotton",))
    with p4:
        st.button("Banana", on_click=apply_preset, args=("Banana",))

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        N = st.slider("Nitrogen (N)", int(ranges["N"]["min"]), int(ranges["N"]["max"]),
                      key="N", help="Supports leaf and stem growth.")
        K = st.slider("Potassium (K)", int(ranges["K"]["min"]), int(ranges["K"]["max"]),
                      key="K", help="Supports stress resistance and plant strength.")
        humidity = st.slider("Humidity (%)", float(ranges["humidity"]["min"]), float(ranges["humidity"]["max"]),
                             key="humidity", help="Relative humidity.")
        rainfall = st.slider("Rainfall (mm)", float(ranges["rainfall"]["min"]), float(ranges["rainfall"]["max"]),
                             key="rainfall", help="Rainfall as recorded in the dataset.")
    with c2:
        P = st.slider("Phosphorus (P)", int(ranges["P"]["min"]), int(ranges["P"]["max"]),
                      key="P", help="Supports root development and maturity.")
        temperature = st.slider("Temperature (°C)", float(ranges["temperature"]["min"]), float(ranges["temperature"]["max"]),
                                key="temperature", help="Average temperature.")
        ph = st.slider("Soil pH", float(ranges["ph"]["min"]), float(ranges["ph"]["max"]),
                       key="ph", help="Soil acidity / alkalinity.")

    predict = st.button("🌱  Recommend best crop", type="primary")

input_df = pd.DataFrame([{
    "N": st.session_state["N"], "P": st.session_state["P"], "K": st.session_state["K"],
    "temperature": st.session_state["temperature"], "humidity": st.session_state["humidity"],
    "ph": st.session_state["ph"], "rainfall": st.session_state["rainfall"],
}])[features]

with right:
    if predict:
        pred = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]
        order = proba.argsort()[::-1]
        labels = model.classes_
        top_conf = float(proba[order[0]])

        st.markdown(
            f"""
            <div class="result">
                <div class="result-eyebrow">Recommended crop</div>
                <div class="result-crop">{pred.title()}</div>
                <div class="muted" style="margin-bottom:0.2rem;">Model confidence · {top_conf:.0%}</div>
                <div class="conf-bar-track"><div class="conf-bar-fill" style="width:{top_conf*100:.0f}%"></div></div>
                <p class="muted" style="margin-top:0.9rem;">{crop_guidance(pred)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div style="height:0.6rem"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Other strong candidates</div>', unsafe_allow_html=True)
        alt = pd.DataFrame({
            "Crop": [labels[i].title() for i in order[1:5]],
            "Confidence": [float(proba[i]) for i in order[1:5]],
        })
        st.dataframe(
            alt.style.format({"Confidence": "{:.1%}"}),
            use_container_width=True, hide_index=True,
        )
    else:
        st.markdown(
            """
            <div class="card" style="min-height:280px; display:flex; flex-direction:column; justify-content:center;">
                <div class="section-label">Your recommendation appears here</div>
                <p class="muted">
                    Pick a preset or set the sliders, then press <strong>Recommend best crop</strong>.
                    You'll get the top crop, the model's confidence, and the next strongest alternatives.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==================================================
# 7. Slim evaluation strip
# ==================================================

st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
st.markdown('<div class="section-label">How the model was validated</div>', unsafe_allow_html=True)
st.markdown(
    '<p class="muted">A single accuracy score can mislead on a clean dataset — so the model was checked '
    'against a dummy baseline and 5-fold cross-validation, and compared across several algorithms.</p>',
    unsafe_allow_html=True,
)

s1, s2, s3, s4 = st.columns(4)
def stat(col, num, label):
    with col:
        st.markdown(f'<div class="stat"><div class="stat-num">{num}</div><div class="stat-label">{label}</div></div>',
                    unsafe_allow_html=True)

stat(s1, selected_model, "Selected model")
stat(s2, f"{acc:.1%}" if acc is not None else "—", "Test accuracy")
stat(s3, f"{mf1:.1%}" if mf1 is not None else "—", "Test macro F1")
stat(s4, str(n_classes) if n_classes else "—", "Crop classes")

if MODEL_COMPARISON_IMAGE.exists():
    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    with st.expander("See the model comparison chart"):
        st.image(str(MODEL_COMPARISON_IMAGE),
                 caption="5-fold cross-validated comparison. The near-zero baseline confirms the task isn't trivially solved by guessing.",
                 use_container_width=True)

st.markdown(
    """
    <div style="height:1rem"></div>
    <div class="note">
        <strong>Honest framing:</strong> a learning / portfolio prototype trained on a public crop-recommendation
        dataset (Indian agronomic conditions). It demonstrates an end-to-end ML workflow and model evaluation —
        it is <em>not</em> localized for Botswana and does not replace soil testing or extension advice.
    </div>
    """,
    unsafe_allow_html=True,
)
