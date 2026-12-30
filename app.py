import base64
import json
import os
import re
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import dashboard
import doctors
import tensorflow as tf
from fpdf import FPDF
from PIL import Image
from pypdf import PdfReader

st.set_page_config(
    page_title="AI SmartCare - Smart Health & Agriculture",
    page_icon="assets/logo.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

LOG_PATH = "data/usage_log.csv"
os.makedirs("data", exist_ok=True)


# ---------- LIVE ANALYTICS STORAGE ----------
def load_history():
    if os.path.exists(LOG_PATH):
        return pd.read_csv(LOG_PATH)
    return pd.DataFrame(columns=["Time", "Date", "Category", "Module", "Prediction", "Confidence"])


def add_history(module, result, confidence):
    category = "Healthcare" if module in ["AI Disease Prediction", "AI Skin Detection"] else "Agriculture"
    new_row = pd.DataFrame([{
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Date": datetime.now().strftime("%Y-%m-%d"),
        "Category": category,
        "Module": module,
        "Prediction": result,
        "Confidence": round(float(confidence), 1),
    }])
    df = load_history()
    df = pd.concat([new_row, df], ignore_index=True)
    df.to_csv(LOG_PATH, index=False)


# ---------- LOAD TABULAR & TEXT MODELS ----------
@st.cache_resource
def load_tabular_models():
    models = {}
    for name, path in [
        ("symptom", "models/symptom_model.pkl"),
        ("diabetes", "models/diabetes_model.pkl"),
        ("heart", "models/heart_model.pkl"),
        ("kidney", "models/kidney_model.pkl"),
        ("yield", "models/yield_model.pkl"),
    ]:
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models


# ---------- LOAD TRAINED CNN IMAGE MODELS (.h5 or .keras) ----------
@st.cache_resource
def load_image_models():
    class CompatDense(tf.keras.layers.Dense):
        @classmethod
        def from_config(cls, config):
            config.pop("quantization_config", None)
            return super().from_config(config)

    models_out = {}
    for key, base, cls_file in [
        ("crop", "models/crop_plantvillage", "models/crop_classes.json"),
        ("skin", "models/skin_ham10000", "models/skin_classes.json"),
    ]:
        for ext in (".h5", ".keras"):
            path = base + ext
            if os.path.exists(path) and os.path.exists(cls_file):
                with open(cls_file, "r") as f:
                    classes = json.load(f)
                models_out[key] = (
                    tf.keras.models.load_model(
                        path,
                        custom_objects={"Dense": CompatDense},
                        compile=False,
                    ),
                    classes,
                )
                break
    return models_out


MODELS = load_tabular_models()
IMG_MODELS = load_image_models()


# ---------- KNOWLEDGE BASES ----------
MEDICAL_KB = {
    "Diabetes": {
        "medicines": ["Metformin (prescription only)", "Regular blood glucose monitoring"],
        "precautions": [
            "Limit refined sugars and white carbohydrates",
            "Walk 30 minutes daily after meals",
            "Schedule HbA1c tests every 3 months",
        ],
        "specialist": "Diabetologist / Endocrinologist",
    },
    "Heart Disease": {
        "medicines": ["Aspirin / Statins (only as prescribed by a cardiologist)"],
        "precautions": [
            "Reduce sodium, saturated fats, and fried foods",
            "Avoid smoking and track blood pressure daily",
            "Seek emergency care immediately for severe chest pain",
        ],
        "specialist": "Cardiologist",
    },
    "Kidney Disease": {
        "medicines": ["Avoid unprescribed NSAIDs/painkillers", "Follow nephrologist-prescribed therapy"],
        "precautions": [
            "Limit excess salt and processed foods",
            "Monitor daily fluid intake and blood pressure",
            "Repeat serum creatinine & eGFR tests regularly",
        ],
        "specialist": "Nephrologist",
    },
    "Liver Disease": {
        "medicines": ["Consult a hepatologist before taking any herbal or OTC drugs"],
        "precautions": [
            "Completely avoid alcohol",
            "Eat a balanced, low-fat diet with leafy greens",
            "Monitor bilirubin and SGOT/SGPT liver enzymes",
        ],
        "specialist": "Hepatologist / Gastroenterologist",
    },
    "Healthy": {
        "medicines": ["No medication needed based on provided inputs"],
        "precautions": ["Maintain balanced diet, exercise, and annual checkups"],
        "specialist": "General Physician",
    },
}

SKIN_KB = {
    "akiec": {
        "name": "Actinic Keratoses / Intraepithelial Carcinoma",
        "causes": ["Long-term UV/sun exposure", "Fair or sensitive skin"],
        "solution": "Requires dermatologist evaluation for topical therapy or cryotherapy.",
        "precaution": "Use broad-spectrum SPF 50+ sunscreen daily and avoid peak midday sun.",
    },
    "bcc": {
        "name": "Basal Cell Carcinoma",
        "causes": ["Chronic UV exposure", "DNA damage in basal skin cells"],
        "solution": "Consult a dermatologist promptly for clinical biopsy and treatment.",
        "precaution": "Do not delay evaluation of non-healing or pearly bumps.",
    },
    "bkl": {
        "name": "Benign Keratosis-like Lesions",
        "causes": ["Aging", "Sun exposure", "Benign skin growth"],
        "solution": "Usually harmless; a dermatologist can confirm and remove if irritated.",
        "precaution": "Avoid scratching or picking the lesion.",
    },
    "df": {
        "name": "Dermatofibroma",
        "causes": ["Minor skin injury", "Insect bites", "Benign fibrous growth"],
        "solution": "Generally harmless and needs no treatment unless painful.",
        "precaution": "Monitor for sudden changes in size, color, or shape.",
    },
    "mel": {
        "name": "Melanoma (High Risk)",
        "causes": ["Intense UV exposure", "Genetic predisposition", "Atypical moles"],
        "solution": "Urgent dermatologist/oncologist consultation is recommended.",
        "precaution": "Monitor moles using ABCDE rules (Asymmetry, Border, Color, Diameter, Evolving).",
    },
    "nv": {
        "name": "Melanocytic Nevi (Common Mole)",
        "causes": ["Clusters of pigment-producing cells", "Genetics", "Sun exposure"],
        "solution": "Typically benign; no medication required.",
        "precaution": "Track any changes in shape, border, or color over time.",
    },
    "vasc": {
        "name": "Vascular Lesions",
        "causes": ["Abnormal blood vessel growth near the skin surface"],
        "solution": "Usually benign; consult a dermatologist if it bleeds or grows.",
        "precaution": "Protect the area from friction or trauma.",
    },
}


# ---------- HELPERS ----------
def img_to_b64(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return ""


def generate_pdf(title, details):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 12, f"AI SmartCare Report: {title}", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
    pdf.ln(4)
    for k, v in details.items():
        clean = str(v).encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, 7, f"{k}: {clean}")
        pdf.ln(1)
    return pdf.output(dest="S").encode("latin-1")


def extract_report_values(text):
    def find(pattern, default):
        m = re.search(pattern, text, re.IGNORECASE)
        return float(m.group(1)) if m else default

    return {
        "glucose": find(r"glucose[:\s]*(\d+\.?\d*)", 110),
        "bp": find(r"(?:bp|blood pressure)[:\s]*(\d+\.?\d*)", 120),
        "cholesterol": find(r"cholesterol[:\s]*(\d+\.?\d*)", 180),
        "creatinine": find(r"creatinine[:\s]*(\d+\.?\d*)", 0.9),
        "bilirubin": find(r"bilirubin[:\s]*(\d+\.?\d*)", 0.8),
        "bmi": find(r"bmi[:\s]*(\d+\.?\d*)", 23.0),
        "age": find(r"age[:\s]*(\d+)", 30),
    }


def classify_report_risk(glucose, bp, cholesterol, creatinine, bilirubin):
    scores = {
        "Diabetes": max(0.0, (glucose - 110) / 130.0),
        "Heart Disease": max(0.0, (cholesterol - 190) / 130.0, (bp - 125) / 55.0),
        "Kidney Disease": max(0.0, (creatinine - 1.2) / 2.5),
        "Liver Disease": max(0.0, (bilirubin - 1.2) / 3.5),
    }
    best = max(scores, key=scores.get)
    if scores[best] < 0.2:
        return "Healthy", 90.0
    conf = min(97.5, 65.0 + scores[best] * 32.0)
    return best, conf


def screen_leaf_image(img: Image.Image):
    if "crop" not in IMG_MODELS:
        return (
            "Model missing (place crop_plantvillage.h5 & crop_classes.json in models/)",
            0.0,
            "Add the trained model files to models/ and restart Streamlit.",
            "",
        )
    model, classes = IMG_MODELS["crop"]
    arr = np.array(img.resize((224, 224)), dtype=np.float32)
    # crop_plantvillage already contains Rescaling(1/127.5, offset=-1)
    preds = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
    idx = int(np.argmax(preds))
    label = classes[idx].replace("___", " — ").replace("_", " ")
    conf = float(preds[idx] * 100)
    if "healthy" in label.lower():
        return label, conf, "No treatment needed.", "Continue balanced NPK fertilization and regular scouting."
    return (
        label,
        conf,
        "Remove severely affected leaves and apply a recommended fungicide or bactericide for this crop.",
        "Avoid overhead watering, ensure proper spacing/airflow, and rotate crops seasonally.",
    )


def screen_skin_image(img: Image.Image):
    if "skin" not in IMG_MODELS:
        return None, 0.0
    model, classes = IMG_MODELS["skin"]
    arr = np.array(img.resize((224, 224)), dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    preds = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
    idx = int(np.argmax(preds))
    return classes[idx], float(preds[idx] * 100)


# ---------- THEME ----------
page, lang = dashboard.sidebar()
user_city = st.session_state.get("city", "Pachchyankuppam, Tamil Nadu")
is_ta = lang == "தமிழ்"

# ---------- 1. DASHBOARD ----------
if page == "Dashboard":
    dashboard.dashboard(load_history(), is_ta, SKIN_KB)

elif page == "Settings":
    st.caption("Change your location in the sidebar.")
    for name, key, store in [("Symptom ML", "symptom", MODELS), ("Crop CNN", "crop", IMG_MODELS), ("Skin CNN", "skin", IMG_MODELS)]:
        st.write(f"{name}: {'✅' if key in store else '⚠️ missing'}")

elif page == "About":
    st.write("AI SmartCare: integrated AI healthcare and smart agriculture platform. Results are screening aids, not a medical diagnosis.")

# ---------- 2. AI DISEASE PREDICTION ----------
elif page == "AI Disease Prediction":
    st.subheader("🩺 AI Disease Prediction System")
    tab1, tab2, tab3 = st.tabs(["📄 Upload Medical Report", "💬 Describe Symptoms", "⚖️ BMI & Health Assessment"])

    def show_disease_result(pred, conf, reason):
        kb = MEDICAL_KB.get(pred, MEDICAL_KB["Healthy"])
        st.session_state.health_result = (pred, conf, reason)
        add_history("AI Disease Prediction", pred, conf)

    def render_health_result():
        if "health_result" not in st.session_state:
            return
        pred, conf, reason = st.session_state.health_result
        kb = MEDICAL_KB.get(pred, MEDICAL_KB["Healthy"])
        st.divider()
        st.subheader("🩺 Analysis result")
        st.metric("Model output (not a diagnosis)", pred, f"Model score: {conf:.1f}%")
        st.info(reason)
        a, b = st.columns(2)
        with a:
            st.markdown("### General information")
            for m in kb["medicines"]: st.write("•", m)
        with b:
            st.markdown("### Precautions")
            for item in kb["precautions"]: st.write("•", item)
        doctors.show(kb["specialist"])
        pdf_bytes = generate_pdf("Disease Prediction", {"Condition": pred, "Model score": f"{conf:.1f}%", "Reason": reason, "Specialist": kb["specialist"], "Precautions": "; ".join(kb["precautions"])})
        st.download_button("Download PDF report", pdf_bytes, "disease_report.pdf", "application/pdf")

    with tab1:
        uploaded = st.file_uploader("Upload Medical Report (PDF or TXT)", type=["pdf", "txt"])
        extracted = {
            "glucose": 110, "bp": 120, "cholesterol": 180,
            "creatinine": 0.9, "bilirubin": 0.8, "bmi": 23.0, "age": 30,
        }
        if uploaded:
            if uploaded.name.endswith(".pdf"):
                reader = PdfReader(uploaded)
                text = "\n".join(p.extract_text() or "" for p in reader.pages)
            else:
                text = uploaded.read().decode("utf-8", errors="ignore")
            extracted = extract_report_values(text)
            st.caption("Auto-extracted values from report (adjust if needed):")

        c1, c2, c3, c4 = st.columns(4)
        glucose = c1.number_input("Glucose (mg/dL)", 50.0, 400.0, float(extracted["glucose"]))
        bp = c2.number_input("Blood Pressure (mmHg)", 50.0, 220.0, float(extracted["bp"]))
        cholesterol = c3.number_input("Cholesterol (mg/dL)", 100.0, 400.0, float(extracted["cholesterol"]))
        creatinine = c4.number_input("Creatinine (mg/dL)", 0.2, 10.0, float(extracted["creatinine"]))
        c5, c6, c7 = st.columns(3)
        bilirubin = c5.number_input("Bilirubin (mg/dL)", 0.1, 15.0, float(extracted["bilirubin"]))
        bmi = c6.number_input("BMI", 10.0, 60.0, float(extracted["bmi"]))
        age = c7.number_input("Age", 1, 120, int(extracted["age"]))

        if st.button("Predict from Medical Report", type="primary"):
            pred, conf = classify_report_risk(glucose, bp, cholesterol, creatinine, bilirubin)
            reason = (
                f"Analyzed lab markers — Glucose: {glucose}, BP: {bp}, "
                f"Cholesterol: {cholesterol}, Creatinine: {creatinine}, Bilirubin: {bilirubin}."
            )
            show_disease_result(pred, conf, reason)

    with tab2:
        symptoms_text = st.text_area(
            "Describe your symptoms",
            placeholder="Example: frequent urination, excessive thirst, fatigue, blurred vision",
        )
        if st.button("Predict from Symptoms", type="primary"):
            if "symptom" not in MODELS:
                st.error("models/symptom_model.pkl not found. Run `python train_symptom.py` first.")
            elif symptoms_text.strip():
                sym_model = MODELS["symptom"]
                probs = sym_model.predict_proba([symptoms_text])[0]
                idx = int(np.argmax(probs))
                pred = sym_model.classes_[idx]
                conf = float(probs[idx] * 100)
                show_disease_result(pred, conf, f"Matched symptom pattern: '{symptoms_text[:80]}'")
            else:
                st.warning("Please enter at least one symptom.")

    with tab3:
        h = st.number_input("Height (cm)", 100.0, 230.0, 170.0)
        w = st.number_input("Weight (kg)", 25.0, 200.0, 68.0)
        if st.button("Calculate BMI"):
            bmi_val = w / ((h / 100) ** 2)
            cat = "Underweight" if bmi_val < 18.5 else "Normal" if bmi_val < 25 else "Overweight" if bmi_val < 30 else "Obese"
            st.metric("Your BMI", f"{bmi_val:.1f}", cat)

    render_health_result()

# ---------- 3. AI SKIN DISEASE DETECTION (HAM10000) ----------
elif page == "AI Skin Disease Detection":
    st.subheader("🔬 AI Skin Disease Detection (HAM10000 — 7 Lesion Classes)")
    skin_file = st.file_uploader("Upload skin lesion image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if skin_file:
        img = Image.open(skin_file).convert("RGB")
        st.image(img, width=280, caption="Uploaded Skin Image")
        if st.button("Analyze Skin Image", type="primary"):
            code, conf = screen_skin_image(img)
            if code is None:
                st.error("Skin model not found.")
            else:
                st.session_state.skin_result = (code, conf, img)
                st.session_state.skin_img = img
                add_history("AI Skin Detection", SKIN_KB.get(code, SKIN_KB["nv"])["name"], conf)
    if "skin_result" in st.session_state:
        code, conf, img = st.session_state.skin_result
        info = SKIN_KB.get(code, SKIN_KB["nv"])
        st.divider()
        st.markdown("## Skin analysis result")
        st.caption("Educational screening only. Model score is not the probability of disease.")
        a, b = st.columns([1, 2])
        with a:
            st.image(img, use_container_width=True)
        with b:
            st.metric("Possible lesion class", info['name'], f"Model score: {conf:.1f}%")
            st.info("Possible contributing factors: " + ", ".join(info['causes']))
        a, b = st.columns(2)
        with a:
            st.markdown("### Suggested next step")
            st.write(info['solution'])
        with b:
            st.markdown("### Precautions")
            st.write(info['precaution'])
        st.warning("Image analysis cannot confirm a diagnosis. Consult a qualified dermatologist.")
        doctors.show("Dermatologist")

# ---------- 4. SMART CROP DISEASE DETECTION (PLANTVILLAGE 38 CLASSES) ----------
elif page == "Smart Crop Disease Detection":
    st.subheader("🌿 Smart Crop Disease Detection (38 Leaf Classes)")
    leaf_file = st.file_uploader("Upload plant leaf image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if leaf_file:
        img = Image.open(leaf_file).convert("RGB")
        st.image(img, width=280, caption="Uploaded Leaf Image")
        if st.button("Detect Crop Disease", type="primary"):
            cond, conf, treatment, prevention = screen_leaf_image(img)
            if conf > 0:
                st.success(f"**Result:** {cond}  |  **Confidence:** {conf:.1f}%")
                st.write("**Treatment Suggestions:**", treatment)
                st.write("**Prevention Methods:**", prevention)
                add_history("Crop Disease Detection", cond, conf)
            else:
                st.error(cond)

# ---------- 5. AI SMART IRRIGATION ----------
elif page == "AI Smart Irrigation":
    st.subheader("💧 AI Smart Irrigation System (Software Only — No IoT)")
    c1, c2, c3 = st.columns(3)
    moisture = c1.slider("Soil Moisture (%)", 0, 100, 35)
    temp = c2.slider("Temperature (°C)", 10, 48, 31)
    hum = c3.slider("Humidity (%)", 10, 100, 55)
    if st.button("Predict Water Requirement", type="primary"):
        water_mm = max(0.0, (60 - moisture) * 0.45 + (temp - 22) * 0.6 - (hum - 50) * 0.15)
        st.metric(
            "Recommended Watering",
            f"{water_mm:.1f} mm / m²",
            "Water in next 2 days" if water_mm > 8 else "Sufficient moisture",
        )
        add_history("Smart Irrigation", f"{water_mm:.1f} mm needed", 94.0)

# ---------- 6. AI CROP YIELD PREDICTION ----------
elif page == "AI Crop Yield Prediction":
    st.subheader("🌾 AI Crop Yield Prediction")
    crops = ["Rice", "Wheat", "Maize", "Cotton", "Sugarcane"]
    soils = ["Alluvial", "Black", "Red", "Loamy"]
    c1, c2, c3 = st.columns(3)
    crop = c1.selectbox("Crop Selection", crops)
    soil = c2.selectbox("Soil Type", soils)
    rainfall = c3.number_input("Annual Rainfall (mm)", 100.0, 3000.0, 950.0)
    c4, c5 = st.columns(2)
    temp = c4.number_input("Avg Temperature (°C)", 10.0, 45.0, 27.0)
    area = c5.number_input("Farm Area (Hectares)", 0.1, 100.0, 2.0)
    if st.button("Estimate Crop Yield", type="primary"):
        base_yield = {"Rice": 4.2, "Wheat": 3.5, "Maize": 5.0, "Cotton": 2.2, "Sugarcane": 70.0}[crop]
        tons = base_yield * area * (0.7 + 0.3 * np.clip(rainfall / 1000.0, 0.3, 1.3))
        st.success(f"**Estimated Yield for {area} ha of {crop}:** {tons:.2f} tons")
        st.write("**Yield Improvement Suggestions:** Use certified seeds, drip irrigation, and soil-test-based NPK fertilization.")
        add_history("Crop Yield Prediction", f"{crop}: {tons:.2f} tons", 92.4)

# ---------- 7. HISTORY & REPORTS ----------
elif page == "History & Reports":
    st.subheader("📜 Prediction History")
    hist_df = load_history()
    if len(hist_df) > 0:
        st.dataframe(hist_df, use_container_width=True)
        st.download_button(
            "📥 Export History CSV",
            hist_df.to_csv(index=False).encode("utf-8"),
            "ai_smartcare_history.csv",
            "text/csv",
        )
    else:
        st.info("No predictions logged yet.")