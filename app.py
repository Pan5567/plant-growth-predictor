import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report, precision_score, recall_score
)

# ============================================================
# PAGE CONFIG + VISUAL DESIGN
# ============================================================
st.set_page_config(
    page_title="PlantVision AI | Growth Predictor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #F5F8F4; color: #1E3328; }
[data-testid="stHeader"] { background: rgba(245,248,244,0.92); }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px; }
h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: #183D2C; }
h1 { letter-spacing: -1.2px; font-weight: 800 !important; }
p, label, .stMarkdown { color: #52665A; }
section[data-testid="stSidebar"] { background: #173D2D; border-right: 1px solid #244C3A; }
section[data-testid="stSidebar"] * { color: #F3F7F1 !important; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label { 
    background: rgba(255,255,255,0.055); padding: 9px 12px; border-radius: 10px; margin: 3px 0;
}
div[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #E3EBE2; border-radius: 16px;
    padding: 17px 18px; box-shadow: 0 5px 18px rgba(30,65,43,0.045);
}
div[data-testid="stMetricLabel"] { color: #718276 !important; }
div[data-testid="stMetricValue"] { color: #204D35 !important; font-family: 'Manrope', sans-serif; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 16px; }
.stButton > button, .stDownloadButton > button {
    background: #245B3D; color: white; border: 0; border-radius: 10px;
    padding: 0.62rem 1.1rem; font-weight: 700; transition: .2s;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #34764F; color: white; border: 0;
}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
    border-radius: 10px; border-color: #DCE7DC; background: white;
}
[data-testid="stDataFrame"] { border: 1px solid #E2EAE0; border-radius: 12px; overflow: hidden; }
hr { border-color: #E0E9DF; }
.hero {
    background: linear-gradient(115deg, #173D2D 0%, #245B3D 68%, #4C8056 100%);
    padding: 30px 34px; border-radius: 22px; color: white; margin-bottom: 22px;
    box-shadow: 0 12px 30px rgba(23,61,45,.12);
}
.hero h1 { color: white !important; font-size: 2.25rem; margin: 0 0 7px 0; }
.hero p { color: #DDEBE0 !important; margin: 0; font-size: 1rem; }
.eyebrow { color: #B9D8C1; text-transform: uppercase; letter-spacing: 2px; font-size: .72rem; font-weight: 700; }
.section-kicker { color: #62806B; font-size: .75rem; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase; }
.info-card {
    background: white; padding: 20px; border: 1px solid #E4ECE2; border-radius: 16px;
    min-height: 120px; box-shadow: 0 5px 18px rgba(30,65,43,0.035);
}
.info-card h3 { font-size: 1rem; margin: 0 0 7px; }
.info-card p { font-size: .88rem; margin: 0; }
.result-card {
    background: #E8F3E9; border: 1px solid #CDE2D0; border-radius: 16px;
    padding: 22px; color: #1E5132;
}
.result-card h2 { margin: 0; color: #1E5132; }
.small-muted { color: #819187; font-size: .82rem; }
</style>
""", unsafe_allow_html=True)

SHEET_ID = "17PxvCQ0vYoLQ4uXG1h9T3qVRoKiFicY2N_Yii5CXMws"
GID = "22198855"
DATA_URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv&gid={GID}"

FEATURES = ["Sunlight_Hours", "Temperature", "Humidity",
            "Soil_Type", "Water_Frequency", "Fertilizer_Type"]
NUMERIC = ["Sunlight_Hours", "Temperature", "Humidity"]
TARGET = "Growth_Milestone"

# Keep the category mapping used in the original Colab notebook.
MAP_SOIL = {"sandy": 1, "clay": 2, "loam": 3}
MAP_WATER = {"bi-weekly": 1, "weekly": 2, "daily": 3}
MAP_FERTILIZER = {"none": 1, "chemical": 2, "organic": 3}

@st.cache_data(ttl=600)
def load_dataset():
    data = pd.read_csv(DATA_URL)
    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Kolom berikut tidak ditemukan di Google Sheets: {missing}")
    data = data.drop_duplicates().dropna(subset=required).copy()
    for col in NUMERIC:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=NUMERIC)
    for col in ["Soil_Type", "Water_Frequency", "Fertilizer_Type"]:
        data[col] = data[col].astype(str).str.strip().str.lower()
    data["Soil_Type"] = data["Soil_Type"].map(MAP_SOIL)
    data["Water_Frequency"] = data["Water_Frequency"].map(MAP_WATER)
    data["Fertilizer_Type"] = data["Fertilizer_Type"].map(MAP_FERTILIZER)
    data = data.dropna(subset=["Soil_Type", "Water_Frequency", "Fertilizer_Type"])
    data["Soil_Type"] = data["Soil_Type"].astype(int)
    data["Water_Frequency"] = data["Water_Frequency"].astype(int)
    data["Fertilizer_Type"] = data["Fertilizer_Type"].astype(int)
    return data

@st.cache_resource
def fit_models(data):
    X = data[FEATURES].copy()
    y = data[TARGET].copy()
    if y.nunique() != 2:
        raise ValueError(f"Target {TARGET} seharusnya memiliki dua kelas. Ditemukan: {list(y.unique())}")
    if y.value_counts().min() < 2:
        raise ValueError("Setiap kelas target memerlukan minimal dua baris data.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=10000, random_state=42))
        ]),
        "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=42),
        "Naive Bayes": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GaussianNB())
        ])
    }

    minimum = int(y_train.value_counts().min())
    n_splits = min(10, minimum)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42) if n_splits >= 2 else None

    fitted, records, predictions = {}, [], {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        cv_score = float(cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy").mean()) if cv else np.nan
        records.append({
            "Model": name,
            "Training Accuracy": accuracy_score(y_train, model.predict(X_train)),
            "Cross-validation Accuracy": cv_score,
            "Test Accuracy": accuracy_score(y_test, pred),
            "Test F1-score": f1_score(y_test, pred, average="weighted", zero_division=0)
        })
        fitted[name] = model

    return fitted, pd.DataFrame(records), X_train, X_test, y_train, y_test, predictions

def hero(eyebrow, title, subtitle):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True
    )

def metric_card(label, value, help_text=None):
    st.metric(label, value, help=help_text)

def build_prediction_pdf(record):
    """Create a downloadable PDF summary for one prediction."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
        topMargin=18*mm, bottomMargin=18*mm
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="PlantTitle", parent=styles["Title"],
        textColor=colors.HexColor("#245B3D"), fontSize=20, leading=24,
        spaceAfter=8
    ))
    styles.add(ParagraphStyle(
        name="PlantBody", parent=styles["BodyText"],
        textColor=colors.HexColor("#405448"), leading=15
    ))
    story = [
        Paragraph("PlantVision AI", styles["PlantTitle"]),
        Paragraph("Plant Growth Milestone — Prediction Report", styles["Heading2"]),
        Paragraph(f"Generated: {record['timestamp']}", styles["PlantBody"]),
        Spacer(1, 8*mm),
        Paragraph("Prediction result", styles["Heading2"]),
        Paragraph(f"<b>Predicted class:</b> {record['predicted']}", styles["PlantBody"]),
        Paragraph(f"<b>Model:</b> {record['model']}", styles["PlantBody"]),
        Spacer(1, 5*mm),
        Paragraph("Input conditions", styles["Heading2"])
    ]
    rows = [["Parameter", "Value"]] + [[str(k), str(v)] for k, v in record["input"].items()]
    table = Table(rows, colWidths=[75*mm, 85*mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#245B3D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#DCE7DC")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F8F3")]),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story += [
        table, Spacer(1, 8*mm),
        Paragraph("Interpretation note", styles["Heading2"]),
        Paragraph(
            "This result is a machine-learning estimate based on the project's dataset. "
            "Class 0 and Class 1 retain the dataset's original labels; their biological "
            "meaning depends on the target definition used by the project. "
            "Any care suggestions in the application are simple data-relative prompts, "
            "not professional agronomic advice.",
            styles["PlantBody"]
        )
    ]
    doc.build(story)
    return buffer.getvalue()

def make_care_suggestions(row, dataset):
    """Generate transparent, data-relative prompts rather than prescriptive advice."""
    suggestions = []
    for col, label in [
        ("Sunlight_Hours", "Paparan cahaya"),
        ("Temperature", "Suhu"),
        ("Humidity", "Kelembapan")
    ]:
        median = float(dataset[col].median())
        value = float(row[col])
        if value < median:
            suggestions.append(
                f"{label}: nilai input ({value:g}) berada di bawah median dataset ({median:.2f}). "
                "Periksa apakah kondisi ini sesuai kebutuhan spesies tanaman."
            )
        elif value > median:
            suggestions.append(
                f"{label}: nilai input ({value:g}) berada di atas median dataset ({median:.2f}). "
                "Pantau kondisi tanaman dan hindari perubahan lingkungan secara mendadak."
            )
        else:
            suggestions.append(
                f"{label}: nilai input berada dekat median dataset ({median:.2f}); "
                "gunakan sebagai pembanding, bukan standar ideal."
            )

    if int(row["Water_Frequency"]) == 1:
        suggestions.append("Penyiraman dipilih bi-weekly. Periksa kelembapan media tanam sebelum menentukan jadwal berikutnya.")
    elif int(row["Water_Frequency"]) == 3:
        suggestions.append("Penyiraman dipilih daily. Pastikan drainase baik dan media tidak terus-menerus tergenang.")
    else:
        suggestions.append("Penyiraman dipilih weekly. Sesuaikan jadwal dengan kelembapan tanah dan kebutuhan spesies.")

    if int(row["Fertilizer_Type"]) == 1:
        suggestions.append("Jenis pupuk dipilih none. Evaluasi kebutuhan nutrisi berdasarkan jenis tanaman dan kondisi media.")
    else:
        suggestions.append("Catat jenis pupuk yang digunakan dan ikuti dosis pada label produk; hindari pemupukan berlebihan.")

    return suggestions

# ============================================================
# LOAD + TRAIN
# ============================================================
with st.spinner("Memuat dataset dan menyiapkan model..."):
    try:
        df = load_dataset()
        models, metrics, X_train, X_test, y_train, y_test, predictions = fit_models(df)
    except Exception as error:
        st.error(f"Aplikasi belum dapat memuat dataset atau model: {error}")
        st.info("Pastikan Google Sheets dapat diakses oleh aplikasi Streamlit dan kolom dataset tidak berubah.")
        st.stop()

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.markdown("## 🌱 PlantVision AI")
    st.caption("PLANT GROWTH INTELLIGENCE")
    st.markdown("---")
    page = st.radio(
        "MENU UTAMA",
        ["Home Dashboard", "Plant Prediction", "Prediction History", "Model Evaluation", "Dataset Explorer", "About Project"],
        label_visibility="visible"
    )
    st.markdown("---")
    st.caption("PROJECT • ARTIFICIAL INTELLIGENCE")
    st.caption("Growth Milestone Classification")

# ============================================================
# 1. HOME DASHBOARD
# ============================================================
if page == "Home Dashboard":
    hero("PLANT GROWTH INTELLIGENCE", "Plant Growth Analytics",
         "Dashboard prediksi milestone pertumbuhan tanaman berbasis Machine Learning.")
    st.markdown('<div class="section-kicker">PROJECT OVERVIEW</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Total data bersih", f"{len(df):,}")
    with c2: metric_card("Jumlah fitur", str(len(FEATURES)))
    with c3: metric_card("Algoritma", "3")
    with c4: metric_card("Target class", str(df[TARGET].nunique()))

    st.write("")
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Distribusi Growth Milestone")
        target_counts = df[TARGET].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(7, 3.6))
        bars = ax.bar(target_counts.index.astype(str), target_counts.values,
                      color=["#9DBFA3", "#2D6846"][:len(target_counts)], width=.55)
        ax.set_xlabel("Growth Milestone")
        ax.set_ylabel("Jumlah data")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(),
                    f"{int(bar.get_height())}", ha="center", va="bottom", fontsize=10)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        st.subheader("Ringkasan Model")
        display_metrics = metrics[["Model", "Test Accuracy"]].sort_values("Test Accuracy", ascending=False)
        st.dataframe(display_metrics.style.format({"Test Accuracy": "{:.1%}"}),
                     hide_index=True, use_container_width=True)
        best = metrics.sort_values("Test Accuracy", ascending=False).iloc[0]
        st.markdown(f"""
        <div class="result-card">
          <div class="section-kicker">BEST TEST ACCURACY</div>
          <h2>{best['Test Accuracy']:.1%}</h2>
          <b>{best['Model']}</b>
          <p class="small-muted">Berdasarkan pembagian data uji yang sama.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.subheader("Fitur yang digunakan")
    cards = st.columns(3)
    feature_info = [
        ("☀️ Sunlight Hours", "Durasi paparan sinar matahari."),
        ("🌡️ Temperature", "Suhu lingkungan tanaman."),
        ("💧 Humidity", "Kelembapan lingkungan."),
        ("🪴 Soil Type", "Jenis tanah: sandy, clay, atau loam."),
        ("🚿 Water Frequency", "Frekuensi penyiraman."),
        ("🌿 Fertilizer Type", "Jenis pupuk yang digunakan.")
    ]
    for i, (title, desc) in enumerate(feature_info):
        with cards[i % 3]:
            st.markdown(f'<div class="info-card"><h3>{title}</h3><p>{desc}</p></div>', unsafe_allow_html=True)
        if i in [2]:
            cards = st.columns(3)

# ============================================================
# 2. PLANT PREDICTION
# ============================================================
elif page == "Plant Prediction":
    hero("INTERACTIVE PREDICTION", "Plant Growth Prediction",
         "Masukkan kondisi tanaman untuk mendapatkan estimasi Growth Milestone.")
    st.subheader("Plant condition")
    st.caption("Isi enam fitur berikut sesuai kondisi tanaman.")
    with st.form("prediction_form"):
        a, b, c = st.columns(3)
        with a:
            sunlight = st.number_input("☀️ Sunlight Hours", min_value=0.0, max_value=24.0,
                                       value=float(df.Sunlight_Hours.median()), step=0.5)
            temperature = st.number_input("🌡️ Temperature", value=float(df.Temperature.median()), step=0.5)
        with b:
            humidity = st.number_input("💧 Humidity", min_value=0.0, max_value=100.0,
                                       value=float(df.Humidity.median()), step=1.0)
            soil_label = st.selectbox("🪴 Soil Type", ["sandy", "clay", "loam"])
        with c:
            water_label = st.selectbox("🚿 Water Frequency", ["bi-weekly", "weekly", "daily"])
            fertilizer_label = st.selectbox("🌿 Fertilizer Type", ["none", "chemical", "organic"])
        selected_model = st.selectbox("Model algorithm", list(models.keys()))
        submitted = st.form_submit_button("🌱 Predict Growth Milestone", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "Sunlight_Hours": sunlight,
            "Temperature": temperature,
            "Humidity": humidity,
            "Soil_Type": MAP_SOIL[soil_label],
            "Water_Frequency": MAP_WATER[water_label],
            "Fertilizer_Type": MAP_FERTILIZER[fertilizer_label]
        }], columns=FEATURES)
        chosen_model = models[selected_model]
        predicted = chosen_model.predict(input_df)[0]
        predicted_text = str(predicted)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        input_summary = {
            "Sunlight Hours": sunlight, "Temperature": temperature, "Humidity": humidity,
            "Soil Type": soil_label.title(), "Water Frequency": water_label.title(),
            "Fertilizer Type": fertilizer_label.title()
        }
        record = {"timestamp": timestamp, "model": selected_model,
                  "predicted": predicted_text, "input": input_summary}
        st.session_state["last_prediction"] = record
        if "prediction_history" not in st.session_state:
            st.session_state["prediction_history"] = []
        st.session_state["prediction_history"].insert(0, record)
        st.session_state["prediction_history"] = st.session_state["prediction_history"][:100]

    if st.session_state.get("last_prediction"):
        record = st.session_state["last_prediction"]
        predicted_text = record["predicted"]
        input_values = record["input"]
        result_label = "Growth Milestone: Class 1" if predicted_text in ["1", "1.0", "True"] else "Growth Milestone: Class 0"
        st.markdown("---")
        st.markdown('<div class="section-kicker">YOUR PREDICTION</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="result-card">
          <div class="small-muted">MODEL RESULT · {record['model']}</div>
          <h2 style="font-size:1.8rem;margin-top:8px;">{result_label}</h2>
          <p style="margin-bottom:0;">Output kelas model: <b>{predicted_text}</b></p>
        </div>
        """, unsafe_allow_html=True)

        latest_input = pd.DataFrame([{
            "Sunlight_Hours": input_values["Sunlight Hours"],
            "Temperature": input_values["Temperature"],
            "Humidity": input_values["Humidity"],
            "Soil_Type": MAP_SOIL[input_values["Soil Type"].lower()],
            "Water_Frequency": MAP_WATER[input_values["Water Frequency"].lower()],
            "Fertilizer_Type": MAP_FERTILIZER[input_values["Fertilizer Type"].lower()]
        }], columns=FEATURES)
        latest_model = models[record["model"]]
        probabilities = latest_model.predict_proba(latest_input)[0] if hasattr(latest_model, "predict_proba") else None

        if probabilities is not None:
            classes = latest_model.classes_
            actual_class = latest_model.predict(latest_input)[0]
            selected_probability = float(probabilities[list(classes).index(actual_class)])
            m1, m2, m3 = st.columns(3)
            with m1: st.metric("Model digunakan", record["model"])
            with m2: st.metric("Kelas prediksi", predicted_text)
            with m3: st.metric("Probabilitas kelas terpilih", f"{selected_probability:.1%}")
            st.subheader("Prediction probability")
            left, right = st.columns([1.35, 1])
            with left:
                fig, ax = plt.subplots(figsize=(7, 3.2))
                bars = ax.barh([f"Class {x}" for x in classes], probabilities,
                               color=["#2D6846" if str(x) == predicted_text else "#A9C9AE" for x in classes])
                ax.set_xlim(0, 1)
                ax.set_xlabel("Probability")
                ax.grid(axis="x", alpha=.18)
                ax.spines[["top", "right", "left"]].set_visible(False)
                for bar, value in zip(bars, probabilities):
                    ax.text(min(value + .02, .9), bar.get_y()+bar.get_height()/2, f"{value:.1%}", va="center")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            with right:
                st.dataframe(pd.DataFrame({
                    "Kelas": [str(x) for x in classes],
                    "Probabilitas": [f"{x:.1%}" for x in probabilities]
                }), hide_index=True, use_container_width=True)
                st.caption("Probabilitas adalah keluaran model, bukan jaminan hasil biologis.")

        st.subheader("Plant condition visualization")
        chart_data = pd.DataFrame({
            "Parameter": ["Sunlight Hours", "Temperature", "Humidity"],
            "Input": [input_values["Sunlight Hours"], input_values["Temperature"], input_values["Humidity"]],
            "Median dataset": [df["Sunlight_Hours"].median(), df["Temperature"].median(), df["Humidity"].median()]
        })
        fig, ax = plt.subplots(figsize=(8, 3.4))
        pos = np.arange(len(chart_data))
        ax.bar(pos-.18, chart_data["Input"], .36, label="Input tanaman", color="#2D6846")
        ax.bar(pos+.18, chart_data["Median dataset"], .36, label="Median dataset", color="#A9C9AE")
        ax.set_xticks(pos, chart_data["Parameter"])
        ax.set_title("Input dibandingkan dengan median dataset")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.subheader("Plant health recommendations")
        st.caption("Saran ini membandingkan input dengan dataset dan bukan diagnosis atau rekomendasi agronomi profesional.")
        recommendation_row = {
            "Sunlight_Hours": input_values["Sunlight Hours"],
            "Temperature": input_values["Temperature"],
            "Humidity": input_values["Humidity"],
            "Water_Frequency": MAP_WATER[input_values["Water Frequency"].lower()],
            "Fertilizer_Type": MAP_FERTILIZER[input_values["Fertilizer Type"].lower()]
        }
        for suggestion in make_care_suggestions(recommendation_row, df):
            st.markdown(f"- {suggestion}")

        st.subheader("Input summary")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("☀️ Sunlight Hours", f'{input_values["Sunlight Hours"]:g}')
            st.metric("🌡️ Temperature", f'{input_values["Temperature"]:g}')
        with c2:
            st.metric("💧 Humidity", f'{input_values["Humidity"]:g}')
            st.metric("🪴 Soil Type", input_values["Soil Type"])
        with c3:
            st.metric("🚿 Water Frequency", input_values["Water Frequency"])
            st.metric("🌿 Fertilizer Type", input_values["Fertilizer Type"])

        st.download_button("⬇️ Download prediction report (PDF)",
                           data=build_prediction_pdf(record),
                           file_name="plantvision_prediction_report.pdf",
                           mime="application/pdf")
        st.caption("Class 0/1 mengikuti label asli dataset. Interpretasi biologis perlu merujuk pada definisi target project.")

elif page == "Prediction History":
    hero("PREDICTION RECORDS", "Prediction History",
         "Riwayat prediksi yang tersimpan selama sesi aplikasi ini aktif.")
    history = st.session_state.get("prediction_history", [])
    if not history:
        st.info("Belum ada riwayat prediksi. Jalankan prediksi terlebih dahulu.")
    else:
        st.metric("Total prediksi tersimpan", len(history))
        history_df = pd.DataFrame([{
            "Waktu": item["timestamp"], "Model": item["model"],
            "Predicted Class": item["predicted"], **item["input"]
        } for item in history])
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Export history (CSV)",
                           data=history_df.to_csv(index=False).encode("utf-8"),
                           file_name="plantvision_prediction_history.csv",
                           mime="text/csv")
        if st.button("Clear prediction history"):
            st.session_state["prediction_history"] = []
            st.session_state.pop("last_prediction", None)
            st.rerun()

# ============================================================
# 3. MODEL EVALUATION
# ============================================================
elif page == "Model Evaluation":
    hero("MODEL PERFORMANCE", "Model Evaluation",
         "Bandingkan performa Logistic Regression, Decision Tree, dan Naive Bayes.")
    st.subheader("Performance comparison")
    st.dataframe(
        metrics.style.format({
            "Training Accuracy": "{:.1%}",
            "Cross-validation Accuracy": "{:.1%}",
            "Test Accuracy": "{:.1%}",
            "Test F1-score": "{:.3f}"
        }).background_gradient(subset=["Test Accuracy"], cmap="Greens"),
        hide_index=True, use_container_width=True
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    plot_df = metrics.set_index("Model")[["Training Accuracy", "Cross-validation Accuracy", "Test Accuracy"]]
    plot_df.plot(kind="bar", ax=ax, color=["#A9C9AE", "#6D9D78", "#245B3D"], width=.72)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_title("Accuracy comparison")
    ax.legend(frameon=False, ncol=3, loc="lower right")
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=0)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.divider()
    st.subheader("Confusion matrix")
    chosen = st.selectbox("Pilih model untuk melihat confusion matrix", list(models.keys()))
    pred = predictions[chosen]
    labels = sorted(pd.Series(y_test).unique())
    cm = confusion_matrix(y_test, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False,
                xticklabels=[f"Prediksi {x}" for x in labels],
                yticklabels=[f"Aktual {x}" for x in labels], ax=ax,
                linewidths=1, linecolor="white")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(f"Confusion Matrix — {chosen}")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)

    st.subheader("Classification report")
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)

# ============================================================
# 4. DATASET EXPLORER
# ============================================================
elif page == "Dataset Explorer":
    hero("DATA UNDERSTANDING", "Dataset Explorer",
         "Jelajahi struktur, distribusi, dan ringkasan statistik dataset tanaman.")
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Rows", f"{df.shape[0]:,}")
    with c2: metric_card("Columns", str(df.shape[1]))
    with c3: metric_card("Missing values", str(int(df.isna().sum().sum())))
    st.subheader("Dataset preview")
    st.dataframe(df, use_container_width=True, height=350)
    st.download_button("⬇️ Download cleaned dataset (CSV)",
                       data=df.to_csv(index=False).encode("utf-8"),
                       file_name="plant_growth_cleaned.csv",
                       mime="text/csv")
    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Numerical feature distribution")
        numeric_choice = st.selectbox("Pilih fitur numerik", NUMERIC)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        sns.histplot(df[numeric_choice], kde=True, color="#397A50", ax=ax)
        ax.set_title(numeric_choice)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        st.subheader("Categorical feature distribution")
        category_choice = st.selectbox("Pilih fitur kategorikal",
                                       ["Soil_Type", "Water_Frequency", "Fertilizer_Type"])
        counts = df[category_choice].value_counts()
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.bar(counts.index.astype(str), counts.values, color="#6D9D78", width=.6)
        ax.set_ylabel("Jumlah")
        ax.set_title(category_choice)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    st.subheader("Statistical summary")
    st.dataframe(df[NUMERIC].describe().T, use_container_width=True)

# ============================================================
# 5. ABOUT PROJECT
# ============================================================
else:
    hero("ABOUT THE PROJECT", "About Plant Growth Predictor",
         "Informasi tujuan, data, metode, dan kontribusi anggota project.")
    st.subheader("Project overview")
    st.write("""
    Project ini mengembangkan pendekatan supervised machine learning untuk
    memprediksi apakah tanaman mencapai Growth Milestone berdasarkan kondisi
    lingkungan dan perawatan tanaman. Target `Growth_Milestone` diperlakukan
    sebagai masalah klasifikasi biner, sesuai penjelasan pada notebook.
    """)
    st.subheader("Input features")
    st.markdown("""
    - **Sunlight_Hours** — durasi paparan cahaya matahari.
    - **Temperature** — suhu.
    - **Humidity** — kelembapan.
    - **Soil_Type** — tipe tanah.
    - **Water_Frequency** — frekuensi penyiraman.
    - **Fertilizer_Type** — jenis pupuk.
    """)
    st.subheader("Algorithms")
    alg1, alg2, alg3 = st.columns(3)
    with alg1:
        st.markdown('<div class="info-card"><h3>Logistic Regression</h3><p>Model klasifikasi linear untuk memperkirakan kelas target biner.</p></div>', unsafe_allow_html=True)
    with alg2:
        st.markdown('<div class="info-card"><h3>Decision Tree</h3><p>Model berbasis aturan keputusan dengan batas kedalaman 3.</p></div>', unsafe_allow_html=True)
    with alg3:
        st.markdown('<div class="info-card"><h3>Gaussian Naive Bayes</h3><p>Model probabilistik berbasis teorema Bayes dengan asumsi Gaussian.</p></div>', unsafe_allow_html=True)

    st.subheader("Project contributors")
    contributors = pd.DataFrame([
        {"Nama": "Karsten Hans Polim", "NIM": "2902595282", "Kontribusi notebook": "Exploratory Data Analysis"},
        {"Nama": "Matthew Samuel Rempas", "NIM": "2902673113", "Kontribusi notebook": "Model creation / Logistic Regression"},
        {"Nama": "Deazra Aqilla Tadjudin", "NIM": "2902662412", "Kontribusi notebook": "Logistic Regression tuning"},
        {"Nama": "Radiar Alwan Segara", "NIM": "2902678013", "Kontribusi notebook": "Decision Tree"},
        {"Nama": "Arden Rifat Pandya", "NIM": "2902654436", "Kontribusi notebook": "Naive Bayes"}
    ])
    st.dataframe(contributors, hide_index=True, use_container_width=True)
    st.info("Nama dan kontribusi ditampilkan berdasarkan informasi yang tercantum pada notebook yang diunggah.")

st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#8A9A8D;font-size:.8rem;">'
    '🌱 PlantVision AI · Plant Growth Milestone Prediction · Built with Streamlit & Scikit-learn'
    '</div>', unsafe_allow_html=True
)
