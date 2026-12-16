import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

st.set_page_config(page_title="Plant Growth Predictor", page_icon="🌱", layout="wide")

st.markdown("""
<style>
.stApp {
    background-color: #F5F8F3;
}

section[data-testid="stSidebar"] {
    background-color: #173D30;
}

section[data-testid="stSidebar"] * {
    color: white;
}

h1, h2, h3 {
    color: #244F3A;
    font-weight: 700;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #E3EBE2;
}

.stButton > button {
    background: #245A40;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px 20px;
}

.stButton > button:hover {
    background: #347650;
    color: white;
}
</style>
""", unsafe_allow_html=True)

SHEET_ID = "17PxvCQ0vYoLQ4uXG1h9T3qVRoKiFicY2N_Yii5CXMws"
GID = "22198855"
DATA_URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv&gid={GID}"

FEATURES = [
    "Sunlight_Hours", "Temperature", "Humidity",
    "Soil_Type", "Water_Frequency", "Fertilizer_Type"
]
NUMERIC = ["Sunlight_Hours", "Temperature", "Humidity"]
CATEGORICAL = ["Soil_Type", "Water_Frequency", "Fertilizer_Type"]
TARGET = "Growth_Milestone"

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_URL)
    missing = [c for c in FEATURES + [TARGET] if c not in data.columns]
    if missing:
        raise ValueError(f"Kolom tidak ditemukan pada Google Sheet: {missing}")
    data = data.drop_duplicates().dropna(subset=FEATURES + [TARGET]).copy()
    for col in NUMERIC:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=NUMERIC)
    for col in CATEGORICAL:
        data[col] = data[col].astype(str).str.strip().str.lower()
    return data

def make_preprocessor():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL)
    ])

@st.cache_resource
def train_models(data):
    X = data[FEATURES]
    y = data[TARGET]
    if y.nunique() != 2:
        raise ValueError(f"{TARGET} harus memiliki dua kelas untuk klasifikasi biner. Ditemukan: {list(y.unique())}")
    counts = y.value_counts()
    if counts.min() < 2:
        raise ValueError("Setiap kelas membutuhkan minimal dua data untuk train-test split.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=10000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=42),
        "Naive Bayes": GaussianNB()
    }
    trained, rows = {}, []
    min_class_train = y_train.value_counts().min()
    folds = min(10, int(min_class_train))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42) if folds >= 2 else None
    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocess", make_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        cv_mean = float(np.mean(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy"))) if cv else np.nan
        trained[name] = pipe
        rows.append({
            "Model": name,
            "Train accuracy": pipe.score(X_train, y_train),
            "CV accuracy": cv_mean,
            "Test accuracy": accuracy_score(y_test, pred),
            "Test F1": f1_score(y_test, pred, pos_label=sorted(y.unique())[-1], zero_division=0)
        })
    return trained, pd.DataFrame(rows), X_test, y_test

st.title("🌱 Plant Growth Milestone Predictor")
st.caption("Aplikasi klasifikasi Growth_Milestone berdasarkan dataset project kelompok.")
st.info("Aplikasi mengambil dataset dari Google Sheets yang digunakan pada notebook Colab. Pastikan spreadsheet dapat dibaca melalui link publik.")

try:
    df = load_data()
    models, results, X_test, y_test = train_models(df)
except Exception as e:
    st.error(f"Tidak dapat memuat atau melatih model: {e}")
    st.stop()

with st.sidebar:
    st.header("Navigasi")
    page = st.radio("Pilih halaman", ["Prediksi", "Evaluasi Model", "Tentang Dataset"])

if page == "Prediksi":
    st.subheader("Prediksi pertumbuhan tanaman")
    st.write("Masukkan kondisi tanaman untuk memperkirakan nilai Growth_Milestone.")
    c1, c2, c3 = st.columns(3)
    with c1:
        sunlight = st.number_input("Sunlight Hours", min_value=0.0, max_value=24.0, value=float(df.Sunlight_Hours.median()), step=0.5)
        temperature = st.number_input("Temperature", value=float(df.Temperature.median()), step=0.5)
    with c2:
        humidity = st.number_input("Humidity", min_value=0.0, max_value=100.0, value=float(df.Humidity.median()), step=1.0)
        soil = st.selectbox("Soil Type", sorted(df.Soil_Type.unique()))
    with c3:
        water = st.selectbox("Water Frequency", sorted(df.Water_Frequency.unique()))
        fertilizer = st.selectbox("Fertilizer Type", sorted(df.Fertilizer_Type.unique()))
    selected_model = st.selectbox("Pilih model", list(models.keys()))
    if st.button("Prediksi Growth Milestone", type="primary"):
        sample = pd.DataFrame([{
            "Sunlight_Hours": sunlight,
            "Temperature": temperature,
            "Humidity": humidity,
            "Soil_Type": soil,
            "Water_Frequency": water,
            "Fertilizer_Type": fertilizer
        }], columns=FEATURES)
        model = models[selected_model]
        prediction = model.predict(sample)[0]
        st.success(f"Prediksi Growth_Milestone: {prediction}")
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(sample)[0]
            st.write("Probabilitas per kelas:")
            st.dataframe(pd.DataFrame({"Kelas": model.classes_, "Probabilitas": probabilities}), hide_index=True, use_container_width=True)

elif page == "Evaluasi Model":
    st.subheader("Perbandingan performa model")
    st.dataframe(results.style.format({
        "Train accuracy": "{:.3f}", "CV accuracy": "{:.3f}",
        "Test accuracy": "{:.3f}", "Test F1": "{:.3f}"
    }), hide_index=True, use_container_width=True)
    best = results.sort_values("Test accuracy", ascending=False).iloc[0]
    st.metric("Test accuracy tertinggi", f"{best['Test accuracy']:.1%}", best["Model"])
    chosen = st.selectbox("Lihat confusion matrix", list(models.keys()))
    pred = models[chosen].predict(X_test)
    labels = list(models[chosen].classes_)
    cm = confusion_matrix(y_test, pred, labels=labels)
    st.write("Confusion Matrix Visualization")

    fig, ax = plt.subplots(figsize=(6, 4))

    im = ax.imshow(cm, cmap="Greens")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))

    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j],
                ha="center",
                va="center",
                color="black",
                fontsize=14)

    ax.set_title("Confusion Matrix")

    fig.colorbar(im, ax=ax)

    st.pyplot(fig)
    plt.close(fig)
    st.text("Classification report")
    st.code(classification_report(y_test, pred, zero_division=0))

else:
    st.subheader("Informasi dataset")
    st.write("Sumber data: Google Sheets yang dirujuk dalam notebook Colab.")
    st.write(f"Jumlah baris setelah pembersihan: **{len(df)}**")
    st.write(f"Jumlah fitur: **{len(FEATURES)}**")
    st.write("Fitur numerik:", ", ".join(NUMERIC))
    st.write("Fitur kategorikal:", ", ".join(CATEGORICAL))
    st.write("Target:", TARGET)
    st.write("Distribusi target")
    st.bar_chart(df[TARGET].value_counts())
    st.write("Pratinjau data")
    st.dataframe(df.head(20), use_container_width=True)

st.divider()
st.caption("Dibuat menggunakan Streamlit, pandas, dan scikit-learn. Hasil prediksi merupakan estimasi model, bukan jaminan hasil biologis.")
