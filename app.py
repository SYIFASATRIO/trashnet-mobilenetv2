# app.py — Klasifikasi Jenis Sampah (MobileNetV2 · TrashNet)
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

MODEL_PATH   = Path("models/mobilenetv2_trashnet.keras")
CLASSES_PATH = Path("models/classes.json")
IMG_SIZE     = (128, 128)

LABEL_ID = {"cardboard": "Kardus", "glass": "Kaca", "metal": "Logam",
            "paper": "Kertas",   "plastic": "Plastik", "trash": "Sampah Lain"}
ICON     = {"cardboard": "📦", "glass": "🍶", "metal": "🔩",
            "paper": "📄", "plastic": "🧴", "trash": "🗑️"}


@st.cache_resource(show_spinner="Memuat model...")
def load_artifacts():
    if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
        st.error(f"Model tidak ditemukan. Pastikan {MODEL_PATH} dan {CLASSES_PATH} ada.")
        st.stop()
    model = keras.models.load_model(str(MODEL_PATH), compile=False)
    classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    return model, classes


def preprocess(pil_img: Image.Image) -> np.ndarray:
    # Kontrak: 0-255, RGB, 128x128; Rescaling MobileNetV2 ada DI DALAM model
    img = pil_img.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)[None, ...]


st.set_page_config(page_title="Klasifikasi Sampah", page_icon="♻️", layout="centered")
st.title("♻️ Klasifikasi Jenis Sampah")
st.caption("MobileNetV2 · TrashNet · 6 kelas · akurasi uji 83,95% (380 citra)")

model, classes = load_artifacts()

with st.sidebar:
    st.header("Tentang model")
    st.write("Transfer learning MobileNetV2 (input 128×128) pada TrashNet "
             "(2.527 citra, split stratified 70/15/15).")
    st.write("Kelas:", ", ".join(classes))
    st.caption("Unggah satu citra untuk melihat prediksi beserta probabilitas 6 kelas.")

uploaded = st.file_uploader("Unggah gambar (JPG / PNG)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    img = Image.open(BytesIO(uploaded.getvalue()))
    col_img, col_res = st.columns([1, 1.2])

    with col_img:
        st.image(img, caption=f"Input · {img.size[0]}×{img.size[1]} px",
                 width="stretch")

    proba = model.predict(preprocess(img), verbose=0)[0]
    idx = int(np.argmax(proba))
    top = classes[idx]

    with col_res:
        st.subheader("Hasil prediksi")
        st.metric(label=f"{ICON.get(top, '')} {LABEL_ID.get(top, top)}",
                  value=f"{proba[idx] * 100:.1f}%")

        order = np.argsort(proba)[::-1]
        rows = [{"Kelas": f"{ICON.get(classes[i], '')} "
                          f"{LABEL_ID.get(classes[i], classes[i])}",
                 "Probabilitas": f"{proba[i] * 100:.2f}%"} for i in order]
        st.dataframe(rows, hide_index=True, width="stretch")

    st.divider()
    st.caption(
        "⚠️ Kelas `trash` memiliki F1 terendah (≈0,63) karena hanya 137 citra latih. "
        "Untuk kelas minoritas, jadikan probabilitas sebagai indikasi, bukan keputusan akhir."
    )
