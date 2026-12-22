import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="TravelScene AI", page_icon="🏞️", layout="wide")

FOLDER = Path(__file__).parent / "models"
PREPROCESS = {
    "ResNet50": tf.keras.applications.resnet50.preprocess_input,
    "MobileNetV2": tf.keras.applications.mobilenet_v2.preprocess_input,
}
LABEL = {
    "buildings": "🏙️ Bangunan", "forest": "🌲 Hutan", "glacier": "🧊 Gletser",
    "mountain": "⛰️ Gunung", "sea": "🌊 Laut", "street": "🛣️ Jalan",
}
# Hasil pada 3.000 data uji (dari notebook)
EVALUASI = pd.DataFrame(
    {"Akurasi": [0.9273, 0.9180], "F1 (macro)": [0.9287, 0.9196],
     "Parameter": [23_600_006, 2_265_670]},
    index=["ResNet50", "MobileNetV2"],
)


@st.cache_resource
def muat_model(nama):
    return tf.keras.models.load_model(FOLDER / f"{nama}_deploy.keras", compile=False)


def prediksi(nama, gambar):
    x = tf.image.resize(np.array(gambar, dtype="float32"), (160, 160))
    x = PREPROCESS[nama](tf.expand_dims(x, 0))
    return muat_model(nama).predict(x, verbose=0)[0]


kelas = json.loads((FOLDER / "classes.json").read_text())

st.title("🏞️ TravelScene AI")
st.caption("Kenali jenis pemandangan dari foto perjalananmu.")

with st.sidebar:
    st.header("Tentang")
    st.write("Mengenali 6 jenis pemandangan: " + ", ".join(LABEL[k] for k in kelas))
    st.write("Dibuat oleh Dhea Fadillah Akbar (202510370110078)")

tab_coba, tab_banding = st.tabs(["Coba model", "Perbandingan model"])

with tab_coba:
    berkas = st.file_uploader("Unggah foto", type=["jpg", "jpeg", "png"])
    if berkas:
        gambar = ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")
        kiri, kanan = st.columns([1, 1.4])
        kiri.image(gambar, use_container_width=True)
        with kanan:
            for kolom, nama in zip(st.columns(2), PREPROCESS):
                with st.spinner(f"Memproses {nama}..."):
                    p = prediksi(nama, gambar)
                i = int(p.argmax())
                kolom.subheader(nama)
                kolom.metric(LABEL[kelas[i]], f"{p[i]:.1%}")
                if p[i] < 0.6:
                    kolom.warning("Model kurang yakin.")
                kolom.bar_chart(pd.DataFrame(
                    {"Peluang": p}, index=[LABEL[k] for k in kelas]), horizontal=True)
    else:
        st.info("Unggah foto pemandangan untuk memulai.")

with tab_banding:
    st.dataframe(EVALUASI.style.format(
        {"Akurasi": "{:.2%}", "F1 (macro)": "{:.2%}", "Parameter": "{:,}"}))
    st.bar_chart(EVALUASI[["Akurasi", "F1 (macro)"]], stack=False)
    st.write("ResNet50 sedikit lebih akurat, sedangkan MobileNetV2 jauh lebih ringan. "
             "Keduanya paling sering tertukar antara gletser dan gunung.")
