import json
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="TravelScene AI", page_icon="🏞️", layout="wide",
                   initial_sidebar_state="collapsed")

BASE = Path(__file__).parent
FOLDER = BASE / "models"
HASIL = BASE / "hasil"

PREPROCESS = {
    "ResNet50": tf.keras.applications.resnet50.preprocess_input,
    "MobileNetV2": tf.keras.applications.mobilenet_v2.preprocess_input,
}
NAMA = {"buildings": "Bangunan", "forest": "Hutan", "glacier": "Gletser",
        "mountain": "Gunung", "sea": "Laut", "street": "Jalan"}
CIRI = {
    "buildings": "gedung, rumah, dan fasad kota",
    "forest": "pepohonan lebat dan jalan setapak",
    "glacier": "es, salju, dan bukit beku",
    "mountain": "puncak dan lereng berbatu",
    "sea": "pantai, ombak, dan cakrawala",
    "street": "jalan raya dan lorong kota",
}
GABUNGAN = "Gabungan kedua model"

# Hasil evaluasi 3.000 data uji (dari notebook)
EVALUASI = [
    ("ResNet50", 92.73, 92.87, 23_600_006, 16.5),
    ("MobileNetV2", 91.80, 91.96, 2_265_670, 14.9),
]
F1_KELAS = {
    "buildings": (0.9269, 0.9171), "forest": (0.9895, 0.9874),
    "glacier": (0.8790, 0.8634), "mountain": (0.8699, 0.8673),
    "sea": (0.9683, 0.9515), "street": (0.9384, 0.9308),
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700;800&family=Figtree:wght@400;500;600&display=swap');
:root{--mist:#EDF2F0;--ink:#14323B;--lagoon:#1B7F86;--glacier:#BFE0E4;--sun:#E8A23A;--slate:#5B727A;--card:#F8FBFA;--line:#CBD9D6;}
html, body, [class*="st-"], .stApp{font-family:'Figtree',system-ui,sans-serif;}
.stApp{background:var(--mist);color:var(--ink);}
header[data-testid="stHeader"]{background:transparent;}
.block-container{max-width:1080px;padding-top:2.4rem;padding-bottom:3rem;}
h1,h2,h3{font-family:'Bricolage Grotesque',system-ui,sans-serif;color:var(--ink);letter-spacing:-0.01em;}
.hero h1{font-size:clamp(2.2rem,5vw,3.4rem);font-weight:800;margin:0 0 .3rem 0;line-height:1.05;padding:0;}
.hero p{font-size:1.1rem;color:var(--slate);max-width:34rem;margin:0 0 1.6rem 0;}
.stTabs [data-baseweb="tab-list"]{gap:1.6rem;border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{font-family:'Bricolage Grotesque',sans-serif;font-weight:600;font-size:1.05rem;padding:.6rem 0;}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:1.2rem 1.3rem;}
.stamp-wrap{display:flex;align-items:center;gap:1.4rem;margin:.4rem 0 1.1rem 0;flex-wrap:wrap;}
.stamp{width:176px;height:176px;border-radius:50%;border:3px solid var(--sun);outline:2px solid var(--sun);outline-offset:-11px;
display:flex;flex-direction:column;align-items:center;justify-content:center;transform:rotate(-7deg);color:var(--ink);background:rgba(232,162,58,.10);flex:0 0 auto;}
.stamp .nm{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:1.9rem;line-height:1;}
.stamp .pc{font-weight:600;font-size:1.05rem;margin-top:.35rem;color:var(--lagoon);}
.verdict{flex:1 1 200px;}
.verdict .big{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;font-size:1.25rem;margin-bottom:.25rem;}
.verdict .sm{color:var(--slate);font-size:.98rem;}
.bar-row{display:grid;grid-template-columns:5.2rem 1fr 3.4rem;align-items:center;gap:.7rem;margin:.42rem 0;font-size:.98rem;}
.bar-track{height:12px;background:#DCE7E4;border-radius:6px;overflow:hidden;}
.bar-fill{height:100%;background:var(--glacier);border-radius:6px;}
.bar-fill.top{background:var(--lagoon);}
.bar-row .v{text-align:right;font-variant-numeric:tabular-nums;color:var(--slate);}
.bar-row.top .v{color:var(--ink);font-weight:600;}
.agree{display:inline-block;padding:.3rem .75rem;border-radius:999px;font-size:.92rem;font-weight:500;margin-bottom:.6rem;}
.agree.ok{background:#D6EBDD;color:#1E5A33;}
.agree.diff{background:#F6E3BF;color:#6B4A0E;}
.note{background:#FBF1DC;border:1px solid #EBCF93;border-radius:12px;padding:.8rem 1rem;color:#5C4210;font-size:.97rem;margin:.6rem 0 1rem 0;}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.8rem;margin-top:.6rem;}
.tile{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:.85rem 1rem;}
.tile b{font-family:'Bricolage Grotesque',sans-serif;font-size:1.1rem;display:block;margin-bottom:.15rem;}
.tile span{color:var(--slate);font-size:.93rem;}
table.cmp{width:100%;border-collapse:collapse;font-size:1rem;}
table.cmp th{text-align:left;font-weight:600;color:var(--slate);padding:.5rem .6rem;border-bottom:1px solid var(--line);}
table.cmp td{padding:.65rem .6rem;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums;}
table.cmp tr.win td:first-child{font-weight:700;}
.pair{display:grid;grid-template-columns:5.2rem 1fr;gap:.7rem;align-items:center;margin:.55rem 0;}
.pair .bars{display:flex;flex-direction:column;gap:4px;}
.pair .line{display:grid;grid-template-columns:1fr 3.2rem;gap:.5rem;align-items:center;font-size:.88rem;color:var(--slate);}
.legend{display:flex;gap:1.2rem;font-size:.93rem;color:var(--slate);margin-bottom:.4rem;}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:.35rem;}
.foot{color:var(--slate);font-size:.9rem;margin-top:2.4rem;border-top:1px solid var(--line);padding-top:1rem;}
@media (max-width:640px){.stamp{width:150px;height:150px}.stamp .nm{font-size:1.55rem}.bar-row{grid-template-columns:4.4rem 1fr 3rem}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def muat_model(nama):
    return tf.keras.models.load_model(FOLDER / f"{nama}_deploy.keras", compile=False)


def prediksi(nama, gambar):
    x = tf.image.resize(np.array(gambar, dtype="float32"), (160, 160))
    x = PREPROCESS[nama](tf.expand_dims(x, 0))
    return muat_model(nama).predict(x, verbose=0)[0]


def baris_bar(kelas, p):
    urut = np.argsort(p)[::-1]
    html = []
    for r, i in enumerate(urut):
        top = " top" if r == 0 else ""
        html.append(
            f'<div class="bar-row{top}"><span>{NAMA[kelas[i]]}</span>'
            f'<div class="bar-track"><div class="bar-fill{top}" style="width:{p[i]*100:.1f}%"></div></div>'
            f'<span class="v">{p[i]:.1%}</span></div>')
    return "".join(html)


kelas = json.loads((FOLDER / "classes.json").read_text())

st.markdown(
    '<div class="hero"><h1>TravelScene AI</h1>'
    '<p>Unggah foto perjalananmu, lalu lihat jenis pemandangan yang dikenali oleh dua model.</p></div>',
    unsafe_allow_html=True)

tab_foto, tab_model, tab_tentang = st.tabs(["Kenali foto", "Bandingkan model", "Tentang proyek"])

# ---------------------------------------------------------------- Kenali foto
with tab_foto:
    berkas = st.file_uploader("Pilih foto (JPG atau PNG)", type=["jpg", "jpeg", "png"])

    if not berkas:
        st.markdown("**Yang bisa dikenali**")
        st.markdown('<div class="tiles">' + "".join(
            f'<div class="tile"><b>{NAMA[k]}</b><span>{CIRI[k]}</span></div>' for k in kelas)
            + "</div>", unsafe_allow_html=True)
        st.markdown('<p style="color:#5B727A;margin-top:1rem">Unggah satu foto untuk memulai. '
                    'Foto dengan satu objek utama yang jelas memberi hasil terbaik.</p>',
                    unsafe_allow_html=True)
    else:
        gambar = ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")
        with st.spinner("Memproses foto..."):
            probs = {n: prediksi(n, gambar) for n in PREPROCESS}
        probs[GABUNGAN] = np.mean([probs["ResNet50"], probs["MobileNetV2"]], axis=0)

        kiri, kanan = st.columns([1, 1.25], gap="large")
        with kiri:
            st.image(gambar, use_container_width=True)
        with kanan:
            pilih = st.radio("Tampilkan hasil dari", [GABUNGAN, "ResNet50", "MobileNetV2"],
                             horizontal=True)
            p = probs[pilih]
            i = int(p.argmax())
            tebak = {n: int(probs[n].argmax()) for n in PREPROCESS}
            sepakat = tebak["ResNet50"] == tebak["MobileNetV2"]

            if sepakat:
                st.markdown('<span class="agree ok">Kedua model sepakat</span>', unsafe_allow_html=True)
            else:
                st.markdown(
                    f'<span class="agree diff">Kedua model berbeda: ResNet50 memilih '
                    f'{NAMA[kelas[tebak["ResNet50"]]]}, MobileNetV2 memilih '
                    f'{NAMA[kelas[tebak["MobileNetV2"]]]}</span>', unsafe_allow_html=True)

            kata = "yakin" if p[i] >= 0.8 else "cukup yakin" if p[i] >= 0.6 else "kurang yakin"
            st.markdown(
                f'<div class="stamp-wrap"><div class="stamp"><span class="nm">{NAMA[kelas[i]]}</span>'
                f'<span class="pc">{p[i]:.0%}</span></div>'
                f'<div class="verdict"><div class="big">Model {kata} ini {escape(NAMA[kelas[i]].lower())}</div>'
                f'<div class="sm">Ciri yang dicari: {CIRI[kelas[i]]}.</div></div></div>',
                unsafe_allow_html=True)

            if p[i] < 0.6:
                st.markdown(
                    f'<div class="note">Peluang tertinggi hanya {p[i]:.0%}. Foto ini mungkin campuran '
                    'beberapa jenis pemandangan, atau bukan pemandangan sama sekali. Model hanya '
                    'mengenal 6 jenis dan selalu memilih salah satunya.</div>', unsafe_allow_html=True)

            st.markdown(baris_bar(kelas, p), unsafe_allow_html=True)

# ---------------------------------------------------------------- Bandingkan model
with tab_model:
    st.subheader("Hasil pada 3.000 foto uji")
    baris = "".join(
        f'<tr class="{"win" if n == "ResNet50" else ""}"><td>{n}</td><td>{a:.2f}%</td><td>{f:.2f}%</td>'
        f'<td>{pr:,}</td><td>{w} menit</td></tr>'.replace(",", ".") for n, a, f, pr, w in EVALUASI)
    st.markdown(
        '<div class="card"><table class="cmp"><tr><th>Model</th><th>Akurasi</th><th>F1 (macro)</th>'
        f'<th>Parameter</th><th>Waktu latih</th></tr>{baris}</table></div>', unsafe_allow_html=True)
    st.markdown(
        '<p style="margin-top:.9rem">ResNet50 unggul sekitar 0,9 poin, tetapi memiliki parameter sekitar '
        '10 kali lebih banyak. MobileNetV2 jauh lebih ringan dengan hasil yang tidak terpaut jauh.</p>',
        unsafe_allow_html=True)

    st.subheader("F1-score tiap jenis pemandangan")
    st.markdown('<div class="legend"><span><i class="dot" style="background:#1B7F86"></i>ResNet50</span>'
                '<span><i class="dot" style="background:#E8A23A"></i>MobileNetV2</span></div>',
                unsafe_allow_html=True)
    pasang = []
    for k in kelas:
        r, m = F1_KELAS[k]
        pasang.append(
            f'<div class="pair"><span>{NAMA[k]}</span><div class="bars">'
            f'<div class="line"><div class="bar-track"><div class="bar-fill top" style="width:{r*100:.1f}%"></div></div><span>{r:.3f}</span></div>'
            f'<div class="line"><div class="bar-track"><div class="bar-fill" style="width:{m*100:.1f}%;background:#E8A23A"></div></div><span>{m:.3f}</span></div>'
            '</div></div>')
    st.markdown("".join(pasang), unsafe_allow_html=True)
    st.markdown('<p style="color:#5B727A">Hutan paling mudah dikenali. Gletser dan gunung paling sulit '
                'karena sama-sama berbatu dan bersalju.</p>', unsafe_allow_html=True)

    gambar_hasil = [("Kurva pelatihan ResNet50", "kurva_ResNet50.png"),
                    ("Kurva pelatihan MobileNetV2", "kurva_MobileNetV2.png"),
                    ("Confusion matrix ResNet50", "cm_ResNet50.png"),
                    ("Confusion matrix MobileNetV2", "cm_MobileNetV2.png")]
    ada = [(t, HASIL / f) for t, f in gambar_hasil if (HASIL / f).exists()]
    if ada:
        with st.expander("Lihat kurva pelatihan dan confusion matrix"):
            kolom = st.columns(2)
            for n, (judul, path) in enumerate(ada):
                kolom[n % 2].image(str(path), caption=judul, use_container_width=True)

# ---------------------------------------------------------------- Tentang
with tab_tentang:
    k1, k2 = st.columns(2, gap="large")
    with k1:
        st.subheader("Cara kerjanya")
        st.markdown(
            "Foto diperkecil menjadi 160 x 160 piksel, lalu diproses oleh **MobileNetV2** dan "
            "**ResNet50**. Keduanya memakai *transfer learning* dari ImageNet, dilatih dua tahap "
            "dengan augmentasi flip, rotasi, dan zoom. Pilihan *Gabungan* merata-ratakan peluang "
            "kedua model.")
        st.subheader("Dataset")
        st.markdown(
            "[Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) "
            "dari Kaggle: sekitar 17.000 foto dalam 6 kelas.")
    with k2:
        st.subheader("Batas model")
        st.markdown(
            "Model hanya mengenal 6 jenis pemandangan. Foto lain, misalnya tangan atau makanan, tetap "
            "dipaksa masuk ke salah satu jenis tersebut, karena total peluang selalu 100%. "
            "Peluang yang rendah atau dua model yang berbeda pendapat adalah tanda untuk berhati-hati.")
        st.subheader("Pembuat")
        st.markdown("Dhea Fadillah Akbar (202510370110078)  \nUjian Akhir Pembelajaran Mesin, "
                    "Universitas Muhammadiyah Malang")

st.markdown('<div class="foot">Dibuat dengan Streamlit, TensorFlow, MobileNetV2, dan ResNet50.</div>',
            unsafe_allow_html=True)
