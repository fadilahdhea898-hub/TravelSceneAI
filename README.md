# 🏞️ TravelScene AI

**Klasifikasi Pemandangan Wisata Menggunakan MobileNetV2 dan ResNet50 pada Aplikasi Web**

Dibuat oleh **Dhea Fadillah Akbar** (NIM 202510370110078)
Ujian Akhir Pembelajaran Mesin, Laboratorium Informatika, Universitas Muhammadiyah Malang.

🔗 **Demo langsung:** https://travelsceneai-dhea.streamlit.app/

## Deskripsi Proyek

Foto perjalanan sering tidak diberi keterangan. TravelScene AI mengenali jenis pemandangan dari sebuah foto
sehingga dapat membantu pengelompokan foto wisata secara otomatis. Aplikasi mengenali 6 kelas:
bangunan (*buildings*), hutan (*forest*), gletser (*glacier*), gunung (*mountain*), laut (*sea*), dan jalan (*street*).

Tujuannya adalah membandingkan dua model *deep learning* (transfer learning) dan menerapkannya dalam aplikasi web.

## Dataset

[Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) (Kaggle, `puneet6060`).
Sekitar 17.000 gambar berlabel dalam 6 kelas: 14.034 gambar latih (dibagi 80% latih dan 20% validasi) dan 3.000 gambar uji.

## Langkah Instalasi

```bash
git clone https://github.com/fadilahdhea898-hub/TravelSceneAI.git
cd TravelSceneAI
pip install -r requirements.txt
streamlit run app.py
```

## Deskripsi Model

Keduanya memakai *transfer learning* dari bobot ImageNet, masukan 160x160 piksel, dan augmentasi (flip, rotasi, zoom).
Pelatihan dua tahap: (1) hanya lapisan klasifikasi, (2) *fine-tuning* 30 lapisan terakhir dengan learning rate 1e-5.

| Model | Keterangan |
|---|---|
| MobileNetV2 | ringan (2,3 juta parameter), cocok untuk perangkat terbatas |
| ResNet50 | lebih besar (23,6 juta parameter) dengan koneksi *residual* |

## Hasil dan Analisis

Evaluasi pada 3.000 data uji:

| Model | Akurasi | F1 (macro) | Parameter | Waktu latih |
|---|---|---|---|---|
| MobileNetV2 | 91,80% | 91,96% | 2.265.670 | 14,9 menit |
| ResNet50 | 92,73% | 92,87% | 23.600.006 | 16,5 menit |

- ResNet50 unggul sekitar 0,9% (28 gambar), tetapi memiliki parameter sekitar 10 kali lebih banyak.
- Kesalahan terbanyak terjadi antara **gletser dan gunung**, serta **bangunan dan jalan**, karena visualnya mirip atau sering muncul bersamaan.
- Belum terlihat *overfitting* yang jelas pada kurva pelatihan.

### Kurva pelatihan

| MobileNetV2 | ResNet50 |
|---|---|
| ![Kurva MobileNetV2](hasil/kurva_MobileNetV2.png) | ![Kurva ResNet50](hasil/kurva_ResNet50.png) |

### Confusion matrix

| MobileNetV2 | ResNet50 |
|---|---|
| ![Confusion matrix MobileNetV2](hasil/cm_MobileNetV2.png) | ![Confusion matrix ResNet50](hasil/cm_ResNet50.png) |

## Struktur Folder

```
app.py              # aplikasi Streamlit
requirements.txt
models/             # model .keras dan classes.json
TravelScene_AI.ipynb  # notebook pelatihan dan evaluasi (Google Colab)
hasil/              # kurva dan confusion matrix
```
