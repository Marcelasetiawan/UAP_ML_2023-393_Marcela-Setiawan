"""Mata Satelit: dashboard klasifikasi citra satelit EuroSAT (UAP Praktikum Machine Learning).

Jalankan dari folder UAP:
    pdm run start
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # server tanpa GPU: jangan cari GPU

import streamlit as st

from utils.info import MODEL, MODEL_TERBAIK, metrik
from utils.tampilan import ASET, pasang_gaya, persen, sidebar_brand, sidebar_kartu, sidebar_menu

st.set_page_config(
    page_title="Mata Satelit",
    page_icon=str(ASET / "favicon.png"),
    layout="wide",
    initial_sidebar_state=310,  # lebar sidebar (px)
)
pasang_gaya()

BERANDA = st.Page("app_pages/beranda.py", title="Beranda", icon=":material/home:", default=True,
                  help="Ringkasan proyek, akurasi keempat model, dan sepuluh jenis wilayah.")
SINGLE = st.Page("app_pages/single_test.py", title="Single test", icon=":material/image_search:",
                 help="Tebak satu citra, lengkap dengan Grad-CAM dan pendapat keempat model.")
BATCH = st.Page("app_pages/batch_test.py", title="Batch test", icon=":material/dynamic_feed:",
                help="Tebak banyak citra sekaligus: akurasi, confusion matrix, dan unduhan CSV.")
TEBAK = st.Page("app_pages/tebak_wilayah.py", title="Adu tebak", icon=":material/sports_esports:",
                help="Mini-game: kamu dan model sama-sama menebak jenis wilayah.")
MODEL_PG = st.Page("app_pages/model_dipakai.py", title="Model yang dipakai", icon=":material/hub:",
                   help="Arsitektur CNN dan EfficientNetB0, parameter, dan cara training.")
PERFORMA = st.Page("app_pages/performa_model.py", title="Performa model", icon=":material/bar_chart:",
                   help="Metrik data test, confusion matrix, F1 per kelas, dan kurva training.")
PERBANDINGAN = st.Page("app_pages/perbandingan.py", title="Perbandingan skenario", icon=":material/compare_arrows:",
                       help="Pilih dua skenario, lalu lihat apa yang diubah (sebab) dan hasilnya (akibat).")
SEBELUM_SESUDAH = st.Page("app_pages/sebelum_sesudah.py", title="Mesin Waktu Lahan", icon=":material/satellite_alt:",
                          help="Deteksi perubahan lahan: bandingkan hasil klasifikasi dua citra dari waktu berbeda.")
AUGMENTASI = st.Page("app_pages/augmentasi.py", title="Original vs augmentasi", icon=":material/compare:",
                     help="Jumlah data sebelum dan sesudah augmentasi, contoh augmentasi, dan pengaruhnya.")
DATASET = st.Page("app_pages/dataset.py", title="Dataset & proses", icon=":material/dataset:",
                  help="Sumber data, sebaran kelas, pembersihan duplikat, dan pembagian data.")

halaman = st.navigation([BERANDA, SINGLE, BATCH, TEBAK, SEBELUM_SESUDAH, MODEL_PG, PERFORMA, PERBANDINGAN, AUGMENTASI, DATASET], position="hidden")

with st.sidebar:
    sidebar_brand()
    sidebar_menu(
        {
            "Utama": [BERANDA],
            "Pengujian": [SINGLE, BATCH, SEBELUM_SESUDAH],
            "Seru-seruan": [TEBAK],
            "Model": [MODEL_PG, PERFORMA, PERBANDINGAN, AUGMENTASI],
            "Data": [DATASET],
        },
        halaman,
    )
    st.space("small")
    aktif = st.query_params.get("model") if st.query_params.get("model") in MODEL else st.session_state.get("_model_aktif", MODEL_TERBAIK)
    m = metrik(aktif)
    sidebar_kartu("Model aktif", MODEL[aktif]["judul"], f"Akurasi test {persen(m['Accuracy'])} · F1 {m['F1 (macro)']:.4f}".replace("F1 0.", "F1 0,"))
    st.caption("UAP Praktikum Machine Learning · Klasifikasi citra satelit EuroSAT")

halaman.run()
