"""Informasi kelas, model, dan hasil evaluasi yang dibaca dari folder models/ dan outputs/."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

# urutan sama dengan label_map.json (urutan abjad nama folder EuroSAT)
KELAS = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]

NAMA = {
    "AnnualCrop": "Lahan pertanian",
    "Forest": "Hutan",
    "HerbaceousVegetation": "Semak & rumput liar",
    "Highway": "Jalan raya",
    "Industrial": "Kawasan industri",
    "Pasture": "Padang rumput",
    "PermanentCrop": "Perkebunan",
    "Residential": "Permukiman",
    "River": "Sungai",
    "SeaLake": "Laut / danau",
}

EMOJI = {
    "AnnualCrop": "🌾", "Forest": "🌲", "HerbaceousVegetation": "🌿", "Highway": "🛣️", "Industrial": "🏭",
    "Pasture": "🐄", "PermanentCrop": "🍇", "Residential": "🏘️", "River": "🏞️", "SeaLake": "🌊",
}

KETERANGAN = {
    "AnnualCrop": "Sawah atau ladang yang ditanam ulang tiap musim. Petaknya kotak-kotak dengan warna berbeda.",
    "Forest": "Pepohonan rapat berwarna hijau tua, teksturnya halus dan hampir merata.",
    "HerbaceousVegetation": "Tumbuhan rendah yang tumbuh liar, warnanya hijau-cokelat tidak beraturan.",
    "Highway": "Jalan besar yang memanjang, sering bersama simpang susun dan lahan di sekitarnya.",
    "Industrial": "Atap pabrik dan gudang yang lebar, biasanya putih atau abu-abu, dengan area parkir.",
    "Pasture": "Padang rumput untuk ternak. Mirip lahan pertanian, tetapi lebih rata dan tanpa pola tanam.",
    "PermanentCrop": "Kebun tahunan seperti anggur atau zaitun, terlihat sebagai baris-baris rapat.",
    "Residential": "Atap rumah yang padat dan teratur, diselingi jalan kecil dan pepohonan.",
    "River": "Aliran air yang berkelok memotong daratan, kadang diapit pepohonan.",
    "SeaLake": "Permukaan air luas yang hampir polos, biru gelap sampai kehijauan.",
}

WARNA = {
    "AnnualCrop": "#e8b23a",
    "Forest": "#2f7d4f",
    "HerbaceousVegetation": "#8cbf5a",
    "Highway": "#8d93a3",
    "Industrial": "#c4607a",
    "Pasture": "#c9d870",
    "PermanentCrop": "#a5743b",
    "Residential": "#e38a5c",
    "River": "#4aa3c9",
    "SeaLake": "#2c5f9e",
}

# kode model dipakai di URL (?model=...) dan sub-menu sidebar
MODEL = {
    "effnet_aug": {
        "nama": "EffNet-Aug", "judul": "EfficientNetB0 + augmentasi", "pendek": "EfficientNet · aug",
        "arsitektur": "EfficientNetB0", "data": "Augmentasi", "ikon": ":material/auto_awesome:",
    },
    "effnet_ori": {
        "nama": "EffNet-Ori", "judul": "EfficientNetB0 + data asli", "pendek": "EfficientNet · asli",
        "arsitektur": "EfficientNetB0", "data": "Original", "ikon": ":material/filter_vintage:",
    },
    "cnn_aug": {
        "nama": "CNN-Aug", "judul": "CNN dari nol + augmentasi", "pendek": "CNN · aug",
        "arsitektur": "CNN", "data": "Augmentasi", "ikon": ":material/grid_on:",
    },
    "cnn_ori": {
        "nama": "CNN-Ori", "judul": "CNN dari nol + data asli", "pendek": "CNN · asli",
        "arsitektur": "CNN", "data": "Original", "ikon": ":material/grid_4x4:",
    },
}
MODEL_TERBAIK = "effnet_aug"


@st.cache_data
def evaluasi() -> dict:
    """Confusion matrix, metrik per kelas, dan jumlah data (dibuat di notebook bagian 9)."""
    return json.loads((MODELS / "evaluasi.json").read_text(encoding="utf-8"))


@st.cache_data
def perbandingan() -> pd.DataFrame:
    """Tabel metrik keempat model pada data test (outputs/perbandingan_model.csv)."""
    return pd.read_csv(OUTPUTS / "perbandingan_model.csv").set_index("Model")


@st.cache_data
def riwayat() -> dict:
    """Riwayat training per epoch (outputs/history.json)."""
    return json.loads((OUTPUTS / "history.json").read_text(encoding="utf-8"))


def metrik(kode: str) -> pd.Series:
    """Baris metrik satu model dari tabel perbandingan."""
    return perbandingan().loc[MODEL[kode]["nama"]]
