import streamlit as st

from tugas import citra
from utils.tampilan import kepala_halaman, pilih_model

kepala_halaman(
    "Single test",
    "Tebak satu citra satelit, lalu lihat bagian citra yang paling diperhatikan model",
    ("EfficientNetB0 / CNN", "4 model"),
)
kode = pilih_model("model_single")
st.space("small")
citra.tunggal(kode)
