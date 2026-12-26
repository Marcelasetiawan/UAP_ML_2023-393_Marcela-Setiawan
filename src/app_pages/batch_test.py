import streamlit as st

from tugas import citra
from utils.tampilan import kepala_halaman, pilih_model

kepala_halaman(
    "Batch test",
    "Tebak banyak citra sekaligus, lalu cek akurasi dan kelas yang sering tertukar",
    ("EfficientNetB0 / CNN", "4 model"),
)
kode = pilih_model("model_batch")
st.space("small")
citra.batch(kode)
