import io
from contextlib import redirect_stdout

import streamlit as st

from utils.info import MODEL, MODELS, metrik
from utils.model import muat_model
from utils.tampilan import alur, angka, daftar_info, kepala_halaman, persen

kepala_halaman("Model yang dipakai", "Dua arsitektur, masing-masing dilatih dengan data asli dan data augmentasi", ("2 arsitektur", "4 model .keras"))
st.space("small")

st.markdown(
    "Proyek ini membandingkan **CNN yang dirancang dan dilatih dari nol** dengan **EfficientNetB0** yang memakai "
    "*transfer learning* dari ImageNet. Kedua arsitektur dilatih dua kali: sekali dengan data asli, sekali dengan "
    "data asli + augmentasi 1:1. Hasilnya empat model."
)

cnn, eff = metrik("cnn_ori"), metrik("effnet_ori")
kiri, kanan = st.columns(2, gap="large")

with kiri.container(border=True, height="stretch", key="kartu_cnn"):
    st.markdown("#### :material/grid_on: CNN dari nol")
    st.markdown(":blue-badge[Deep learning] :orange-badge[Dilatih dari nol] :green-badge[Ringan]")
    alur([
        ("Input", "Citra 64×64×3"),
        ("Skala", "Rescaling 1/255"),
        ("Fitur", "4 blok konvolusi 32→64→128→256"),
        ("Ringkas", "Global average pooling + dropout 0,4"),
        ("Output", "Dense softmax 10 kelas"),
    ])
    st.space("small")
    daftar_info([
        ("Jumlah parameter", angka(int(cnn["Parameter"]))),
        ("Isi tiap blok", "2× (Conv 3×3 + BatchNorm + ReLU) + MaxPool"),
        ("Optimizer", "Adam, learning rate 0,001"),
        ("Epoch maksimal", "30, batch 64"),
        ("Waktu tebak", f"{cnn['Inferensi (ms/citra)']:.1f} ms per citra".replace(".", ",")),
        ("Ukuran file", f"{(MODELS / 'cnn_ori.keras').stat().st_size / 1e6:.0f} MB"),
    ])

with kanan.container(border=True, height="stretch", key="kartu_effnet"):
    st.markdown("#### :material/auto_awesome: EfficientNetB0")
    st.markdown(":blue-badge[Deep learning] :violet-badge[Transfer learning] :orange-badge[Bobot ImageNet]")
    alur([
        ("Input", "Citra 64×64×3"),
        ("Perbesar", "Resizing ke 128×128"),
        ("Fitur", "EfficientNetB0 tanpa kepala (pooling rata-rata)"),
        ("Ringkas", "Dropout 0,3"),
        ("Output", "Dense softmax 10 kelas"),
    ])
    st.space("small")
    daftar_info([
        ("Jumlah parameter", angka(int(eff["Parameter"]))),
        ("Tahap 1 (5 epoch)", "Base dibekukan, kepala dilatih, lr 0,001"),
        ("Tahap 2 (10 epoch)", "Fine-tuning blok 5a ke atas, lr 0,0001"),
        ("BatchNorm", "Tetap dibekukan saat fine-tuning"),
        ("Waktu tebak", f"{eff['Inferensi (ms/citra)']:.1f} ms per citra".replace(".", ",")),
        ("Ukuran file", f"{(MODELS / 'effnet_ori.keras').stat().st_size / 1e6:.0f} MB"),
    ])

st.space("small")
with st.container(border=True, key="kartu_krem_training"):
    st.markdown("#### :material/model_training: Aturan training yang sama untuk keempat model")
    daftar_info([
        ("Loss", "Sparse categorical crossentropy"),
        ("Early stopping", "Pantau val accuracy, sabar 6 epoch, ambil bobot terbaik"),
        ("Learning rate turun", "×0,5 jika val loss tidak membaik 3 epoch"),
        ("Model disimpan", "ModelCheckpoint, hanya versi val accuracy terbaik (.keras)"),
        ("Seed", "42, supaya hasil bisa diulang"),
        ("Perangkat", "CPU laptop (tanpa GPU)"),
    ])
    st.caption("Kenapa citra diperbesar untuk EfficientNetB0? Bobot ImageNet dilatih dengan foto 224×224. Citra 64×64 terlalu kecil, jadi diperbesar 2× agar fitur di lapisan dalam tidak habis menyusut.")

st.space("small")
st.subheader("Empat model yang tersimpan", icon=":material/inventory_2:")
for kode, info in MODEL.items():
    m = metrik(kode)
    with st.expander(f"{info['judul']} · `{kode}.keras` · akurasi {persen(m['Accuracy'])}", icon=info["ikon"]):
        daftar_info([
            ("Data training", f"{angka(int(m['Jumlah data train']))} citra ({info['data'].lower()})"),
            ("Epoch terbaik", str(int(m["Epoch terbaik"]))),
            ("Waktu training", f"{m['Waktu training (menit)']:.0f} menit"),
            ("Selisih train−val", f"{m['Gap overfitting']:.2%}".replace(".", ",")),
        ])
        if st.toggle("Tampilkan susunan lapisan (model.summary)", key=f"ringkas_{kode}"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                muat_model(kode).summary(line_length=90)
            st.code(buf.getvalue(), language=None)
