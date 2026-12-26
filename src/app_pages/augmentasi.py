import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from utils.dataset import augmentasi, buka, pemilih_contoh
from utils.info import KELAS, NAMA, evaluasi, perbandingan
from utils.tampilan import KORAL, TINTA, angka, kepala_halaman, persen

data = evaluasi()["data"]
tabel = perbandingan()

kepala_halaman("Original vs augmentasi", "Augmentasi menambah variasi citra training tanpa mengambil foto baru", ("Rasio 1 : 1", "batas UAP 1 : 4"))
st.space("small")

with st.container(horizontal=True, key="metrik_aug"):
    st.metric("Train original", angka(data["train"]), border=True, icon=":material/image:")
    st.metric("Citra hasil augmentasi", angka(data["augmentasi"]), "+1 untuk setiap citra asli", delta_color="off", delta_arrow="off", border=True, icon=":material/auto_fix_high:")
    st.metric("Total train augmentasi", angka(data["train"] + data["augmentasi"]), "2× lebih banyak", delta_color="off", delta_arrow="off", border=True, icon=":material/stacks:")
    st.metric("Validation & test", "tidak diubah", f"{angka(data['val'])} + {angka(data['test'])} citra asli", delta_color="off", delta_arrow="off", border=True, icon=":material/lock:")

st.space("small")
with st.container(border=True, key="kartu_jumlah"):
    st.markdown("#### :material/stacked_bar_chart: Jumlah data train per kelas")
    per = pd.DataFrame({"Kelas": [NAMA[k] for k in KELAS], "Original": [data["per_kelas"]["train"][k] for k in KELAS]})
    per["Augmentasi"] = per["Original"]  # rasio 1:1, jadi tiap kelas bertambah sama banyak
    st.echarts_chart(
        {
            "dataset": {"source": per},
            "legend": {"bottom": 0},
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 8, "right": 8, "top": 12, "bottom": 36, "containLabel": True},
            "xAxis": {"type": "category", "axisLabel": {"interval": 0, "rotate": 25, "fontSize": 11}},
            "yAxis": {"type": "value"},
            "color": ["#9fb7b4", KORAL],
            "series": [
                {"type": "bar", "name": s, "stack": "total", "encode": {"x": "Kelas", "y": s}, "itemStyle": {"borderColor": TINTA, "borderWidth": 1.2}}
                for s in ["Original", "Augmentasi"]
            ],
        },
        height=320,
        key="grafik_jumlah_aug",
        alt="Jumlah data train per kelas berlipat dua setelah augmentasi 1 banding 1",
    )
    st.caption("Augmentasi hanya untuk data train. Validation dan test tetap citra asli supaya penilaian model jujur.")

# ---------- coba augmentasi ----------
st.space("small")
with st.container(border=True, key="kartu_krem_coba"):
    st.markdown("#### :material/auto_fix_high: Coba sendiri: satu citra, banyak variasi")
    st.session_state.setdefault("benih_aug", 0)
    baris = pemilih_contoh("contoh_aug")
    st.button("Augmentasi ulang", icon=":material/refresh:", key="tombol_aug", on_click=lambda: st.session_state.update(benih_aug=st.session_state.benih_aug + 1))
    asli = buka(baris["file"])
    rng = np.random.default_rng(st.session_state.benih_aug)
    # grid: 5 sejajar di laptop, 2 per baris di HP
    kolom = st.grid(5, min_column_width=140, gap="small")
    kolom.image(asli.resize((160, 160), Image.NEAREST), caption="Asli", width="stretch", alt="Citra asli")
    for _ in range(4):
        hasil, ket = augmentasi(asli, rng)
        kolom.image(hasil.resize((160, 160), Image.NEAREST), caption=ket, width="stretch", alt=f"Citra hasil augmentasi: {ket}")
    st.caption(
        "Citra satelit dipotret dari atas, jadi tidak punya arah atas-bawah. Hutan yang diputar tetap hutan, "
        "sehingga putar dan cermin aman dipakai. Kecerahan dan kontras ditambahkan untuk meniru beda cuaca dan musim."
    )

# ---------- pengaruh ----------
st.space("small")
with st.container(border=True, key="kartu_pengaruh"):
    st.markdown("#### :material/trending_up: Pengaruhnya ke model")
    baris = []
    for ars in ["CNN", "EfficientNetB0"]:
        o = tabel[(tabel["Arsitektur"] == ars) & (tabel["Data"] == "Original")].iloc[0]
        a = tabel[(tabel["Arsitektur"] == ars) & (tabel["Data"] == "Augmentasi")].iloc[0]
        baris.append({
            "Arsitektur": ars,
            "Akurasi original": persen(o["Accuracy"]), "Akurasi augmentasi": persen(a["Accuracy"]),
            "Naik": f"+{(a['Accuracy'] - o['Accuracy']) * 100:.2f} poin".replace(".", ","),
            "Citra salah": f"{round((1 - o['Accuracy']) * data['test'])} → {round((1 - a['Accuracy']) * data['test'])}",
            "Selisih train−val": f"{persen(o['Gap overfitting'])} → {persen(a['Gap overfitting'])}",
            "Waktu training": f"{o['Waktu training (menit)']:.0f} → {a['Waktu training (menit)']:.0f} menit",
        })
    st.table(pd.DataFrame(baris).set_index("Arsitektur"))
    st.markdown(
        "Augmentasi menaikkan akurasi kedua arsitektur dan memperkecil selisih train−validation, tetapi waktu training "
        "hampir dua kali lipat. CNN yang dilatih dari nol paling diuntungkan karena tidak punya pengetahuan awal dari ImageNet."
    )
