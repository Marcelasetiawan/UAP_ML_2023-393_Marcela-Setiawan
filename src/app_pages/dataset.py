import pandas as pd
import streamlit as st

from utils.info import KELAS, NAMA, evaluasi
from utils.tampilan import LAUT, MATAHARI, TINTA, alur, angka, daftar_info, kartu_kelas, kepala_halaman

data = evaluasi()["data"]
split = pd.DataFrame(data["per_kelas"]).loc[KELAS]
split["total"] = split.sum(axis=1)

kepala_halaman("Dataset & proses", "Dari 27.000 citra mentah sampai siap dipakai training", ("Sentinel-2", "Eropa · 10 m/piksel"))
st.space("small")

kiri, kanan = st.columns([1, 1.3], gap="large")
with kiri.container(border=True, height="stretch", key="kartu_krem_sumber"):
    st.markdown("#### :material/public: Tentang EuroSAT")
    st.markdown(
        "EuroSAT berisi potongan citra satelit **Sentinel-2** dari 34 negara Eropa. Setiap citra berukuran "
        "64×64 piksel dan mencakup area 640×640 meter. Proyek ini memakai versi **RGB** (3 warna), bukan versi 13 band."
    )
    daftar_info([
        ("Sumber", "Helber dkk., 2019 (IEEE JSTARS)"),
        ("Jumlah awal", f"{angka(data['total_awal'])} citra"),
        ("Kelas", "10 jenis tutupan lahan"),
        ("Format", "JPG, 64×64 piksel, RGB"),
    ])
with kanan.container(border=True, height="stretch", key="kartu_sebaran"):
    st.markdown("#### :material/bar_chart: Sebaran kelas setelah dibersihkan")
    d = split.reset_index(names="kode")
    d["Kelas"] = d["kode"].map(NAMA)
    st.echarts_chart(
        {
            "dataset": {"source": d[["Kelas", "train", "val", "test"]]},
            "legend": {"bottom": 0},
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 8, "right": 8, "top": 10, "bottom": 36, "containLabel": True},
            "xAxis": {"type": "value"},
            "yAxis": {"type": "category", "inverse": True},
            "color": [LAUT, MATAHARI, "#ef8a6f"],
            "series": [
                {"type": "bar", "name": s, "stack": "total", "encode": {"x": s, "y": "Kelas"}, "itemStyle": {"borderColor": TINTA, "borderWidth": 1}}
                for s in ["train", "val", "test"]
            ],
        },
        height=360,
        key="grafik_sebaran",
        alt="Jumlah citra per kelas, antara 2.000 dan 3.000, dibagi train, validation, dan test",
    )
    st.caption("Jumlah per kelas tidak sama persis (2.000–3.000 citra), tetapi tidak terlalu timpang.")

st.space("small")
with st.container(border=True, key="kartu_proses"):
    st.markdown("#### :material/conversion_path: Langkah persiapan data")
    alur([
        ("1 · Muat", f"Ekstrak zip, baca {angka(data['total_awal'])} citra"),
        ("2 · Bersihkan", f"Buang {data['dibuang_duplikat']} citra duplikat"),
        ("3 · Bagi", "Train 70% · val 15% · test 15%, stratified"),
        ("4 · Augmentasi", "Hanya train, 1 : 1"),
        ("5 · Training", "Input 64×64, skala diatur di dalam model"),
    ])
    st.space("small")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Kenapa ada citra yang dibuang?**")
        st.markdown(
            f"Pengecekan MD5 (sama persis) dan dHash (sangat mirip) menemukan {data['dibuang_duplikat']} citra duplikat, "
            "semuanya di kelas Laut / danau, yang memang banyak berisi air polos. Kalau dibiarkan, citra "
            "kembar bisa masuk train dan test sekaligus, sehingga akurasi test terlihat lebih tinggi dari aslinya."
        )
    with b:
        st.markdown("**Kenapa dibagi sebelum augmentasi?**")
        st.markdown(
            "Supaya tidak ada versi putar dari citra test yang ikut dipelajari saat training. Data validation dipakai "
            "untuk memilih epoch terbaik, sedangkan data test baru dipakai di akhir untuk penilaian."
        )

st.space("small")
st.subheader("Contoh tiap kelas dan jumlahnya", icon=":material/photo_library:")
kartu_kelas({k: int(split.loc[k, "total"]) for k in KELAS})

with st.expander("Tabel pembagian data", icon=":material/table:"):
    tabel = split.rename(index=NAMA)
    tabel.loc["Total"] = tabel.sum()
    st.dataframe(tabel, column_config={"val": "validation"})
