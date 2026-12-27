"""Sebelum-Sesudah: deteksi perubahan lahan dengan Post-Classification Comparison."""

import hashlib
import html

import streamlit as st
from PIL import Image

from utils.info import KELAS, MODEL, MODEL_TERBAIK, NAMA, WARNA
from utils.perubahan import (
    FOLDER_CONTOH, LUAS_UBIN_KM2, citra_simulasi, daftar_contoh_asli, gambar_perubahan, gambar_peta,
    potong_ubin, ringkas, samakan, tebak_ubin, transisi,
)
from utils.model import porsi_ubin_asing
from utils.tampilan import PASTEL, TINTA, alur, kartu_stat, kepala_halaman, persen

ss = st.session_state

BATAS_UBIN_ASING = 0.3  # peringatan jika >= 30% ubin tidak mirip citra satelit


@st.cache_data(show_spinner="Memeriksa apakah ini citra satelit...", max_entries=20)
def cek_ubin_asing(_g: Image.Image, kunci: str) -> float:
    return porsi_ubin_asing(potong_ubin(_g))

# keterangan contoh foto asli (file: assets/sebelum_sesudah/<nama>_sebelum.png & _sesudah.png)
INFO_ASLI = {
    "grunheide": {
        "judul": "Grünheide, Jerman (area luas)",
        "sebelum": "26 Juli 2019",
        "sesudah": "15 Juli 2023",
        "cerita": "Hutan pinus yang sejak 2020 dibuka untuk pabrik mobil listrik.",
    },
    "grunheide_pabrik": {
        "judul": "Grünheide, Jerman (fokus pabrik)",
        "sebelum": "26 Juli 2019",
        "sesudah": "7 Juli 2023",
        "cerita": "Area pabrik mobil listrik, diambil lebih dekat dan pada hari yang lebih jernih.",
    },
}

kepala_halaman(
    "Mesin Waktu Lahan",
    "Deteksi perubahan lahan: klasifikasi dua citra, lalu bandingkan hasilnya ubin demi ubin",
    ("Post-Classification", "ubin 64×64 px"),
)
st.space("small")

alur([
    ("1", "Citra sebelum & sesudah"),
    ("2", "Potong jadi ubin 64×64"),
    ("3", "Tebak kelas tiap ubin"),
    ("4", "Bandingkan kelasnya"),
    ("5", "Peta perubahan"),
])
st.space("small")

# ---------- pilih sumber & model ----------
SUMBER = {
    "simulasi": ":material/science: Simulasi (EuroSAT)",
    "asli": ":material/satellite_alt: Foto satelit asli",
    "unggah": ":material/upload: Unggah sendiri",
}
with st.container(border=True, key="kartu_ss_input"):
    kiri, kanan = st.columns([1.6, 1], vertical_alignment="bottom")
    sumber = kiri.segmented_control("Sumber citra", list(SUMBER), format_func=SUMBER.get, default="simulasi",
                                    required=True, key="ss_sumber", wrap=True)
    kode = kanan.selectbox("Model", list(MODEL), index=list(MODEL).index(MODEL_TERBAIK),
                           format_func=lambda k: MODEL[k]["judul"], key="ss_model")

    label_a, label_b = "Sebelum", "Sesudah"
    if sumber == "simulasi":
        a, b, _, _ = citra_simulasi()
        kunci = "simulasi"
        st.caption("**Simulasi**: kedua citra disusun dari 64 potongan citra test EuroSAT (8×8). Di citra sesudah, sebagian "
                   "hutan diganti kawasan industri dan padang rumput diganti permukiman. Potongan yang tidak berubah memakai "
                   "citra yang persis sama.")
    elif sumber == "asli":
        pilihan = daftar_contoh_asli()
        if not pilihan:
            st.info("Contoh foto satelit asli belum tersedia.", icon=":material/hourglass_empty:")
            st.stop()
        nama = st.selectbox("Lokasi", pilihan, format_func=lambda n: INFO_ASLI.get(n, {}).get("judul", n), key="ss_lokasi")
        info = INFO_ASLI.get(nama, {})
        a = Image.open(FOLDER_CONTOH / f"{nama}_sebelum.png").convert("RGB")
        b = Image.open(FOLDER_CONTOH / f"{nama}_sesudah.png").convert("RGB")
        label_a = f"Sebelum · {info.get('sebelum', '')}".rstrip(" ·")
        label_b = f"Sesudah · {info.get('sesudah', '')}".rstrip(" ·")
        kunci = f"asli_{nama}"
        st.caption(f"{info.get('cerita', '')} Sentinel-2 L1C (Copernicus), band B04-B03-B02, diubah ke 10 m/piksel.")
    else:
        k1, k2 = st.columns(2)
        fa = k1.file_uploader("Citra sebelum", type=["png", "jpg", "jpeg", "tif", "tiff"], key="ss_up_a")
        fb = k2.file_uploader("Citra sesudah", type=["png", "jpg", "jpeg", "tif", "tiff"], key="ss_up_b")
        st.caption("Pakai dua citra dari lokasi dan ukuran yang sama, idealnya 10 m per piksel seperti EuroSAT.")
        if not (fa and fb):
            st.info("Unggah citra sebelum dan sesudah untuk mulai.", icon=":material/upload:")
            st.stop()
        a, b = Image.open(fa).convert("RGB"), Image.open(fb).convert("RGB")
        kunci = hashlib.md5(fa.getvalue() + fb.getvalue()).hexdigest()

a, b, diubah = samakan(a, b)
if diubah:
    st.caption(f"Ukuran citra disesuaikan menjadi {a.width}×{a.height} px supaya pas dibagi ubin 64×64.")

if sumber == "asli":
    st.warning(
        "**Perlu diingat:** model dilatih dengan citra EuroSAT. Hutan pinus yang gelap dan rata di foto ini mirip permukaan air, "
        "jadi banyak ubin hutan bisa ditebak sebagai danau atau padang rumput (*domain shift*). "
        "Bandingkan dengan contoh simulasi untuk melihat cara kerja yang ideal.",
        icon=":material/warning:",
    )

if sumber == "unggah":
    asing_a, asing_b = cek_ubin_asing(a, f"{kunci}_a"), cek_ubin_asing(b, f"{kunci}_b")
    if max(asing_a, asing_b) >= BATAS_UBIN_ASING:
        st.error(
            f"**Citra ini sepertinya bukan citra satelit, atau sangat berbeda dari citra EuroSAT.** "
            f"{persen(asing_a, 0)} ubin citra sebelum dan {persen(asing_b, 0)} ubin citra sesudah tidak mirip citra satelit "
            "yang dipelajari model. Peta perubahan di bawah **tidak bisa dipercaya**. Pakai citra satelit 10 m per piksel, "
            "misalnya dari Copernicus Browser (band B04-B03-B02).",
            icon=":material/warning:",
        )

ka, ya = tebak_ubin(a, f"{kunci}_a", kode)
kb, yb = tebak_ubin(b, f"{kunci}_b", kode)
total = ka.size
berubah = int((ka != kb).sum())

# ---------- citra & peta kelas ----------
st.space("small")
warna_on = st.toggle("Tampilkan warna kelas di atas citra", value=True, key="ss_warna")


def tampil(g: Image.Image, kelas) -> Image.Image:
    return gambar_peta(g, kelas) if warna_on else g.resize((g.width * 2, g.height * 2), Image.NEAREST)


kiri, kanan = st.columns(2)
with kiri.container(border=True, key="kartu_ss_sebelum"):
    st.markdown(f"#### :material/history: {label_a}")
    st.image(tampil(a, ka), width="stretch")
with kanan.container(border=True, key="kartu_ss_sesudah"):
    st.markdown(f"#### :material/update: {label_b}")
    st.image(tampil(b, kb), width="stretch")


def legenda(kelas: list[str]) -> None:
    isi = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:6px;margin:0 14px 6px 0;font-weight:600;color:{TINTA}">'
        f'<i style="width:14px;height:14px;border-radius:4px;border:2px solid {TINTA};background:{WARNA[k]}"></i>'
        f"{html.escape(NAMA[k])}</span>"
        for k in kelas
    )
    st.html(f"<div>{isi}</div>")


legenda([k for k in KELAS if (ka == k).any() or (kb == k).any()])

# ---------- ringkasan ----------
st.space("small")
st.subheader("Apa yang berubah?", icon=":material/difference:")
tab = ringkas(ka, kb)
turun = tab["Selisih"].idxmin()
naik = tab["Selisih"].idxmax()


def km2(n: int) -> str:
    return f"{n * LUAS_UBIN_KM2:.2f} km²".replace(".", ",")


kartu_stat([
    {"judul": "Ubin berubah", "nilai": f"{berubah} / {total}", "sub": f"{persen(berubah / total, 1)} dari seluruh area",
     "ikon": "petak", "warna": "kuning", "bar": berubah / total},
    {"judul": "Luas berubah", "nilai": km2(berubah), "sub": "1 ubin = 640 × 640 m (jika 10 m/piksel)",
     "ikon": "lapis", "warna": "biru"},
    {"judul": f"Paling berkurang: {NAMA[turun]}", "nilai": f"{tab.loc[turun, 'Selisih']:+d} ubin",
     "sub": f"{tab.loc[turun, 'Sebelum']} → {tab.loc[turun, 'Sesudah']} ubin", "ikon": "salin", "warna": "pink",
     "bar": tab.loc[turun, "Sesudah"] / max(tab.loc[turun, "Sebelum"], 1)},
    {"judul": f"Paling bertambah: {NAMA[naik]}", "nilai": f"{tab.loc[naik, 'Selisih']:+d} ubin",
     "sub": f"{tab.loc[naik, 'Sebelum']} → {tab.loc[naik, 'Sesudah']} ubin", "ikon": "kilau", "warna": "mint"},
])
st.caption(f"Keyakinan rata-rata model: {persen(float(ya.mean()), 0)} (sebelum) dan {persen(float(yb.mean()), 0)} (sesudah).")

st.space("small")
kiri, kanan = st.columns([1.15, 1])
with kiri.container(border=True, height="stretch", key="kartu_ss_peta"):
    st.markdown("#### :material/map: Peta perubahan")
    if berubah:
        st.image(gambar_perubahan(b, ka, kb), width="stretch")
        st.caption("Ubin berbingkai = kelasnya berubah. Warnanya = kelas yang baru. Ubin pudar = tidak berubah.")
    else:
        st.image(b.resize((b.width * 2, b.height * 2), Image.NEAREST), width="stretch")
        st.caption("Tidak ada ubin yang berubah kelas.")

with kanan.container(border=True, height="stretch", key="kartu_ss_transisi"):
    st.markdown("#### :material/swap_horiz: Dari apa menjadi apa")
    tr = transisi(ka, kb)
    if len(tr):
        tr["Luas"] = [km2(int(n)) for n in tr["Ubin"]]
        tr["Dari"] = tr["Dari"].map(NAMA)
        tr["Menjadi"] = tr["Menjadi"].map(NAMA)
        st.dataframe(tr, hide_index=True, width="stretch")
    else:
        st.caption("Belum ada perubahan.")

st.space("small")
with st.container(border=True, key="kartu_ss_grafik"):
    st.markdown("#### :material/bar_chart: Jumlah ubin per kelas")
    tampak = tab[(tab["Sebelum"] > 0) | (tab["Sesudah"] > 0)]
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "legend": {"top": 0, "textStyle": {"color": TINTA, "fontWeight": 600}},
            "grid": {"left": 8, "right": 16, "top": 36, "bottom": 8, "containLabel": True},
            "xAxis": {"type": "category", "data": [NAMA[k] for k in tampak.index],
                      "axisLabel": {"color": TINTA, "interval": 0, "rotate": 20}},
            "yAxis": {"type": "value", "name": "ubin"},
            "series": [
                {"type": "bar", "name": label_a, "data": tampak["Sebelum"].tolist(),
                 "itemStyle": {"color": PASTEL["pink"][1], "borderColor": TINTA, "borderWidth": 1.5, "borderRadius": 6}},
                {"type": "bar", "name": label_b, "data": tampak["Sesudah"].tolist(),
                 "itemStyle": {"color": PASTEL["ungu"][1], "borderColor": TINTA, "borderWidth": 1.5, "borderRadius": 6}},
            ],
        },
        height=320, key=f"ss_grafik_{kunci}_{kode}",
        alt=f"Jumlah ubin per kelas sebelum dan sesudah. Paling berkurang {NAMA[turun]}, paling bertambah {NAMA[naik]}.",
    )

# ---------- kesimpulan ----------
st.space("small")
with st.container(border=True, key="kartu_ss_simpul"):
    st.markdown("#### :material/lightbulb: Kesimpulan")
    if not berubah:
        st.markdown(f"Menurut **{MODEL[kode]['nama']}**, tidak ada perubahan jenis lahan di antara kedua citra.")
    else:
        teks = (f"Menurut **{MODEL[kode]['nama']}**, **{berubah} dari {total} ubin** ({persen(berubah / total, 1)}) berubah jenis lahan, "
                f"kira-kira **{km2(berubah)}**.")
        if len(tr):
            atas = tr.iloc[0]
            teks += f" Perubahan terbanyak: **{atas['Dari']} → {atas['Menjadi']}** ({atas['Ubin']} ubin)."
        for k in ("Forest", "Industrial", "Residential"):
            s = int(tab.loc[k, "Selisih"])
            if s:
                teks += (f" {NAMA[k]} {'bertambah' if s > 0 else 'berkurang'} dari {tab.loc[k, 'Sebelum']} "
                         f"menjadi {tab.loc[k, 'Sesudah']} ubin.")
        st.markdown(teks)
        if sumber == "asli" and ((tr["Menjadi"] == NAMA["SeaLake"]) & (tr["Dari"] == NAMA["Forest"])).any():
            st.markdown("Perubahan **Hutan → Laut / danau** hampir pasti salah baca: di lokasi ini tidak ada danau baru. "
                        "Ini contoh nyata *domain shift*. Perubahan yang benar terlihat di tengah citra, tempat hutan "
                        "menjadi kawasan industri.")
    st.caption("Post-Classification Comparison: kedua citra diklasifikasi terpisah, lalu hasilnya dibandingkan. "
               "Kesalahan tebak di salah satu citra ikut terbaca sebagai perubahan, jadi hasilnya sebaik model yang dipakai.")
