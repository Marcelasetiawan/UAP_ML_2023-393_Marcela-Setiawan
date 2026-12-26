"""Perbandingan skenario: pilih dua model, lihat apa yang diubah (sebab) dan apa hasilnya (akibat)."""

import html

import pandas as pd
import streamlit as st

from utils.dataset import buka, daftar_contoh
from utils.info import KELAS, MODEL, NAMA, evaluasi, metrik
from utils.model import prediksi_banyak
from utils.tampilan import (
    KORAL, PASTEL, TINTA, angka, gambar_uri, kartu_stat, kepala_halaman, persen,
)

ss = st.session_state
ev = evaluasi()
N_TEST = ev["data"]["test"]

# pasangan siap pakai: (judul, A, B)
PRESET = {
    "Efek augmentasi pada CNN": ("cnn_ori", "cnn_aug"),
    "Efek augmentasi pada EfficientNet": ("effnet_ori", "effnet_aug"),
    "Efek transfer learning (data asli)": ("cnn_ori", "effnet_ori"),
    "Efek transfer learning (augmentasi)": ("cnn_aug", "effnet_aug"),
    "Paling dasar vs terbaik": ("cnn_ori", "effnet_aug"),
}
ss.setdefault("skn_a", "cnn_ori")
ss.setdefault("skn_b", "cnn_aug")


def pakai_preset() -> None:
    pilih = ss.get("skn_preset")
    if pilih:
        ss.skn_a, ss.skn_b = PRESET[pilih]


def tukar() -> None:
    ss.skn_a, ss.skn_b = ss.skn_b, ss.skn_a
    ss.skn_preset = None


def lepas_preset() -> None:
    ss.skn_preset = None


def nama_model(kode: str) -> str:
    return MODEL[kode]["judul"]


def poin(x: float) -> str:
    """Selisih akurasi dalam poin persen: 0.0075 -> '+0,75 poin'."""
    return f"{x * 100:+.2f} poin".replace(".", ",")


kepala_halaman(
    "Perbandingan skenario",
    "Pilih dua skenario, lalu lihat apa yang diubah (sebab) dan apa hasilnya (akibat)",
    ("2 skenario", "sebab → akibat"),
)
st.space("small")

# ---------- pilih dua skenario ----------
st.pills("Pasangan cepat", list(PRESET), key="skn_preset", on_change=pakai_preset,
         help="Pilih salah satu untuk langsung mengisi skenario A dan B.")
kiri, tengah, kanan = st.columns([1, 0.18, 1], vertical_alignment="center")
with kiri.container(border=True, key="kartu_skn_a"):
    st.selectbox("Skenario A (sebelum)", list(MODEL), format_func=nama_model, key="skn_a", on_change=lepas_preset)
with tengah:
    st.button("Tukar", icon=":material/swap_horiz:", key="tombol_tukar", on_click=tukar, help="Tukar A dan B", width="stretch")
with kanan.container(border=True, key="kartu_skn_b"):
    st.selectbox("Skenario B (sesudah)", list(MODEL), format_func=nama_model, key="skn_b", on_change=lepas_preset)

a, b = ss.skn_a, ss.skn_b
if a == b:
    st.info("Pilih dua skenario yang berbeda supaya bisa dibandingkan.", icon=":material/info:")
    st.stop()

ia, ib = MODEL[a], MODEL[b]
ma, mb = metrik(a), metrik(b)

# ---------- SEBAB ----------
st.space("small")
st.subheader("Sebab: apa yang diubah?", icon=":material/tune:")
diubah = []
if ia["arsitektur"] != ib["arsitektur"]:
    diubah.append(f"arsitektur ({ia['arsitektur']} → {ib['arsitektur']})")
if ia["data"] != ib["data"]:
    diubah.append(f"data training ({ia['data'].lower()} → {ib['data'].lower()})")

with st.container(border=True, key="kartu_sebab"):
    if len(diubah) == 1:
        st.markdown(f"Hanya **satu hal** yang diubah: **{diubah[0]}**. Hal lain sama, jadi perbedaan hasil di bawah "
                    f"bisa dianggap **akibat** dari perubahan itu.")
    else:
        st.markdown(f"Ada **dua hal** yang diubah sekaligus: **{diubah[0]}** dan **{diubah[1]}**. Perbedaan hasil di bawah "
                    f"adalah gabungan keduanya. Untuk melihat pengaruh satu per satu, pilih pasangan yang hanya beda satu hal.")
    tabel_sebab = pd.DataFrame(
        {
            "Hal": ["Arsitektur", "Data training", "Jumlah citra train", "Jumlah parameter", "Bobot awal"],
            "Skenario A": [ia["arsitektur"], ia["data"], angka(int(ma["Jumlah data train"])), angka(int(ma["Parameter"])),
                           "ImageNet" if ia["arsitektur"] != "CNN" else "acak (dari nol)"],
            "Skenario B": [ib["arsitektur"], ib["data"], angka(int(mb["Jumlah data train"])), angka(int(mb["Parameter"])),
                           "ImageNet" if ib["arsitektur"] != "CNN" else "acak (dari nol)"],
        }
    )
    tabel_sebab["Status"] = ["sama" if x == y else "diubah" for x, y in zip(tabel_sebab["Skenario A"], tabel_sebab["Skenario B"])]
    st.dataframe(
        tabel_sebab.style.apply(lambda r: [f"background-color: {PASTEL['kuning'][0]}; font-weight: 700" if r["Status"] == "diubah" else "" for _ in r], axis=1),
        hide_index=True, width="stretch",
    )

# ---------- AKIBAT ----------
st.space("small")
st.subheader("Akibat: apa yang berubah?", icon=":material/trending_up:")


def cm_salah(kode: str) -> int:
    cm = ev["model"][MODEL[kode]["nama"]]["confusion_matrix"]
    return int(sum(sum(r) for r in cm) - sum(cm[i][i] for i in range(len(cm))))


def warna(lebih_baik: bool | None) -> str:
    return "kuning" if lebih_baik is None else ("mint" if lebih_baik else "pink")


def tanda(lebih_baik: bool | None) -> str:
    return "sama saja" if lebih_baik is None else ("lebih baik" if lebih_baik else "lebih buruk")


def banding(nilai_a: float, nilai_b: float, besar_baik: bool) -> bool | None:
    if abs(nilai_a - nilai_b) < 1e-9:
        return None
    return (nilai_b > nilai_a) == besar_baik


sa, sb = cm_salah(a), cm_salah(b)
d_acc = mb["Accuracy"] - ma["Accuracy"]
d_f1 = mb["F1 (macro)"] - ma["F1 (macro)"]
g_acc = banding(ma["Accuracy"], mb["Accuracy"], True)
g_f1 = banding(ma["F1 (macro)"], mb["F1 (macro)"], True)
g_gap = banding(ma["Gap overfitting"], mb["Gap overfitting"], False)
g_salah = banding(sa, sb, False)
g_latih = banding(ma["Waktu training (menit)"], mb["Waktu training (menit)"], False)
g_tebak = banding(ma["Inferensi (ms/citra)"], mb["Inferensi (ms/citra)"], False)

kartu_stat([
    {"judul": "Akurasi test", "nilai": poin(d_acc), "sub": f"{persen(ma['Accuracy'])} → {persen(mb['Accuracy'])} · {tanda(g_acc)}",
     "ikon": "target", "warna": warna(g_acc), "bar": mb["Accuracy"]},
    {"judul": "Macro F1", "nilai": f"{d_f1:+.4f}".replace(".", ","),
     "sub": f"{ma['F1 (macro)']:.4f} → {mb['F1 (macro)']:.4f} · {tanda(g_f1)}".replace(".", ","),
     "ikon": "kilau", "warna": warna(g_f1), "bar": mb["F1 (macro)"]},
    {"judul": "Citra salah tebak", "nilai": f"{sb - sa:+d}", "sub": f"{sa} → {sb} dari {angka(N_TEST)} · {tanda(g_salah)}",
     "ikon": "citra", "warna": warna(g_salah), "bar": sb / max(sa, sb)},
])
st.space("small")
kartu_stat([
    {"judul": "Selisih train–val", "nilai": poin(mb["Gap overfitting"] - ma["Gap overfitting"]),
     "sub": f"{persen(ma['Gap overfitting'])} → {persen(mb['Gap overfitting'])} · {tanda(g_gap)}",
     "ikon": "lapis", "warna": warna(g_gap), "bar": mb["Gap overfitting"] / 0.05},
    {"judul": "Waktu training", "nilai": f"{mb['Waktu training (menit)'] - ma['Waktu training (menit)']:+.0f} menit",
     "sub": f"{ma['Waktu training (menit)']:.0f} → {mb['Waktu training (menit)']:.0f} menit · {tanda(g_latih)}",
     "ikon": "gembok", "warna": warna(g_latih), "bar": mb["Waktu training (menit)"] / max(ma["Waktu training (menit)"], mb["Waktu training (menit)"])},
    {"judul": "Waktu tebak per citra", "nilai": f"{mb['Inferensi (ms/citra)'] - ma['Inferensi (ms/citra)']:+.1f} ms".replace(".", ","),
     "sub": f"{ma['Inferensi (ms/citra)']:.1f} → {mb['Inferensi (ms/citra)']:.1f} ms · {tanda(g_tebak)}".replace(".", ","),
     "ikon": "petak", "warna": warna(g_tebak), "bar": mb["Inferensi (ms/citra)"] / max(ma["Inferensi (ms/citra)"], mb["Inferensi (ms/citra)"])},
])
st.caption("Hijau = skenario B lebih baik, pink = lebih buruk. Selisih train–val dan waktu: makin kecil makin baik. "
           "Bar menunjukkan nilai skenario B.")

# ---------- akibat per kelas ----------
st.space("small")
pk_a = ev["model"][ia["nama"]]["per_kelas"]
pk_b = ev["model"][ib["nama"]]["per_kelas"]
per = pd.DataFrame({"Kelas": [NAMA[k] for k in KELAS], "A": [pk_a[k]["f1"] for k in KELAS], "B": [pk_b[k]["f1"] for k in KELAS]})
per["Selisih"] = per["B"] - per["A"]
per = per.sort_values("Selisih")

kiri, kanan = st.columns([1.15, 1])
with kiri.container(border=True, height="stretch", key="kartu_skn_kelas"):
    st.markdown("#### :material/bar_chart: Perubahan F1 per kelas")
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 8, "right": 50, "top": 8, "bottom": 8, "containLabel": True},
            "xAxis": {"type": "value", "axisLabel": {"formatter": "{value}"}},
            "yAxis": {"type": "category", "data": per["Kelas"].tolist(), "axisTick": {"show": False}, "axisLabel": {"color": TINTA}},
            "series": [{
                "type": "bar", "name": "Selisih F1 (poin)", "barWidth": 16,
                "label": {"show": True, "position": "right", "color": TINTA, "fontWeight": 700},
                "data": [
                    {"value": round(v * 100, 2), "itemStyle": {"color": PASTEL["mint"][1] if v >= 0 else KORAL, "borderColor": TINTA, "borderWidth": 1.5, "borderRadius": 6}}
                    for v in per["Selisih"]
                ],
            }],
        },
        height=360, key=f"skn_kelas_{a}_{b}",
        alt=f"Selisih F1 per kelas dari {ia['nama']} ke {ib['nama']}. Naik paling besar: {per.iloc[-1]['Kelas']}.",
    )
    st.caption("Angka = selisih F1 dalam poin persen (B dikurangi A). Hijau = membaik, koral = memburuk.")

with kanan.container(border=True, height="stretch", key="kartu_skn_tukar"):
    st.markdown("#### :material/swap_calls: Salah tebak yang paling berubah")
    cm_a = ev["model"][ia["nama"]]["confusion_matrix"]
    cm_b = ev["model"][ib["nama"]]["confusion_matrix"]
    baris = []
    for i, ki in enumerate(KELAS):
        for j, kj in enumerate(KELAS):
            if i != j and (cm_a[i][j] or cm_b[i][j]):
                baris.append({"Label asli": NAMA[ki], "Ditebak sebagai": NAMA[kj], "A": cm_a[i][j], "B": cm_b[i][j], "Perubahan": cm_b[i][j] - cm_a[i][j]})
    ubah = pd.DataFrame(baris)
    ubah = ubah.reindex(ubah["Perubahan"].abs().sort_values(ascending=False).index).head(8)
    st.dataframe(
        ubah, hide_index=True, width="stretch",
        column_config={"Perubahan": st.column_config.NumberColumn(format="%+d", help="Negatif = kesalahan berkurang")},
    )
    st.caption("Angka negatif berarti kesalahan itu berkurang di skenario B.")

# ---------- bukti langsung pada contoh citra ----------
st.space("small")
st.subheader("Bukti langsung pada 200 contoh citra test", icon=":material/image_search:")


@st.cache_data(show_spinner="Menebak 200 contoh citra...")
def tebak_contoh(kode: str) -> list[str]:
    df = daftar_contoh()
    p = prediksi_banyak(kode, [buka(f) for f in df["file"]])
    return p.idxmax(axis=1).tolist()


contoh = daftar_contoh().copy()
contoh["A"] = tebak_contoh(a)
contoh["B"] = tebak_contoh(b)
diperbaiki = contoh[(contoh["A"] != contoh["label"]) & (contoh["B"] == contoh["label"])]
dirusak = contoh[(contoh["A"] == contoh["label"]) & (contoh["B"] != contoh["label"])]

kartu_stat([
    {"judul": "Benar di A", "nilai": f"{(contoh['A'] == contoh['label']).sum()} / {len(contoh)}", "sub": ia["nama"], "ikon": "target", "warna": "pink"},
    {"judul": "Benar di B", "nilai": f"{(contoh['B'] == contoh['label']).sum()} / {len(contoh)}", "sub": ib["nama"], "ikon": "target", "warna": "ungu"},
    {"judul": "Diperbaiki B", "nilai": str(len(diperbaiki)), "sub": "A salah, B benar", "ikon": "kilau", "warna": "mint"},
    {"judul": "Dirusak B", "nilai": str(len(dirusak)), "sub": "A benar, B salah", "ikon": "salin", "warna": "peach"},
])


def galeri_banding(df: pd.DataFrame, salah: bool = False) -> None:
    sel = []
    for _, r in df.iterrows():
        sel.append(
            f'<figure{' class="salah"' if salah else ''}><img src="{gambar_uri(buka(r["file"]), 128)}" alt="Citra {html.escape(NAMA[r["label"]])}">'
            f'<figcaption><b>Asli: {html.escape(NAMA[r["label"]])}</b><br>'
            f'A: <span class="{"ok" if r["A"] == r["label"] else "no"}">{html.escape(NAMA[r["A"]])}</span><br>'
            f'B: <span class="{"ok" if r["B"] == r["label"] else "no"}">{html.escape(NAMA[r["B"]])}</span></figcaption></figure>'
        )
    st.html(f'<div class="ms-galeri">{"".join(sel)}</div>')


kiri, kanan = st.columns(2)
with kiri.container(border=True, height="stretch", key="kartu_skn_baik"):
    st.markdown("#### :material/check_circle: Jadi benar di skenario B")
    if len(diperbaiki):
        galeri_banding(diperbaiki)
    else:
        st.caption("Tidak ada citra yang diperbaiki di antara 200 contoh ini.")
with kanan.container(border=True, height="stretch", key="kartu_skn_buruk"):
    st.markdown("#### :material/cancel: Jadi salah di skenario B")
    if len(dirusak):
        galeri_banding(dirusak, salah=True)
    else:
        st.caption("Tidak ada citra yang jadi salah di antara 200 contoh ini.")

# ---------- kesimpulan ----------
st.space("small")
with st.container(border=True, key="kartu_skn_simpul"):
    st.markdown("#### :material/lightbulb: Kesimpulan")
    arah = "naik" if d_acc > 0 else ("turun" if d_acc < 0 else "tidak berubah")
    kalimat = (
        f"Mengubah {' dan '.join(diubah)} membuat akurasi test **{arah} {abs(d_acc) * 100:.2f} poin**".replace(".", ",")
        + f" ({persen(ma['Accuracy'])} → {persen(mb['Accuracy'])}), dan jumlah citra salah berubah dari **{sa}** menjadi **{sb}**."
    )
    if g_gap is not None:
        kalimat += f" Selisih train–val {'mengecil' if g_gap else 'membesar'}, artinya model {'lebih sedikit' if g_gap else 'lebih banyak'} menghafal data train."
    if mb["Waktu training (menit)"] > ma["Waktu training (menit)"] * 1.2:
        kalimat += f" Harganya: training {mb['Waktu training (menit)'] / ma['Waktu training (menit)']:.1f}× lebih lama".replace(".", ",") + "."
    elif mb["Waktu training (menit)"] < ma["Waktu training (menit)"] * 0.8:
        kalimat += " Bonusnya, training juga lebih cepat."
    if mb["Inferensi (ms/citra)"] > ma["Inferensi (ms/citra)"] * 1.5:
        kalimat += f" Waktu tebak per citra juga {mb['Inferensi (ms/citra)'] / ma['Inferensi (ms/citra)']:.1f}× lebih lama karena modelnya lebih besar.".replace(".", ",", 1)
    st.markdown(kalimat)
    st.caption("Kesimpulan ini dihitung dari data test lengkap (4.010 citra). Galeri di atas hanya memakai 200 contoh.")
