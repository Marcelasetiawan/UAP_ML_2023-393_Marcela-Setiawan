import streamlit as st

from utils.info import MODEL, MODEL_TERBAIK, evaluasi, metrik
from utils.tampilan import angka, hero, kartu_kelas, kartu_stat, kepala_halaman, maskot, menu_fitur, persen

data = evaluasi()["data"]
terbaik = metrik(MODEL_TERBAIK)

kepala_halaman("Beranda", "Gambaran umum dataset, model, dan performa tebak wilayah dari citra satelit", ("EuroSAT RGB", "10 kelas · 64×64 px"))
st.space("small")
hero(
    "Tebak jenis wilayah dari <mark>citra satelit</mark>: <mark>hutan</mark>, <mark>sungai</mark>, sampai <mark>permukiman</mark>",
    "Dari ketinggian ratusan kilometer, satelit memotret bumi kotak demi kotak. Dashboard ini menebak "
    "wilayah apa yang ada di tiap kotak, lengkap dengan Grad-CAM yang menunjukkan bagian citra yang diperhatikan model. "
    f"Empat model deep learning dilatih dan diuji dengan {angka(data['total_bersih'])} citra Sentinel-2.",
    [
        (angka(data["total_bersih"]), "citra satelit", "kuning"),
        (str(len(MODEL)), "model siap pakai", "pink"),
        (persen(terbaik["Accuracy"]), "akurasi test terbaik", "mint"),
        (f"{terbaik['F1 (macro)']:.4f}".replace(".", ","), "macro F1 terbaik", "ungu"),
    ],
)

st.space("small")
maskot(
    "<b>Halo, aku Si Terra!</b> 👋 Aku satelit kecil yang suka mengawasi bumi dari atas. "
    "Kasih aku satu potong foto satelit, nanti aku tebak itu hutan, sungai, atau permukiman. Mau coba yang mana dulu?"
)
st.space("small")
st.subheader("Mau coba apa?", icon=":material/rocket_launch:")
menu_fitur([
    {"key": "single", "emoji": "🔍", "judul": "Tebak satu citra", "sub": "Pilih atau unggah satu foto satelit, lihat tebakannya dan bagian yang diperhatikan model.",
     "halaman": "app_pages/single_test.py", "label": "Single test", "query": {"model": MODEL_TERBAIK}},
    {"key": "batch", "emoji": "🗂️", "judul": "Tebak banyak sekaligus", "sub": "Masukkan puluhan citra, lalu lihat berapa yang benar dan mana yang meleset.",
     "halaman": "app_pages/batch_test.py", "label": "Batch test", "query": {"model": MODEL_TERBAIK}},
    {"key": "waktu", "emoji": "🕰️", "judul": "Mesin Waktu Lahan", "sub": "Bandingkan foto dulu dan sekarang. Hutan mana yang berubah jadi pabrik?",
     "halaman": "app_pages/sebelum_sesudah.py", "label": "Coba sekarang"},
    {"key": "adu", "emoji": "🎮", "judul": "Adu tebak", "sub": "Kamu lawan model! Siapa yang lebih jeli menebak wilayah?",
     "halaman": "app_pages/tebak_wilayah.py", "label": "Main sekarang"},
])

st.space("small")
st.subheader("Angka-angka penting", icon=":material/insights:")
total = data["total_bersih"]
kartu_stat([
    {"judul": "Total citra", "nilai": angka(total), "sub": f"{data['dibuang_duplikat']} duplikat sudah dibuang",
     "ikon": "citra", "warna": "pink", "bar": 1.0},
    {"judul": "Data train", "nilai": angka(data["train"]), "sub": f"{persen(data['train'] / total, 1)} · bahan belajar model",
     "ikon": "lapis", "warna": "mint", "bar": data["train"] / total},
    {"judul": "Data validasi", "nilai": angka(data["val"]), "sub": f"{persen(data['val'] / total, 1)} · memilih epoch terbaik",
     "ikon": "target", "warna": "peach", "bar": data["val"] / total},
    {"judul": "Data test", "nilai": angka(data["test"]), "sub": f"{persen(data['test'] / total, 1)} · ujian akhir model",
     "ikon": "gembok", "warna": "ungu", "bar": data["test"] / total},
])

st.space("small")
st.subheader("Akurasi keempat model di data test", icon=":material/emoji_events:")
warna_model = ["kuning", "biru", "mint", "pink"]
kartu_stat([
    {
        "judul": info["judul"],
        "nilai": persen(metrik(kode)["Accuracy"]),
        "sub": f"F1 {metrik(kode)['F1 (macro)']:.4f}".replace(".", ",") + (" · terbaik" if kode == MODEL_TERBAIK else ""),
        "ikon": "piala" if kode == MODEL_TERBAIK else ("kilau" if info["arsitektur"] != "CNN" else "petak"),
        "warna": w,
        "bar": metrik(kode)["Accuracy"],
    }
    for (kode, info), w in zip(MODEL.items(), warna_model)
])
st.caption(f"Diuji pada {angka(data['test'])} citra yang tidak pernah dipakai saat training.")

st.space("small")
st.subheader("Sepuluh jenis wilayah yang bisa ditebak", icon=":material/map:")
kartu_kelas()

st.space("small")
st.subheader("Cara memakai dashboard", icon=":material/route:")
st.html(
    """
<div class="ms-langkah">
  <div><b>1</b><strong>Pilih menu</strong><span>Single test untuk satu citra, batch test untuk banyak citra sekaligus.</span></div>
  <div><b>2</b><strong>Pilih model</strong><span>Di halaman Single test atau Batch test, pilih EfficientNetB0 atau CNN, data asli atau augmentasi.</span></div>
  <div><b>3</b><strong>Masukkan citra</strong><span>Pakai contoh dari data test atau unggah citra satelit sendiri.</span></div>
  <div><b>4</b><strong>Lihat hasil</strong><span>Kelas tebakan, keyakinan, Grad-CAM, dan pendapat model lainnya.</span></div>
</div>
"""
)
st.space("small")
with st.container(horizontal=True, gap="small"):
    st.page_link("app_pages/single_test.py", label="Coba single test", icon=":material/image_search:", query_params={"model": MODEL_TERBAIK})
    st.page_link("app_pages/tebak_wilayah.py", label="Adu tebak dengan model", icon=":material/sports_esports:")
