"""Tampilan dashboard: CSS tema, sidebar, header halaman, kartu, dan grafik ECharts.

Gaya "Kebun Klasifikasi" (sama dengan dashboard Flask model tambahan Modul 6): sidebar tosca bertitik,
header koral berpolkadot, aksen mangga, kartu putih bergaris tinta tebal, latar krem bermotif kawung, judul Baloo 2.
"""

import base64
import html
import io
from datetime import date
from functools import lru_cache

import streamlit as st
from PIL import Image

from utils.info import EMOJI, KELAS, MODEL, MODEL_TERBAIK, NAMA, SRC, WARNA

ASET = SRC / "assets"

# Palet "Kebun Klasifikasi" (sama dengan dashboard Flask model tambahan Modul 6)
TINTA = "#1f3b4d"      # garis tepi, bayangan stiker, judul
LAUT = "#ff7b6b"       # header halaman (koral)
LAUT_TUA = "#2a9d8f"   # sidebar (tosca)
TOSCA_TUA = "#1e7468"  # judul kotak sambutan
DAUN = "#2a9d8f"       # tosca (grafik)
MATAHARI = "#ffc857"   # aksen mangga (sorotan, panduan, judul bagian sidebar)
KORAL = "#ff7b6b"      # tombol utama
KORAL_TUA = "#e85c4c"  # angka besar
KERTAS = "#fdf6e6"     # latar halaman (krem)
KRIM = "#ffffff"       # isian kartu (putih)
TOSKA = "#ece8ff"      # lavender muda (pilihan aktif)
REDUP = "#5f7482"      # teks keterangan
PINK = "#ffffff"       # kartu
MENU_ISI = "#e3f5f1"   # menu sidebar yang belum dipilih (mint pucat)
MENU_SUB = "#f1faf8"   # sub-menu pilihan model (mint lebih pucat)
MENU_SOROT = "#ffffff" # menu disorot mouse (putih)

# warna isian kecil (chip, ikon, langkah) dan warna aksennya (ikon, bar)
PASTEL = {
    "pink": ("#ffe1dc", "#e85c4c"),
    "mint": ("#d4f1ec", "#2a9d8f"),
    "peach": ("#ffe6cf", "#f0862e"),
    "ungu": ("#ece8ff", "#8f7bea"),
    "biru": ("#e2f3fc", "#3a9bd0"),
    "kuning": ("#ffefb3", "#d99a00"),
    "krem": (KRIM, TINTA),
}
URUTAN_PASTEL = ["pink", "mint", "peach", "ungu", "biru", "kuning"]

# warna tiap kartu (key container) di semua halaman
WARNA_KARTU = {
    # pengujian
    "kartu_pilih_model": "mint", "kartu_input": "biru", "kartu_krem_hasil": "kuning", "kartu_gradcam": "ungu", "kartu_pendapat": "mint",
    "kartu_batch": "biru", "kartu_batch_dist": "peach", "kartu_batch_cm": "krem", "kartu_krem_galeri": "krem",
    # adu tebak
    "kartu_soal": "biru", "kartu_krem_skor": "kuning",
    # model
    "kartu_cnn": "pink", "kartu_effnet": "ungu", "kartu_krem_training": "kuning",
    # performa
    "kartu_krem_tabel": "krem", "kartu_akurasi": "biru", "kartu_gap": "peach", "kartu_cm": "krem",
    "kartu_krem_tertukar": "pink", "kartu_f1": "mint", "kartu_krem_kurva": "krem",
    # augmentasi
    "kartu_jumlah": "biru", "kartu_krem_coba": "kuning", "kartu_pengaruh": "mint",
    # perbandingan skenario
    "kartu_skn_a": "pink", "kartu_skn_b": "ungu", "kartu_sebab": "kuning", "kartu_skn_kelas": "biru",
    "kartu_skn_tukar": "krem", "kartu_skn_baik": "mint", "kartu_skn_buruk": "pink", "kartu_skn_simpul": "kuning",
    # sebelum-sesudah
    "kartu_ss_input": "biru", "kartu_ss_sebelum": "pink", "kartu_ss_sesudah": "ungu", "kartu_ss_peta": "krem",
    "kartu_ss_transisi": "peach", "kartu_ss_grafik": "mint", "kartu_ss_simpul": "kuning",
    # dataset
    "kartu_krem_sumber": "peach", "kartu_sebaran": "biru", "kartu_proses": "mint",
    # beranda: kartu fitur
    "kartu_fitur_single": "pink", "kartu_fitur_batch": "biru", "kartu_fitur_waktu": "mint", "kartu_fitur_adu": "kuning",
}

# ikon garis sederhana (SVG) untuk kartu statistik
_IKON = {
    "citra": '<rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="9" cy="9" r="2"/><path d="m21 15-4-4L6 21"/>',
    "lapis": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "gembok": '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
    "piala": '<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/><path d="M10 14.7V17c0 .6-.5 1-1 1.2C7.9 18.8 7 20.2 7 22"/><path d="M14 14.7V17c0 .6.5 1 1 1.2 1.1.6 2 2 2 3.8"/><path d="M18 2H6v7a6 6 0 0 0 12 0z"/>',
    "kilau": '<path d="m12 3 2.4 6.6L21 12l-6.6 2.4L12 21l-2.4-6.6L3 12l6.6-2.4z"/>',
    "kotak": '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
    "petak": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18M3 15h18M9 3v18M15 3v18"/>',
    "salin": '<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M4 16a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2"/>',
}

_HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
_BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]

# isi "Cara memakai halaman ini" untuk tiap halaman (kunci = judul halaman)
PANDUAN = {
    "Beranda": [
        "Kartu warna-warni di bawah menunjukkan jumlah data dan akurasi tiap model.",
        "Mau langsung mencoba? Buka **Single test** di sidebar, lalu pilih modelnya di halaman itu.",
        "Bosan? Coba **Adu tebak** dan lawan modelnya.",
    ],
    "Single test": [
        "Pilih model di kotak **Pilih model** (bawaannya model terbaik).",
        "Ambil contoh dari data test (bisa diacak) atau unggah citra satelitmu sendiri.",
        "Tekan tombol **Tebak**. Hasilnya: kelas, keyakinan, Grad-CAM, dan pendapat keempat model.",
    ],
    "Batch test": [
        "Pilih model di kotak **Pilih model** (bawaannya model terbaik).",
        "Ambil sekumpulan contoh data test (acak atau per kelas), atau unggah banyak citra sekaligus.",
        "Lihat akurasi, confusion matrix, dan galeri. Hasil lengkap bisa diunduh sebagai CSV.",
    ],
    "Adu tebak": [
        "Lihat citranya, lalu pilih satu dari empat jawaban.",
        "Model lawan juga menebak. Yang benar dapat satu poin.",
        "Ganti lawan kapan saja lewat pilihan model di atas papan skor.",
    ],
    "Model yang dipakai": [
        "Dua kartu atas menjelaskan alur tiap arsitektur, dari citra masuk sampai keluar tebakan.",
        "Buka bagian tiap model untuk melihat ringkasan layer (`model.summary`).",
    ],
    "Performa model": [
        "Tabel paling atas membandingkan keempat model di data test.",
        "Pilih model untuk melihat confusion matrix, kelas yang sering tertukar, dan metrik per kelas.",
        "Kurva training di bawah menunjukkan apakah model overfitting atau tidak.",
    ],
    "Perbandingan skenario": [
        "Pilih **pasangan cepat**, atau pilih sendiri skenario A (sebelum) dan B (sesudah).",
        "**Sebab**: tabel kuning menunjukkan apa saja yang diubah dari A ke B.",
        "**Akibat**: kartu hijau berarti B lebih baik, pink berarti lebih buruk.",
        "Paling jelas kalau A dan B hanya beda satu hal, misalnya CNN asli vs CNN augmentasi.",
    ],
    "Mesin Waktu Lahan": [
        "Pilih sumber citra: **simulasi** (contoh ideal), **foto satelit asli**, atau **unggah sendiri** dua citra.",
        "Kedua citra dipotong jadi ubin 64×64, lalu tiap ubin ditebak kelasnya.",
        "**Peta perubahan** menandai ubin yang kelasnya berbeda. Tabel **Dari apa menjadi apa** merangkum dari apa menjadi apa.",
    ],
    "Original vs augmentasi": [
        "Angka di atas membandingkan jumlah data train sebelum dan sesudah augmentasi.",
        "Pilih citra lalu tekan **Augmentasi ulang** untuk melihat versi barunya.",
    ],
    "Dataset & proses": [
        "Kenali sumber data dan sebaran tiap kelas.",
        "Alur proses menunjukkan urutan pembersihan duplikat, pembagian data, lalu augmentasi.",
    ],
}


@lru_cache
def svg_uri(nama_file: str) -> str:
    """File SVG di folder assets sebagai data URI (untuk dipakai di HTML/CSS)."""
    return "data:image/svg+xml;base64," + base64.b64encode((ASET / nama_file).read_bytes()).decode()


@lru_cache
def png_uri(nama_file: str) -> str:
    return "data:image/png;base64," + base64.b64encode((ASET / nama_file).read_bytes()).decode()


@lru_cache
def ikon_uri(nama: str) -> str:
    """Ikon garis sebagai data URI SVG (st.html membuang SVG inline)."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{TINTA}" '
           f'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">{_IKON[nama]}</svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def persen(x: float, desimal: int = 2) -> str:
    """0.9818 -> '98,18%' (koma desimal ala Indonesia)."""
    return f"{x:.{desimal}%}".replace(".", ",")


def angka(x: int) -> str:
    """26731 -> '26.731'."""
    return f"{x:,}".replace(",", ".")


def tanggal_hari_ini() -> str:
    h = date.today()
    return f"{_HARI[h.weekday()]}, {h.day} {_BULAN[h.month - 1]} {h.year}"


def gambar_uri(g: Image.Image, ukuran: int = 160) -> str:
    """Citra PIL sebagai data URI PNG yang diperbesar (piksel tetap tajam)."""
    g = g.convert("RGB").resize((ukuran, ukuran), Image.NEAREST if g.size[0] <= 64 else Image.BICUBIC)
    buf = io.BytesIO()
    g.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _css_kartu() -> str:
    """Warna isian setiap kartu (container ber-key) dan kartu metrik bergiliran."""
    aturan = [f".st-key-{k} {{ background: {PASTEL[w][0]} !important; }}" for k, w in WARNA_KARTU.items()]
    for i, w in enumerate(URUTAN_PASTEL[:4]):
        aturan.append(
            f'[class*="st-key-metrik"] > div:nth-child(4n+{i + 1}) [data-testid="stMetric"] '
            f"{{ background: {PASTEL[w][0]}; }}"
        )
        aturan.append(f".ms-langkah > div:nth-child(4n+{i + 1}) {{ background: {PASTEL[w][0]}; }}")
        aturan.append(f".ms-langkah > div:nth-child(4n+{i + 1}) b {{ background: {PASTEL[w][1]}; color: #fff; }}")
    for i, w in enumerate(URUTAN_PASTEL):
        aturan.append(f".ms-info > div:nth-child(6n+{i + 1}), .ms-alur > .ms-alur-kotak:nth-child(12n+{2 * i + 1}) {{ background: {PASTEL[w][0]}; }}")
    return "\n".join(aturan)


def pasang_gaya() -> None:
    """CSS kustom: latar berpola, sidebar laut bertitik, kartu pastel bergaris tinta tebal."""
    titik = "radial-gradient(rgba(255, 255, 255, .09) 1.6px, transparent 1.7px)"
    polkadot = ("radial-gradient(rgba(255, 255, 255, .35) 2.5px, transparent 3px), "
                "radial-gradient(rgba(255, 200, 87, .55) 2.5px, transparent 3px)")
    polkadot_besar = ("radial-gradient(rgba(255, 255, 255, .28) 3px, transparent 3.5px), "
                      "radial-gradient(rgba(255, 255, 255, .28) 3px, transparent 3.5px)")
    st.html(
        f"""
<style>
/* ---------- latar: krem berpola titik, plus, dan bintang ---------- */
[data-testid="stAppViewContainer"] {{
    background-color: {KERTAS};
    background-image: url("{svg_uri('pola_latar.svg')}");
    background-size: 180px 180px;
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMain"] h3 {{ color: {TINTA}; }}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {{
    background-color: {LAUT_TUA};
    background-image: radial-gradient(circle at 10px 10px, rgba(255, 255, 255, .09) 5px, transparent 5.5px);
    background-size: 22px 22px;
    border-right: 3px solid {TINTA};
}}
[data-testid="stSidebar"] > div {{ background: transparent; }}
[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarHeader"] button {{
    background: {KRIM}; border: 2.5px solid {TINTA}; border-radius: .7rem; box-shadow: 2px 2px 0 {TINTA};
}}
[data-testid="stSidebarCollapseButton"] button span, [data-testid="stSidebarHeader"] button span {{ color: {TINTA}; }}

.ms-brand {{
    display: flex; align-items: center; gap: .8rem;
    padding: .2rem 0 1rem; margin-bottom: .3rem;
    border-bottom: 2px dashed rgba(255, 255, 255, .45);
}}
.ms-brand img {{ width: 58px; height: 58px; flex-shrink: 0; }}
.ms-brand-nama {{ font-family: "Baloo 2", sans-serif; font-size: 1.4rem; font-weight: 700; line-height: 1.1; color: #fff; }}
.ms-brand-sub {{ font-size: .86rem; color: {MATAHARI}; margin-top: .15rem; }}

[class*="st-key-seksi_"] {{ margin-top: .55rem; }}
[class*="st-key-seksi_"] button {{ width: 100%; justify-content: flex-start; padding: .2rem .3rem; min-height: 0; }}
[class*="st-key-seksi_"] button p {{ font-family: "Baloo 2", sans-serif; font-size: .8rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: {MATAHARI}; }}
[class*="st-key-seksi_"] button span {{ color: {MATAHARI}; }}

/* menu belum dipilih: mint pucat | disorot: putih + terangkat | aktif: koral, teks putih */
[class*="st-key-nav_"] {{ margin-bottom: .35rem; }}
[class*="st-key-nav_"] a, [class*="st-key-nav_induk"] button {{
    padding: .55rem .85rem; border-radius: .9rem;
    background: {MENU_ISI} !important;
    border: 2px solid rgba(31, 59, 77, .18); box-shadow: 0 2px 0 rgba(31, 59, 77, .18);
    transition: background .15s, transform .1s, box-shadow .1s;
}}
[class*="st-key-nav_"] a p, [class*="st-key-nav_"] a span {{ font-size: 1rem; font-weight: 600; color: {TINTA}; }}
[class*="st-key-nav_"] a:hover, [class*="st-key-nav_induk"] button:hover {{
    background: {MENU_SOROT} !important; border-color: rgba(31, 59, 77, .35);
    transform: translateY(-1px); box-shadow: 0 3px 0 rgba(31, 59, 77, .25);
}}
[class*="st-key-nav_aktif"] a, [class*="st-key-nav_sub_aktif"] a {{
    background: {LAUT} !important; border: 2px solid {TINTA}; box-shadow: 4px 4px 0 {TINTA};
}}
[class*="st-key-nav_aktif"] a:hover, [class*="st-key-nav_sub_aktif"] a:hover {{
    background: {LAUT} !important; border-color: {TINTA}; transform: none; box-shadow: 4px 4px 0 {TINTA};
}}
[class*="st-key-nav_aktif"] a p, [class*="st-key-nav_aktif"] a span,
[class*="st-key-nav_sub_aktif"] a p, [class*="st-key-nav_sub_aktif"] a span {{ color: #fff; font-weight: 700; }}

[class*="st-key-nav_induk"] button {{ min-height: 0; width: 100%; }}
[class*="st-key-nav_induk"] button > div {{ width: 100%; justify-content: flex-start; }}
[class*="st-key-nav_induk"] button > div > span:first-child {{ flex: 1; text-align: left; justify-content: flex-start; }}
[class*="st-key-nav_induk"] button > div > span:first-child > [data-testid="stIconMaterial"] {{ margin-left: auto; }}
[class*="st-key-nav_induk"] button p {{ font-size: 1rem; font-weight: 600; color: {TINTA}; text-align: left; }}
[class*="st-key-nav_induk"] button span {{ color: {TINTA}; }}
[class*="st-key-nav_induk_aktif"] button {{ background: {LAUT} !important; border: 2px solid {TINTA}; box-shadow: 4px 4px 0 {TINTA}; }}
[class*="st-key-nav_induk_aktif"] button:hover {{ background: {LAUT} !important; transform: none; box-shadow: 4px 4px 0 {TINTA}; }}
[class*="st-key-nav_induk_aktif"] button p, [class*="st-key-nav_induk_aktif"] button span {{ font-weight: 700; color: #fff; }}

[class*="st-key-nav_sub_"] {{
    width: calc(100% - 1.4rem); margin-left: 1.4rem; padding-left: .55rem;
    border-left: 2px dashed rgba(255, 255, 255, .55);
}}
[class*="st-key-nav_sub_"] a {{ padding: .38rem .7rem; background: {MENU_SUB} !important; }}
[class*="st-key-nav_sub_"] a:hover {{ background: {MENU_SOROT} !important; }}
[class*="st-key-nav_sub_aktif"] a, [class*="st-key-nav_sub_aktif"] a:hover {{ background: {LAUT} !important; }}
[class*="st-key-nav_sub_"] a p, [class*="st-key-nav_sub_"] a span {{ font-size: .92rem; }}
[class*="st-key-nav_sub_aktif"] {{ border-left-color: {MATAHARI}; }}

.ms-side-kartu {{
    margin-top: .6rem; padding: .9rem 1.05rem; border-radius: 1.1rem;
    background: rgba(255, 255, 255, .14); border: 2px dashed rgba(255, 255, 255, .55);
}}
.ms-side-kartu span {{ display: block; font-size: .82rem; color: rgba(255, 255, 255, .85); }}
.ms-side-kartu strong {{ display: block; margin: .3rem 0 .1rem; font-family: "Baloo 2", sans-serif; font-size: 1.25rem; line-height: 1.15; color: {MATAHARI}; }}
.ms-side-kartu em {{ font-style: normal; font-size: .82rem; color: rgba(255, 255, 255, .85); }}

/* ---------- header halaman: pita bertitik + stiker bertape ---------- */
.ms-kepala {{
    display: flex; align-items: center; justify-content: space-between; gap: 1.2rem;
    padding: 1.1rem 1.6rem; border-radius: 1.3rem; color: #fff;
    background-color: {LAUT}; background-image: {polkadot}; background-size: 28px 28px; background-position: 0 0, 14px 14px;
    border: 3px solid {TINTA}; box-shadow: 6px 6px 0 {TINTA};
}}
.ms-kepala h1 {{ margin: 0; padding: 0; font-family: "Baloo 2", sans-serif; font-size: 2rem; font-weight: 700; line-height: 1.1; color: #fff; text-shadow: 2.5px 2.5px 0 {TINTA}; }}
.ms-kepala p {{ margin: .15rem 0 0; font-size: .97rem; font-weight: 700; color: #fff; }}
.ms-kepala-chip {{
    display: inline-block; margin-top: .55rem; padding: .12rem .7rem; border-radius: 99px;
    font-size: .8rem; font-weight: 700; color: {TINTA};
    background: {PASTEL['pink'][0]}; border: 2px solid {TINTA};
}}
.ms-kepala-chip + .ms-kepala-chip {{ margin-left: .35rem; background: {PASTEL['mint'][0]}; }}
.ms-stiker {{
    position: relative; flex-shrink: 0; text-align: center;
    padding: .45rem 1.2rem; border-radius: 999px;
    background: {MATAHARI}; color: {TINTA};
    border: 3px solid {TINTA}; box-shadow: 3px 3px 0 {TINTA};
    transform: rotate(3deg);
}}
.ms-stiker strong {{ display: block; font-family: "Baloo 2", sans-serif; font-size: 1rem; font-weight: 600; }}
.ms-stiker span {{ font-size: .88rem; }}
@media (max-width: 760px) {{ .ms-kepala {{ flex-direction: column; align-items: flex-start; }} }}

/* ---------- "cara memakai halaman ini" ---------- */
[data-testid="stMain"] .st-key-panduan [data-testid="stExpander"] details {{
    background: {MATAHARI} !important; border: 3px solid {TINTA}; border-radius: 1.1rem; box-shadow: 4px 4px 0 {TINTA};
}}
[data-testid="stMain"] .st-key-panduan [data-testid="stExpander"] summary p {{ font-weight: 700; color: {TINTA}; }}
[data-testid="stMain"] .st-key-panduan [data-testid="stExpander"] summary span {{ color: {TINTA}; }}

/* ---------- hero beranda ---------- */
.ms-hero {{
    display: flex; align-items: center; justify-content: space-between; gap: 1.5rem;
    padding: 2rem 2.3rem; border-radius: 1.6rem;
    background: {PASTEL['kuning'][0]};
    border: 3px solid {TINTA}; box-shadow: 7px 7px 0 {TINTA};
}}
.ms-hero-teks {{ max-width: 44rem; }}
.ms-hero h1 {{ margin: 0 0 .7rem; padding: 0; font-family: "Baloo 2", sans-serif; font-size: 2.4rem; font-weight: 700; line-height: 1.15; color: {TOSCA_TUA}; }}
.ms-hero mark {{ background: none; color: {KORAL_TUA}; padding: 0; }}
.ms-hero p {{ margin: 0; font-size: 1.02rem; line-height: 1.65; color: {TINTA}; }}
.ms-hero img {{ width: 380px; max-width: 40%; flex-shrink: 0; }}
.ms-hero-chip {{ display: flex; flex-wrap: wrap; gap: .8rem; margin-top: 1.3rem; }}
.ms-hero-chip div {{ min-width: 140px; padding: .6rem .95rem; border-radius: 1rem; border: 2.5px solid {TINTA}; box-shadow: 3px 3px 0 {TINTA}; }}
.ms-hero-chip b {{ display: block; font-family: "Baloo 2", sans-serif; font-size: 1.6rem; font-weight: 800; line-height: 1.1; }}
.ms-hero-chip span {{ font-size: .86rem; font-weight: 600; color: {REDUP}; }}
@media (max-width: 860px) {{
    .ms-hero {{ flex-direction: column; align-items: flex-start; padding: 1.4rem; }}
    .ms-hero img {{ max-width: 100%; align-self: center; }}
    .ms-hero h1 {{ font-size: 1.85rem; }}
}}

/* ---------- kartu statistik warna-warni ---------- */
.ms-stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 1.1rem; }}
.ms-stat {{
    padding: 1.1rem 1.3rem 1.2rem; border-radius: 1.3rem;
    background: var(--isi); border: 3px solid {TINTA}; box-shadow: 6px 6px 0 {TINTA};
    transition: transform .12s, box-shadow .12s;
}}
.ms-stat:hover {{ transform: translate(-2px, -2px); box-shadow: 7px 7px 0 {TINTA}; }}
.ms-stat-atas {{ display: flex; align-items: center; justify-content: space-between; gap: .5rem; }}
.ms-stat-atas span {{ font-size: 1.02rem; font-weight: 700; color: {TINTA}; }}
.ms-stat-atas i {{
    display: grid; place-items: center; width: 44px; height: 44px; flex-shrink: 0; border-radius: 50%;
    background: color-mix(in srgb, var(--aksen) 30%, white); border: 2.5px solid {TINTA};
}}
.ms-stat-atas img {{ width: 22px; height: 22px; }}
.ms-stat b {{ display: block; margin-top: .5rem; font-family: "Baloo 2", sans-serif; font-size: 2.3rem; font-weight: 800; line-height: 1.1; color: {KORAL_TUA}; }}
.ms-stat small {{ display: block; font-size: .9rem; color: {REDUP}; }}
.ms-stat-bar {{ height: 13px; margin-top: 1rem; border-radius: 99px; background: {KRIM}; border: 2px solid {TINTA}; overflow: hidden; }}
.ms-stat-bar span {{ display: block; height: 100%; background: var(--aksen); }}

/* ---------- kartu stiker (container ber-key "kartu...", form, metrik) ---------- */
[class*="st-key-kartu"], [data-testid="stForm"], [class*="st-key-metrik"] [data-testid="stMetric"] {{
    background: {PINK};
    border: 3px solid {TINTA} !important;
    border-radius: 1.3rem !important;
    box-shadow: 5px 5px 0 {TINTA};
}}
{_css_kartu()}
[class*="st-key-kartu"] h4 {{ color: {TINTA}; }}
[data-testid="stMetricLabel"] p {{ font-size: .92rem; font-weight: 700; color: {TINTA}; }}
[data-testid="stMetricValue"] {{ font-family: "Baloo 2", sans-serif; color: {TINTA}; }}

/* ---------- tombol ---------- */
[data-testid="stMain"] [data-testid="stBaseButton-primary"] {{
    background: {KORAL}; color: #fff;
    border: 2.5px solid {TINTA}; box-shadow: 3px 3px 0 {TINTA};
    font-family: "Baloo 2", sans-serif; font-weight: 600; font-size: 1.02rem;
    transition: transform .08s, box-shadow .08s;
}}
[data-testid="stMain"] [data-testid="stBaseButton-primary"] p {{ color: #fff; }}
[data-testid="stMain"] [data-testid="stBaseButton-secondary"] {{
    background: {KRIM}; color: {TINTA};
    border: 2px solid {TINTA}; box-shadow: 2px 2px 0 {TINTA};
    transition: transform .08s, box-shadow .08s;
}}
[data-testid="stMain"] [data-testid="stBaseButton-primary"]:hover {{ background: #e2668e; border-color: {TINTA}; transform: translate(-1px, -1px); box-shadow: 4px 4px 0 {TINTA}; }}
[data-testid="stMain"] [data-testid="stBaseButton-secondary"]:hover {{ background: {TOSKA}; color: {TINTA}; border-color: {TINTA}; transform: translate(-1px, -1px); box-shadow: 3px 3px 0 {TINTA}; }}
[data-testid="stMain"] [data-testid="stBaseButton-primary"]:active,
[data-testid="stMain"] [data-testid="stBaseButton-secondary"]:active {{ transform: translate(2px, 2px); box-shadow: 0 0 0 {TINTA}; }}
[data-testid="stMain"] button:disabled {{ opacity: .5; box-shadow: none; transform: none; }}

[data-testid="stMain"] [data-testid="stPageLink"] a {{
    background: {MATAHARI}; border: 2.5px solid {TINTA}; border-radius: .9rem; box-shadow: 3px 3px 0 {TINTA}; padding: .35rem .9rem;
}}
[data-testid="stMain"] [data-testid="stPageLink"] a:hover {{ background: #d3f1e4; transform: translate(-1px, -1px); }}
[data-testid="stMain"] [data-testid="stPageLink"] a p, [data-testid="stMain"] [data-testid="stPageLink"] a span {{ color: {TINTA}; font-weight: 700; }}

[data-testid="stMain"] button[data-variant="segmented_control"],
[data-testid="stMain"] button[data-variant="pills"] {{ border: 2px solid {TINTA} !important; color: {TINTA}; background: {KRIM}; }}
[data-testid="stMain"] button[data-variant="segmented_control"][data-selected="true"],
[data-testid="stMain"] button[data-variant="pills"][data-selected="true"] {{ background: {TOSKA}; color: {TINTA}; font-weight: 600; }}
[data-testid="stMain"] button[data-variant="segmented_control"]:hover,
[data-testid="stMain"] button[data-variant="pills"]:hover {{ background: {TOSKA}; color: {TINTA}; }}
[data-testid="stMain"] button[data-variant] p, [data-testid="stMain"] button[data-variant] span {{ color: {TINTA}; }}

[data-testid="stMain"] [data-testid="stSelectbox"] [role="group"],
[data-testid="stMain"] [data-testid="stNumberInput"] div:has(> input) {{ border: 2px solid {TINTA} !important; border-radius: .85rem !important; background: {KRIM}; }}
[data-testid="stMain"] [data-testid="stExpander"] details {{ border: 2.5px solid {TINTA}; border-radius: 1rem; background: {KRIM}; }}
[data-testid="stMain"] [data-testid="stAlert"] > div {{ border: 2px dashed {TINTA}; border-radius: 1rem; }}
[data-testid="stMain"] [data-testid="stFileUploaderDropzone"] {{ border: 2.5px dashed {TINTA}; border-radius: 1rem; background: {KRIM}; }}
[data-testid="stMain"] [data-testid="stImage"] img {{ border: 3px solid {TINTA}; border-radius: .9rem; image-rendering: pixelated; box-shadow: 3px 3px 0 {TINTA}; }}
[data-testid="stMain"] [data-testid="stDataFrame"] {{ border: 2px solid {TINTA}; border-radius: .8rem; overflow: hidden; }}

/* ---------- hasil prediksi ---------- */
.ms-hasil {{ display: flex; align-items: center; gap: 1rem; }}
.ms-hasil img {{ width: 70px; height: 70px; border-radius: 16px; flex-shrink: 0; border: 3px solid; box-shadow: 3px 3px 0 {TINTA}; }}
.ms-hasil-label {{ font-size: .78rem; font-weight: 700; letter-spacing: .07em; text-transform: uppercase; color: {REDUP}; }}
.ms-hasil-kelas {{ font-family: "Baloo 2", sans-serif; font-size: 1.85rem; font-weight: 700; line-height: 1.1; color: {TINTA}; }}
.ms-hasil-sub {{ font-size: .92rem; color: {REDUP}; }}
.ms-bar {{ height: 16px; border-radius: 99px; background: {KRIM}; border: 2px solid {TINTA}; overflow: hidden; margin-top: .85rem; }}
.ms-bar span {{ display: block; height: 100%; border-right: 2px solid {TINTA}; }}

/* ---------- kartu 10 kelas (beranda & dataset) ---------- */
.ms-kelas {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 1rem; }}
.ms-kelas figure {{
    margin: 0; padding: .6rem; border-radius: 1.1rem;
    background: color-mix(in srgb, var(--w) 22%, white); border: 3px solid {TINTA}; box-shadow: 4px 4px 0 {TINTA};
    transition: transform .12s;
}}
.ms-kelas figure:nth-child(odd) {{ transform: rotate(-.8deg); }}
.ms-kelas figure:nth-child(even) {{ transform: rotate(.8deg); }}
.ms-kelas figure:hover {{ transform: rotate(0) translateY(-3px); }}
.ms-kelas img {{ width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: .75rem; border: 2.5px solid {TINTA}; image-rendering: pixelated; }}
.ms-kelas figcaption {{ padding: .45rem .15rem 0; font-size: .82rem; line-height: 1.4; color: {REDUP}; }}
.ms-kelas b {{ display: flex; align-items: center; gap: .4rem; font-family: "Baloo 2", sans-serif; font-size: 1.05rem; color: {TINTA}; }}
.ms-kelas i {{ width: 12px; height: 12px; border-radius: 50%; border: 2px solid {TINTA}; flex-shrink: 0; }}
.ms-kelas small {{ display: block; font-size: .74rem; color: {REDUP}; font-style: italic; }}

/* ---------- galeri hasil banyak citra ---------- */
.ms-galeri {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(128px, 1fr)); gap: .8rem; }}
.ms-galeri figure {{ margin: 0; padding: .45rem; border-radius: .9rem; background: {PASTEL['mint'][0]}; border: 2.5px solid {TINTA}; box-shadow: 3px 3px 0 {TINTA}; }}
.ms-galeri figure.salah {{ background: {PASTEL['pink'][0]}; }}
.ms-galeri img {{ width: 100%; aspect-ratio: 1; border-radius: .6rem; border: 2px solid {TINTA}; image-rendering: pixelated; }}
.ms-galeri figcaption {{ padding: .35rem .15rem 0; font-size: .8rem; line-height: 1.35; color: {TINTA}; }}
.ms-galeri .ok {{ color: #2e7a4f; font-weight: 700; }}
.ms-galeri .no {{ color: #c2504a; font-weight: 700; }}

/* ---------- daftar spesifikasi & alur ---------- */
.ms-info {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: .7rem; }}
.ms-info div {{ padding: .75rem .95rem; border-radius: 1rem; background: {KRIM}; border: 2.5px solid {TINTA}; box-shadow: 3px 3px 0 {TINTA}; }}
.ms-info span {{ display: block; font-size: .74rem; font-weight: 700; letter-spacing: .05em; text-transform: uppercase; color: {REDUP}; }}
.ms-info strong {{ display: block; margin-top: .15rem; font-size: .97rem; color: {TINTA}; overflow-wrap: anywhere; }}

.ms-alur {{ display: flex; flex-wrap: wrap; align-items: stretch; gap: .5rem; }}
.ms-alur-kotak {{ flex: 1 1 140px; padding: .75rem .85rem; border-radius: 1rem; background: {KRIM}; border: 2.5px solid {TINTA}; box-shadow: 3px 3px 0 {TINTA}; }}
.ms-alur-kotak span {{ display: inline-block; padding: 0 .5rem; border-radius: 99px; background: {KRIM}; border: 2px solid {TINTA}; font-size: .7rem; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; color: {TINTA}; }}
.ms-alur-kotak strong {{ display: block; margin-top: .3rem; font-size: .9rem; line-height: 1.35; color: {TINTA}; }}
.ms-alur-panah {{ align-self: center; font-size: 1.4rem; font-weight: 700; color: {TINTA}; }}

/* ---------- maskot satelit + balon kata ---------- */
.ms-maskot {{ display: flex; align-items: center; gap: .9rem; }}
.ms-maskot img {{ width: 72px; height: 72px; flex-shrink: 0; animation: ms-goyang 3.2s ease-in-out infinite; }}
.ms-gelembung {{
    position: relative; flex: 1; padding: .8rem 1.1rem; border-radius: 1.2rem;
    background: {KRIM}; border: 3px solid {TINTA}; box-shadow: 4px 4px 0 {TINTA};
    font-size: .98rem; line-height: 1.5; color: {TINTA};
}}
.ms-gelembung::before {{
    content: ""; position: absolute; left: -13px; top: 50%; width: 18px; height: 18px; margin-top: -9px;
    background: {KRIM}; border-left: 3px solid {TINTA}; border-bottom: 3px solid {TINTA}; transform: rotate(45deg);
}}
.ms-gelembung b {{ font-family: "Baloo 2", sans-serif; font-size: 1.12rem; color: {KORAL_TUA}; }}
@keyframes ms-goyang {{ 0%, 100% {{ transform: rotate(-7deg) translateY(0); }} 50% {{ transform: rotate(7deg) translateY(-5px); }} }}

/* ---------- kartu fitur beranda ---------- */
.ms-fitur-ikon {{
    display: grid; place-items: center; width: 58px; height: 58px; border-radius: 50%;
    font-size: 1.9rem; background: {KRIM}; border: 3px solid {TINTA}; box-shadow: 3px 3px 0 {TINTA};
    transition: transform .2s;
}}
[class*="st-key-kartu_fitur"]:hover .ms-fitur-ikon {{ transform: rotate(-10deg) scale(1.08); }}
.ms-fitur-judul {{ margin-top: .6rem; font-family: "Baloo 2", sans-serif; font-size: 1.3rem; font-weight: 700; line-height: 1.15; color: {TINTA}; }}
.ms-fitur-sub {{ margin-top: .25rem; font-size: .9rem; line-height: 1.45; color: {REDUP}; }}
[class*="st-key-kartu_fitur"] {{ transition: transform .12s, box-shadow .12s; }}
[class*="st-key-kartu_fitur"]:hover {{ transform: translate(-2px, -2px); box-shadow: 7px 7px 0 {TINTA}; }}

/* ---------- reaksi hasil tebakan ---------- */
.ms-reaksi {{
    display: inline-block; margin-top: .7rem; padding: .3rem .85rem; border-radius: 99px;
    font-weight: 700; font-size: .92rem; color: {TINTA}; border: 2.5px solid {TINTA}; box-shadow: 2px 2px 0 {TINTA};
    animation: ms-muncul .35s ease-out;
}}
.ms-hasil-emoji {{ font-size: 1.6rem; margin-right: .3rem; }}

@media (prefers-reduced-motion: reduce) {{
    .ms-maskot img, .ms-spanduk, .ms-reaksi {{ animation: none; }}
}}

/* ---------- layar HP ---------- */
@media (max-width: 640px) {{
    .ms-alur {{ flex-direction: column; }}
    .ms-alur-kotak {{ flex: 0 0 auto; }}
    .ms-alur-panah {{ transform: rotate(90deg); line-height: 1; }}
    .ms-kepala {{ padding: 1rem 1.1rem; gap: .7rem; box-shadow: 4px 4px 0 {TINTA}; }}
    .ms-kepala h1 {{ font-size: 1.6rem; }}
    .ms-kepala p {{ font-size: .9rem; }}
    .ms-stiker {{ padding: .25rem .9rem; transform: rotate(2deg); }}
    .ms-stiker strong {{ display: inline; font-size: .85rem; }}
    .ms-stiker span {{ font-size: .76rem; margin-left: .35rem; }}
    .ms-hero {{ padding: 1.2rem; box-shadow: 5px 5px 0 {TINTA}; }}
    .ms-hero h1 {{ font-size: 1.6rem; }}
    .ms-hero img {{ width: 210px; }}
    .ms-hero-chip div {{ min-width: 0; flex: 1 1 40%; }}
    .ms-stat b {{ font-size: 1.9rem; }}
    .ms-maskot img {{ width: 56px; height: 56px; }}
    .ms-gelembung {{ font-size: .92rem; }}
    .ms-kelas {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .75rem; }}
    .ms-hasil-kelas {{ font-size: 1.5rem; }}
}}

/* ---------- langkah (beranda) ---------- */
.ms-langkah {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1.1rem; }}
.ms-langkah div {{ padding: 1rem 1.1rem; border-radius: 1.2rem; background: {KRIM} !important; border: 2.5px dashed {LAUT_TUA}; }}
.ms-langkah b {{
    display: inline-grid; place-items: center; width: 34px; height: 34px; margin-bottom: .45rem;
    border-radius: 50%; font-family: "Baloo 2", sans-serif; font-size: 1.05rem;
    color: {TINTA}; background: {MATAHARI}; border: 2.5px solid {TINTA};
}}
.ms-langkah strong {{ display: block; font-family: "Baloo 2", sans-serif; font-size: 1.12rem; color: {TINTA}; }}
.ms-langkah span {{ font-size: .88rem; color: {REDUP}; }}

/* ---------- permainan tebak wilayah ---------- */
.ms-skor {{ display: flex; gap: .7rem; }}
.ms-skor div {{ flex: 1; text-align: center; padding: .55rem .4rem; border-radius: 1rem; background: {KRIM}; border: 2.5px solid {TINTA}; box-shadow: 3px 3px 0 {TINTA}; }}
.ms-skor div:first-child {{ background: {PASTEL['pink'][0]}; }}
.ms-skor div:nth-child(2) {{ background: {PASTEL['ungu'][0]}; }}
.ms-skor div:last-child {{ background: {PASTEL['mint'][0]}; }}
.ms-skor span {{ display: block; font-size: .8rem; font-weight: 700; color: {TINTA}; }}
.ms-skor b {{ display: block; font-family: "Baloo 2", sans-serif; font-size: 2rem; line-height: 1.1; color: {TINTA}; }}
.ms-spanduk {{
    text-align: center; padding: .55rem 1rem; margin-bottom: .8rem; border-radius: 1rem;
    font-family: "Baloo 2", sans-serif; font-size: 1.4rem; font-weight: 700; color: {TINTA};
    border: 3px solid {TINTA}; box-shadow: 4px 4px 0 {TINTA}; transform: rotate(-1deg);
    animation: ms-muncul .35s ease-out;
}}
.ms-spanduk.menang {{ background: {PASTEL['mint'][0]}; }}
.ms-spanduk.kalah {{ background: {PASTEL['pink'][0]}; }}
.ms-spanduk.seri {{ background: {MATAHARI}; }}
@keyframes ms-muncul {{ from {{ transform: scale(.75) rotate(-5deg); opacity: 0; }} to {{ transform: scale(1) rotate(-1deg); opacity: 1; }} }}
.ms-jawaban {{ display: grid; gap: .5rem; }}
.ms-jawaban div {{ display: grid; grid-template-columns: 1fr auto; align-items: center; padding: .5rem .85rem; border-radius: .95rem; background: {KRIM}; border: 2px solid {TINTA}; }}
.ms-jawaban div.asli {{ background: {PASTEL['mint'][0]}; }}
.ms-jawaban span {{ grid-column: 1; font-size: .76rem; font-weight: 700; color: {REDUP}; }}
.ms-jawaban b {{ grid-column: 1; font-family: "Baloo 2", sans-serif; font-size: 1.1rem; color: {TINTA}; }}
.ms-jawaban em {{ grid-column: 2; grid-row: 1 / 3; font-style: normal; font-weight: 700; font-size: .95rem; }}
.ms-jawaban em.ok {{ color: #2e7a4f; }}
.ms-jawaban em.no {{ color: #c2504a; }}

.ms-legenda {{ display: flex; align-items: center; gap: .5rem; font-size: .8rem; color: {REDUP}; }}
.ms-legenda i {{ flex: 1; height: 12px; border-radius: 99px; border: 2px solid {TINTA};
    background: linear-gradient(90deg, #1e2d6e, #2f7f8f, #5fae7f, #f4c95d, #d64541); }}
</style>
"""
    )


# ---------- sidebar ----------
def sidebar_brand() -> None:
    st.html(
        f"""
<div class="ms-brand">
  <img src="{svg_uri('logo.svg')}" alt="Logo TerraWatch">
  <div>
    <div class="ms-brand-nama">TerraWatch</div>
    <div class="ms-brand-sub">Mengawasi bumi dari citra EuroSAT</div>
  </div>
</div>
"""
    )


def model_aktif() -> str:
    """Model yang dipilih dari sub-menu sidebar (query ?model=...). Disimpan juga di session_state."""
    kode = st.query_params.get("model")
    if kode not in MODEL:
        kode = st.session_state.get("_model_aktif", MODEL_TERBAIK)
    st.session_state["_model_aktif"] = kode
    st.query_params["model"] = kode  # supaya rerun (tekan tombol) tetap di model yang sama
    return kode


def pilih_model(key: str) -> str:
    """Kotak pilihan model di dalam halaman. Pilihan terakhir diingat saat pindah halaman."""
    kode_url = st.query_params.get("model")  # dari tombol "Coba single test" di beranda
    if kode_url in MODEL:
        st.session_state["_model_aktif"] = kode_url
        del st.query_params["model"]
    daftar = list(MODEL)
    awal = st.session_state.get("_model_aktif", MODEL_TERBAIK)
    with st.container(key="kartu_pilih_model", border=True):
        kode = st.selectbox(
            "Pilih model",
            daftar,
            index=daftar.index(awal),
            format_func=lambda k: MODEL[k]["judul"] + (" (terbaik)" if k == MODEL_TERBAIK else ""),
            key=key,
            on_change=lambda: st.session_state.update(_model_aktif=st.session_state[key]),
        )
    st.session_state["_model_aktif"] = kode
    return kode


def sidebar_menu(menu: dict, halaman_aktif) -> None:
    """Menu sidebar per bagian. Judul bagian bisa diklik untuk membuka/menutup isinya."""
    for bagian, daftar in menu.items():
        kunci = "buka_" + bagian.lower().replace(" ", "_")
        st.session_state.setdefault(kunci, True)
        terbuka = st.session_state[kunci]
        st.button(
            bagian,
            key=f"seksi_{kunci}",
            type="tertiary",
            icon=":material/expand_less:" if terbuka else ":material/expand_more:",
            icon_position="right",
            help="Tutup bagian ini" if terbuka else "Buka bagian ini",
            on_click=lambda k=kunci: st.session_state.update({k: not st.session_state[k]}),
        )
        if not terbuka:  # bagian ditutup: semua menu di dalamnya disembunyikan
            continue
        for item in daftar:
            pg, sub = item if isinstance(item, tuple) else (item, None)
            nama = pg.url_path or "beranda"
            aktif = pg.url_path == halaman_aktif.url_path
            if sub is None:
                with st.container(key=f"nav_aktif_{nama}" if aktif else f"nav_{nama}"):
                    st.page_link(pg, width="stretch")
                continue
            # menu induk (Single test / Batch test) dengan sub-menu pilihan model
            kunci_sub = f"buka_sub_{nama}"
            if kunci_sub not in st.session_state or (aktif and not st.session_state.get(f"_pernah_{nama}")):
                st.session_state[kunci_sub] = aktif
            if aktif:
                st.session_state[f"_pernah_{nama}"] = True
            sub_terbuka = st.session_state[kunci_sub]
            with st.container(key=f"nav_induk_aktif_{nama}" if aktif else f"nav_induk_{nama}"):
                st.button(
                    f"{pg.icon} {pg.title}",
                    key=f"toggle_{nama}",
                    type="tertiary",
                    icon=":material/expand_more:" if sub_terbuka else ":material/chevron_right:",
                    icon_position="right",
                    width="stretch",
                    on_click=lambda k=kunci_sub: st.session_state.update({k: not st.session_state[k]}),
                )
            if not sub_terbuka:
                continue
            kode_aktif = model_aktif() if aktif else None
            for kode, label, ikon in sub:
                with st.container(key=f"nav_sub_aktif_{nama}_{kode}" if kode == kode_aktif else f"nav_sub_{nama}_{kode}"):
                    st.page_link(pg, label=label, icon=ikon, width="stretch", query_params={"model": kode})


def sidebar_kartu(judul: str, nilai: str, sub: str) -> None:
    st.html(
        f'<div class="ms-side-kartu"><span>{html.escape(judul)}</span>'
        f"<strong>{html.escape(nilai)}</strong><em>{html.escape(sub)}</em></div>"
    )


# ---------- kepala, hero, kartu statistik ----------
def kepala_halaman(judul: str, sub: str, perangko: tuple[str, str] = ("EuroSAT RGB", "10 kelas · 64×64 px")) -> None:
    """Header halaman: judul di pita bertitik, stiker Informatika UMM + tanggal, lalu panduan singkat."""
    chip = "".join(f'<span class="ms-kepala-chip">{html.escape(c)}</span>' for c in perangko)
    st.html(
        f"""
<div class="ms-kepala">
  <div><h1>{html.escape(judul)}</h1><p>{html.escape(sub)}</p>{chip}</div>
  <div class="ms-stiker"><strong>Informatika UMM</strong><span>{tanggal_hari_ini()}</span></div>
</div>
"""
    )
    panduan = PANDUAN.get(judul.split(" · ")[0])
    if panduan:
        with st.container(key="panduan"):
            with st.expander("Cara memakai halaman ini", icon=":material/help:"):
                for i, baris in enumerate(panduan, 1):
                    st.markdown(f"{i}. {baris}")


def hero(judul_html: str, deskripsi: str, chip: list[tuple[str, str, str]]) -> None:
    """Kartu pembuka beranda. judul_html boleh berisi <mark> untuk kata yang disorot.
    chip: (nilai, keterangan, warna pastel)."""
    isi_chip = "".join(
        f'<div style="background:{PASTEL[w][0]}"><b style="color:{PASTEL[w][1]}">{html.escape(n)}</b>'
        f"<span>{html.escape(k)}</span></div>"
        for n, k, w in chip
    )
    st.html(
        f"""
<div class="ms-hero">
  <div class="ms-hero-teks">
    <h1>{judul_html}</h1>
    <p>{html.escape(deskripsi)}</p>
    <div class="ms-hero-chip">{isi_chip}</div>
  </div>
  <img src="{svg_uri('ilustrasi_beranda.svg')}" alt="Ilustrasi bumi dan satelit yang tersenyum">
</div>
"""
    )


def maskot(teks_html: str) -> None:
    """Maskot satelit yang bergoyang dengan balon kata. teks_html boleh berisi <b>."""
    st.html(
        f'<div class="ms-maskot"><img src="{svg_uri("logo.svg")}" alt="">'
        f'<div class="ms-gelembung">{teks_html}</div></div>'
    )


def menu_fitur(fitur: list[dict]) -> None:
    """Kartu besar menuju fitur utama (berguna di HP karena menu sidebar tersembunyi).
    Tiap item: key, emoji, judul, sub, halaman, label, query (opsional)."""
    with st.grid(len(fitur), min_column_width=175, gap="medium"):
        for f in fitur:
            with st.container(border=True, height="stretch", key=f"kartu_fitur_{f['key']}"):
                st.html(
                    f'<div class="ms-fitur-ikon" aria-hidden="true">{f["emoji"]}</div>'
                    f'<div class="ms-fitur-judul">{html.escape(f["judul"])}</div>'
                    f'<div class="ms-fitur-sub">{html.escape(f["sub"])}</div>'
                )
                st.space("stretch")
                st.page_link(f["halaman"], label=f["label"], icon=":material/arrow_forward:",
                             query_params=f.get("query"), width="stretch")


def reaksi(keyakinan: float) -> tuple[str, str, str]:
    """Reaksi lucu sesuai tingkat keyakinan model: (emoji, teks, warna isian)."""
    if keyakinan >= 0.9:
        return "😎", "Yakin banget!", PASTEL["mint"][0]
    if keyakinan >= 0.6:
        return "🙂", "Cukup yakin", PASTEL["kuning"][0]
    return "🤔", "Hmm, agak ragu...", PASTEL["pink"][0]


def kartu_stat(isi: list[dict]) -> None:
    """Baris kartu statistik. Tiap item: judul, nilai, sub, ikon (kunci _IKON), warna (kunci PASTEL), bar (0–1)."""
    kartu = []
    for it in isi:
        warna_isi, aksen = PASTEL[it["warna"]]
        bar = it.get("bar")
        bar_html = (
            f'<div class="ms-stat-bar" role="img" aria-label="{bar:.0%}"><span style="width:{bar * 100:.1f}%"></span></div>'
            if bar is not None else ""
        )
        kartu.append(
            f'<div class="ms-stat" style="--isi:{warna_isi}; --aksen:{aksen}">'
            f'<div class="ms-stat-atas"><span>{html.escape(it["judul"])}</span>'
            f'<i><img src="{ikon_uri(it["ikon"])}" alt=""></i></div>'
            f'<b>{html.escape(it["nilai"])}</b><small>{html.escape(it["sub"])}</small>{bar_html}</div>'
        )
    st.html(f'<div class="ms-stats">{"".join(kartu)}</div>')


def banner(judul: str, deskripsi: str, chip: str) -> None:
    """Versi lama dipertahankan agar pemanggil lama tetap jalan: diteruskan ke hero()."""
    hero(html.escape(judul), deskripsi, [(chip, "", "kuning")])


def kartu_kelas(jumlah: dict | None = None) -> None:
    """Kartu 10 jenis wilayah: contoh citra, nama Indonesia, nama asli, dan (opsional) jumlah data."""
    from utils.info import KETERANGAN

    isi = []
    for k in KELAS:
        tambahan = f"<small>{jumlah[k]:,} citra</small>".replace(",", ".") if jumlah else ""
        isi.append(
            f'<figure style="--w:{WARNA[k]}"><img src="{png_uri(f"kelas/{k}.png")}" alt="Contoh citra {NAMA[k]}">'
            f'<figcaption><b><i style="background:{WARNA[k]}"></i>{EMOJI[k]} {html.escape(NAMA[k])}</b>'
            f"<small>{k}</small>{tambahan}{html.escape(KETERANGAN[k])}</figcaption></figure>"
        )
    st.html(f'<div class="ms-kelas">{"".join(isi)}</div>')


# ---------- hasil ----------
def kartu_hasil(judul_kecil: str, kelas: str, keyakinan: float) -> None:
    """Ringkasan hasil: contoh citra kelas, nama kelas, dan bar keyakinan."""
    w = WARNA[kelas]
    emoji, teks, isi = reaksi(keyakinan)
    st.html(
        f"""
<div class="ms-hasil">
  <img src="{png_uri(f'kelas/{kelas}.png')}" style="border-color:{w}" alt="">
  <div>
    <div class="ms-hasil-label">{html.escape(judul_kecil)}</div>
    <div class="ms-hasil-kelas"><span class="ms-hasil-emoji" aria-hidden="true">{EMOJI[kelas]}</span>{html.escape(NAMA[kelas])}</div>
    <div class="ms-hasil-sub">{kelas} · keyakinan model {persen(keyakinan)}</div>
  </div>
</div>
<div class="ms-bar" role="img" aria-label="Keyakinan {persen(keyakinan, 1)}">
  <span style="width:{keyakinan * 100:.1f}%; background:{w};"></span>
</div>
<div class="ms-reaksi" style="background:{isi}">{emoji} {teks}</div>
"""
    )


def status_label(label_asli: str | None, prediksi: str) -> None:
    """Badge cocok / tidak cocok dengan label asli (hanya untuk citra dari dataset)."""
    if label_asli is None:
        return
    if label_asli == prediksi:
        st.badge(f"Sesuai label asli: {NAMA[label_asli]}", icon=":material/check_circle:", color="green")
    else:
        st.badge(f"Meleset, label asli: {NAMA[label_asli]}", icon=":material/cancel:", color="red")


def legenda_peta() -> None:
    st.html('<div class="ms-legenda"><span>diabaikan</span><i></i><span>paling diperhatikan</span></div>')


def daftar_info(isi: list[tuple[str, str]]) -> None:
    sel = "".join(f"<div><span>{html.escape(k)}</span><strong>{html.escape(v)}</strong></div>" for k, v in isi)
    st.html(f'<div class="ms-info">{sel}</div>')


def alur(langkah: list[tuple[str, str]]) -> None:
    """Diagram alur sederhana: kotak-kotak bertanda dengan panah."""
    kotak = [f'<div class="ms-alur-kotak"><span>{html.escape(a)}</span><strong>{html.escape(b)}</strong></div>' for a, b in langkah]
    st.html(f'<div class="ms-alur">{"<div class=ms-alur-panah>→</div>".join(kotak)}</div>')


def galeri(item: list[dict]) -> None:
    """Galeri hasil prediksi. item: uri, prediksi, keyakinan, label (boleh None)."""
    sel = []
    for it in item:
        status, kelas = "", ""
        if it.get("label"):
            benar = it["label"] == it["prediksi"]
            status = '<span class="ok">✓ benar</span>' if benar else f'<span class="no">✗ asli: {html.escape(NAMA[it["label"]])}</span>'
            kelas = "" if benar else ' class="salah"'
        sel.append(
            f'<figure{kelas}><img src="{it["uri"]}" alt="{html.escape(it.get("nama", ""))}">'
            f'<figcaption><b>{html.escape(NAMA[it["prediksi"]])}</b> {it["keyakinan"]:.0%}<br>{status}</figcaption></figure>'
        )
    st.html(f'<div class="ms-galeri">{"".join(sel)}</div>')


# ---------- grafik (ECharts) ----------
def grafik_probabilitas(proba: dict, key: str, alt: str, jumlah: int = 10) -> None:
    """Bar horizontal probabilitas, diurutkan dari yang terbesar."""
    urut = sorted(proba, key=proba.get, reverse=True)[:jumlah]
    st.echarts_chart(
        {
            "grid": {"left": 8, "right": 60, "top": 4, "bottom": 4, "containLabel": True},
            "tooltip": {"trigger": "item", "valueFormatter": "percent"},
            "xAxis": {"type": "value", "min": 0, "max": 1, "show": False},
            "yAxis": {
                "type": "category", "inverse": True, "data": [NAMA[k] for k in urut],
                "axisTick": {"show": False}, "axisLine": {"show": False},
                "axisLabel": {"color": TINTA, "fontSize": 12, "fontWeight": 600},
            },
            "series": [{
                "type": "bar", "name": "Probabilitas", "barWidth": 16, "showBackground": True,
                "backgroundStyle": {"color": KRIM, "borderColor": TINTA, "borderWidth": 2, "borderRadius": 9},
                "label": {"show": True, "position": "right", "formatter": "percent", "fontWeight": 700, "color": TINTA},
                "data": [{"value": float(proba[k]), "itemStyle": {"color": WARNA[k], "borderRadius": 9, "borderColor": TINTA, "borderWidth": 2}} for k in urut],
            }],
        },
        height=24 + 32 * len(urut),
        key=key,
        alt=alt,
    )


def grafik_distribusi(jumlah: dict, key: str, alt: str) -> None:
    """Donut jumlah per kelas (hanya kelas yang muncul)."""
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
            "series": [{
                "type": "pie", "radius": ["42%", "72%"], "center": ["50%", "50%"],
                "itemStyle": {"borderColor": TINTA, "borderWidth": 2.5, "borderRadius": 8},
                "label": {"formatter": "{b}\n{c}", "color": TINTA, "fontSize": 11, "fontWeight": 600},
                "data": [{"name": NAMA[k], "value": int(v), "itemStyle": {"color": WARNA[k]}} for k, v in jumlah.items() if v > 0],
            }],
        },
        height=300,
        key=key,
        alt=alt,
    )


def heatmap_cm(cm, key: str, alt: str, tinggi: int = 470) -> None:
    """Confusion matrix 10x10. Baris = label asli, kolom = prediksi. Diagonal diwarnai terpisah."""
    label = [NAMA[k] for k in KELAS]
    n = len(label)
    # angka 0 di luar diagonal tidak ditulis supaya kesalahan yang ada lebih mudah terlihat
    salah = [{"value": [j, i, int(cm[i][j])], "label": {"show": int(cm[i][j]) > 0}} for i in range(n) for j in range(n) if i != j]
    benar = [[i, i, int(cm[i][i])] for i in range(n)]
    sumbu = {"type": "category", "data": label, "splitArea": {"show": True}, "axisLabel": {"color": TINTA, "fontSize": 11}}
    st.echarts_chart(
        {
            "tooltip": {"position": "top"},
            "grid": {"left": 8, "right": 8, "top": 8, "bottom": 30, "containLabel": True},
            "xAxis": {**sumbu, "name": "Prediksi", "nameLocation": "middle", "nameGap": 95, "axisLabel": {"rotate": 40, "color": TINTA, "fontSize": 11}},
            "yAxis": {**sumbu, "inverse": True},
            "visualMap": [
                {"seriesIndex": 0, "min": 0, "max": max(max(d["value"][2] for d in salah), 1), "show": False, "inRange": {"color": [KRIM, "#ffc2cc", "#e0577a"]}},
                {"seriesIndex": 1, "min": 0, "max": max(v for *_, v in benar), "show": False, "inRange": {"color": ["#cdecdc", DAUN]}},
            ],
            "series": [
                {"type": "heatmap", "name": "Salah tebak", "data": salah, "label": {"fontSize": 11}, "itemStyle": {"borderColor": TINTA, "borderWidth": 1}},
                {"type": "heatmap", "name": "Benar", "data": benar, "label": {"show": True, "fontSize": 11, "fontWeight": "bold"}, "itemStyle": {"borderColor": TINTA, "borderWidth": 1.5}},
            ],
        },
        height=tinggi,
        key=key,
        alt=alt,
    )


def grafik_metrik_kelas(df, key: str, alt: str) -> None:
    """Bar precision, recall, F1 per kelas. df: kolom Kelas, Precision, Recall, F1-score."""
    st.echarts_chart(
        {
            "dataset": {"source": df},
            "legend": {"bottom": 0},
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "grid": {"left": 8, "right": 8, "top": 12, "bottom": 36, "containLabel": True},
            "xAxis": {"type": "category", "axisLabel": {"interval": 0, "rotate": 30, "fontSize": 11}},
            "yAxis": {"type": "value", "min": max(0.0, round(float(df[["Precision", "Recall", "F1-score"]].min().min()) - 0.03, 2)), "max": 1, "axisLabel": {"formatter": "percent"}},
            "color": [PASTEL["biru"][1], KORAL, MATAHARI],
            "series": [
                {"type": "bar", "name": m, "encode": {"x": "Kelas", "y": m}, "itemStyle": {"borderColor": TINTA, "borderWidth": 1.5, "borderRadius": [6, 6, 0, 0]}}
                for m in ["Precision", "Recall", "F1-score"]
            ],
        },
        height=330,
        key=key,
        alt=alt,
    )
