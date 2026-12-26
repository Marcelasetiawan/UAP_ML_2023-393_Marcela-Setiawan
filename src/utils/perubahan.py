"""Deteksi perubahan lahan: Post-Classification Comparison (klasifikasi tiap ubin 64x64, lalu bandingkan)."""

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from utils.dataset import buka, daftar_contoh
from utils.info import KELAS, WARNA
from utils.model import UKURAN, muat_model
from utils.tampilan import ASET

UBIN = UKURAN               # 64 piksel
LUAS_UBIN_KM2 = 0.64 ** 2   # 64 px x 10 m = 640 m
MAKS_UBIN = 900             # batas ubin per citra (30 x 30)
FOLDER_CONTOH = ASET / "sebelum_sesudah"

# denah simulasi 8x8: kode singkat -> kelas
_KODE = {"An": "AnnualCrop", "Fo": "Forest", "He": "HerbaceousVegetation", "Hi": "Highway", "In": "Industrial",
         "Pa": "Pasture", "Pe": "PermanentCrop", "Re": "Residential", "Ri": "River", "Se": "SeaLake"}
DENAH_SEBELUM = """
Re Re An An An An Pa Pa
Re Re An An An An Pa Pa
Hi Hi Hi Hi Hi Hi Hi Hi
Fo Fo Fo Fo Fo Fo He He
Fo Fo Fo Fo Fo Fo He He
Fo Fo Fo Fo Fo Fo Se Se
Ri Ri Ri Ri Fo Fo Se Se
Pe Pe Pe Ri Ri Ri Se Se
"""
DENAH_SESUDAH = """
Re Re An An An An Re Re
Re Re An An An An Re Re
Hi Hi Hi Hi Hi Hi Hi Hi
Fo In In In In Fo He He
Fo In In In In Fo He He
Fo In In In In Fo Se Se
Ri Ri Ri Ri Fo Fo Se Se
Pe Pe Pe Ri Ri Ri Se Se
"""


def _baca_denah(teks: str) -> list[list[str]]:
    return [[_KODE[k] for k in baris.split()] for baris in teks.strip().splitlines()]


@st.cache_data
def citra_simulasi() -> tuple[Image.Image, Image.Image, np.ndarray, np.ndarray]:
    """Susun citra sebelum & sesudah dari citra test EuroSAT. Ubin yang tidak berubah memakai citra yang sama."""
    d = daftar_contoh()
    stok = {k: list(d[d["label"] == k]["file"]) for k in KELAS}
    sebelum, sesudah = _baca_denah(DENAH_SEBELUM), _baca_denah(DENAH_SESUDAH)
    n = len(sebelum)
    a, b = Image.new("RGB", (n * UBIN, n * UBIN)), Image.new("RGB", (n * UBIN, n * UBIN))
    pakai = {k: 0 for k in KELAS}

    def ambil(k: str) -> Image.Image:
        f = stok[k][pakai[k] % len(stok[k])]
        pakai[k] += 1
        return buka(f)

    for r in range(n):
        for c in range(n):
            ka, kb = sebelum[r][c], sesudah[r][c]
            ga = ambil(ka)
            a.paste(ga, (c * UBIN, r * UBIN))
            b.paste(ga if ka == kb else ambil(kb), (c * UBIN, r * UBIN))
    return a, b, np.array(sebelum), np.array(sesudah)


def daftar_contoh_asli() -> list[str]:
    """Nama contoh foto asli yang punya pasangan sebelum & sesudah (nama_sebelum.png, nama_sesudah.png)."""
    if not FOLDER_CONTOH.exists():
        return []
    return sorted(p.stem.removesuffix("_sebelum") for p in FOLDER_CONTOH.glob("*_sebelum.png")
                  if (FOLDER_CONTOH / f"{p.stem.removesuffix('_sebelum')}_sesudah.png").exists())


def samakan(a: Image.Image, b: Image.Image) -> tuple[Image.Image, Image.Image, bool]:
    """Samakan ukuran kedua citra, potong ke kelipatan 64, dan batasi jumlah ubin. True jika ada yang diubah."""
    a, b = a.convert("RGB"), b.convert("RGB")
    diubah = a.size != b.size
    if diubah:
        b = b.resize(a.size, Image.BILINEAR)
    w, h = a.size
    if (w // UBIN) * (h // UBIN) > MAKS_UBIN:
        f = (MAKS_UBIN / ((w / UBIN) * (h / UBIN))) ** 0.5
        w, h = int(w * f), int(h * f)
        a, b = a.resize((w, h), Image.BILINEAR), b.resize((w, h), Image.BILINEAR)
        diubah = True
    w, h = (w // UBIN) * UBIN, (h // UBIN) * UBIN
    if (w, h) != a.size:
        diubah = True
    return a.crop((0, 0, w, h)), b.crop((0, 0, w, h)), diubah


def potong_ubin(g: Image.Image) -> np.ndarray:
    """Citra -> array (baris, kolom, 64, 64, 3)."""
    x = np.asarray(g.convert("RGB"), dtype=np.float32)
    br, kl = x.shape[0] // UBIN, x.shape[1] // UBIN
    return x[: br * UBIN, : kl * UBIN].reshape(br, UBIN, kl, UBIN, 3).swapaxes(1, 2)


@st.cache_data(show_spinner="Menebak tiap ubin...", max_entries=20)
def tebak_ubin(_g: Image.Image, kunci: str, kode: str) -> tuple[np.ndarray, np.ndarray]:
    """Kelas dan keyakinan tiap ubin. kunci = penanda isi citra (untuk cache)."""
    u = potong_ubin(_g)
    br, kl = u.shape[:2]
    p = muat_model(kode).predict(u.reshape(-1, UBIN, UBIN, 3), batch_size=64, verbose=0)
    kelas = np.array(KELAS)[p.argmax(1)].reshape(br, kl)
    return kelas, p.max(1).reshape(br, kl)


def _rgb(hex_: str) -> tuple[int, int, int]:
    return tuple(int(hex_[i:i + 2], 16) for i in (1, 3, 5))


def gambar_peta(g: Image.Image, kelas: np.ndarray, kekuatan: float = 0.55, skala: int = 2) -> Image.Image:
    """Tempel warna kelas di atas citra, satu kotak per ubin."""
    dasar = g.convert("RGB").resize((g.width * skala, g.height * skala), Image.NEAREST)
    lapis = Image.new("RGB", dasar.size)
    d = ImageDraw.Draw(lapis)
    s = UBIN * skala
    for (r, c), k in np.ndenumerate(kelas):
        d.rectangle([c * s, r * s, (c + 1) * s - 1, (r + 1) * s - 1], fill=_rgb(WARNA[k]))
    hasil = Image.blend(dasar, lapis, kekuatan)
    garis = ImageDraw.Draw(hasil)
    for r in range(kelas.shape[0] + 1):
        garis.line([(0, r * s), (hasil.width, r * s)], fill=(255, 255, 255), width=1)
    for c in range(kelas.shape[1] + 1):
        garis.line([(c * s, 0), (c * s, hasil.height)], fill=(255, 255, 255), width=1)
    return hasil


def gambar_perubahan(g: Image.Image, sebelum: np.ndarray, sesudah: np.ndarray, skala: int = 2) -> Image.Image:
    """Citra sesudah yang diredupkan; ubin yang berubah diberi warna kelas barunya dan bingkai tebal."""
    dasar = g.convert("RGB").resize((g.width * skala, g.height * skala), Image.NEAREST)
    redup = Image.blend(dasar, Image.new("RGB", dasar.size, (255, 255, 255)), 0.55)
    s = UBIN * skala
    lapis = redup.copy()
    d = ImageDraw.Draw(lapis)
    berubah = sebelum != sesudah
    for (r, c), ya in np.ndenumerate(berubah):
        if ya:
            d.rectangle([c * s, r * s, (c + 1) * s - 1, (r + 1) * s - 1], fill=_rgb(WARNA[sesudah[r, c]]))
    hasil = Image.blend(redup, lapis, 0.7)
    garis = ImageDraw.Draw(hasil)
    for (r, c), ya in np.ndenumerate(berubah):
        if ya:
            garis.rectangle([c * s + 1, r * s + 1, (c + 1) * s - 2, (r + 1) * s - 2], outline=(43, 35, 64), width=3)
    return hasil


def ringkas(sebelum: np.ndarray, sesudah: np.ndarray) -> pd.DataFrame:
    """Jumlah ubin per kelas sebelum & sesudah."""
    a = pd.Series(sebelum.ravel()).value_counts()
    b = pd.Series(sesudah.ravel()).value_counts()
    df = pd.DataFrame({"Sebelum": a, "Sesudah": b}).reindex(KELAS).fillna(0).astype(int)
    df["Selisih"] = df["Sesudah"] - df["Sebelum"]
    return df


def transisi(sebelum: np.ndarray, sesudah: np.ndarray) -> pd.DataFrame:
    """Pasangan perubahan (dari -> menjadi) beserta jumlah ubinnya, terbesar dulu."""
    m = sebelum != sesudah
    if not m.any():
        return pd.DataFrame(columns=["Dari", "Menjadi", "Ubin"])
    df = pd.DataFrame({"Dari": sebelum[m], "Menjadi": sesudah[m]})
    return df.value_counts().rename("Ubin").reset_index()
