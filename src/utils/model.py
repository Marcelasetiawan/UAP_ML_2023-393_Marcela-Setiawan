"""Memuat model .keras, prediksi citra, dan Grad-CAM (bagian citra yang paling diperhatikan model)."""

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from utils.info import KELAS, MODEL, MODELS

UKURAN = 64  # ukuran input model, sama dengan citra EuroSAT


@st.cache_resource(show_spinner="Memuat model...")
def muat_model(kode: str):
    """Muat satu model dari folder models/. Disimpan di cache, jadi hanya dimuat sekali."""
    import keras

    return keras.models.load_model(MODELS / f"{kode}.keras", compile=False)


def siapkan(gambar: Image.Image) -> np.ndarray:
    """Preprocessing sama seperti saat training: RGB, 64x64, float32 0-255.

    Skala 0-1 (CNN) dan perbesaran 128x128 (EfficientNet) sudah ada di dalam model.
    """
    g = gambar.convert("RGB")
    if g.size != (UKURAN, UKURAN):
        g = g.resize((UKURAN, UKURAN), Image.BILINEAR)
    return np.asarray(g, dtype=np.float32)


def prediksi(kode: str, gambar: Image.Image) -> dict[str, float]:
    """Probabilitas tiap kelas untuk satu citra."""
    p = muat_model(kode).predict(siapkan(gambar)[None], verbose=0)[0]
    return {k: float(v) for k, v in zip(KELAS, p)}


def prediksi_banyak(kode: str, daftar: list[Image.Image]) -> pd.DataFrame:
    """Probabilitas untuk banyak citra sekaligus (satu baris per citra)."""
    x = np.stack([siapkan(g) for g in daftar])
    p = muat_model(kode).predict(x, batch_size=64, verbose=0)
    return pd.DataFrame(p, columns=KELAS)


def prediksi_semua_model(gambar: Image.Image) -> pd.DataFrame:
    """Tebakan keempat model untuk citra yang sama."""
    baris = []
    for kode, info in MODEL.items():
        p = prediksi(kode, gambar)
        k = max(p, key=p.get)
        baris.append({"kode": kode, "Model": info["nama"], "Prediksi": k, "Keyakinan": p[k]})
    return pd.DataFrame(baris)


# ---------- pembatas: apakah citra mirip citra satelit EuroSAT? ----------
MODEL_PEMBATAS = "effnet_aug"  # fitur lapisan tengahnya dipakai untuk semua model


@st.cache_resource
def _pembatas():
    """Model fitur lapisan tengah EfficientNetB0 + ringkasan fitur citra train EuroSAT (models/pembatas.npz).

    File .npz dibuat oleh scripts/buat_pembatas.py.
    """
    import keras

    data = dict(np.load(MODELS / "pembatas.npz"))
    lapisan = [str(n) for n in data["lapisan"]]
    m = muat_model(MODEL_PEMBATAS)
    resize = next(l for l in m.layers if l.__class__.__name__ == "Resizing")
    base = next(l for l in m.layers if isinstance(l, keras.Model))
    inp = keras.Input((UKURAN, UKURAN, 3))
    tengah = keras.Model(base.inputs, [base.get_layer(n).output for n in lapisan])(resize(inp))
    model_fitur = keras.Model(inp, [keras.layers.GlobalAveragePooling2D()(t) for t in tengah])
    return model_fitur, lapisan, data


def skor_asing(x: np.ndarray) -> np.ndarray:
    """Seberapa jauh citra (n, 64, 64, 3) dari citra satelit EuroSAT. Makin besar = makin asing.

    Jarak Mahalanobis fitur ke rata-rata kelas terdekat, dinormalkan dengan citra validasi
    (0 = jarak umum citra EuroSAT, 1 = batas 1% citra EuroSAT terjauh).
    """
    model_fitur, lapisan, d = _pembatas()
    skor = []
    for nama, f in zip(lapisan, model_fitur.predict(x, batch_size=64, verbose=0)):
        z = (f - d[f"{nama}_mu"]) @ d[f"{nama}_W"]
        selisih = z[:, None] - d[f"{nama}_pusat"][None]
        jarak = np.sqrt(np.einsum("nkd,de,nke->nk", selisih, d[f"{nama}_presisi"], selisih).min(1))
        skor.append((jarak - d[f"{nama}_tengah"]) / d[f"{nama}_sebar"])
    return np.mean(skor, axis=0)


def bukan_satelit(daftar: list[Image.Image]) -> np.ndarray:
    """True untuk citra yang tidak mirip citra satelit EuroSAT (misalnya foto mobil, orang, benda)."""
    skor = skor_asing(np.stack([siapkan(g) for g in daftar]))
    return skor > float(_pembatas()[2]["ambang"])


def porsi_ubin_asing(ubin: np.ndarray) -> float:
    """Porsi ubin 64x64 yang tidak mirip citra satelit EuroSAT."""
    skor = skor_asing(ubin.reshape(-1, UKURAN, UKURAN, 3))
    return float((skor > float(_pembatas()[2]["ambang"])).mean())


@st.cache_resource
def _model_gradcam(kode: str):
    """Model bantu yang mengeluarkan peta fitur konvolusi terakhir sekaligus outputnya."""
    import keras

    m = muat_model(kode)
    if MODEL[kode]["arsitektur"] == "CNN":
        relu = [l for l in m.layers if isinstance(l, keras.layers.ReLU)][-1]
        return keras.Model(m.inputs, [relu.output, m.output])
    base = next(l for l in m.layers if isinstance(l, keras.Model))
    return keras.Model(base.inputs, [base.get_layer("top_activation").output, base.output])


def gradcam(kode: str, gambar: Image.Image, kelas: str) -> np.ndarray:
    """Peta Grad-CAM 0-1 berukuran 64x64 untuk kelas tertentu."""
    import tensorflow as tf

    m, bantu = muat_model(kode), _model_gradcam(kode)
    x = tf.constant(siapkan(gambar)[None])
    idx = KELAS.index(kelas)
    with tf.GradientTape() as tape:
        if MODEL[kode]["arsitektur"] == "CNN":
            fitur, prob = bantu(x, training=False)
        else:
            # input 64x64 -> Resizing 128x128 -> EfficientNetB0 -> Dense (dropout tidak aktif saat prediksi)
            besar = next(l for l in m.layers if l.__class__.__name__ == "Resizing")(x)
            fitur, pooled = bantu(besar, training=False)
            prob = m.layers[-1](pooled)
        skor = prob[:, idx]
    grad = tape.gradient(skor, fitur)
    bobot = tf.reduce_mean(grad, axis=(1, 2))
    peta = tf.nn.relu(tf.reduce_sum(fitur[0] * bobot[0], axis=-1)).numpy()
    if peta.max() > 0:
        peta = peta / peta.max()
    return np.asarray(Image.fromarray(np.uint8(peta * 255)).resize((UKURAN, UKURAN), Image.BICUBIC), dtype=np.float32) / 255


# skala warna peta: biru tua (tidak diperhatikan) -> hijau -> kuning -> merah (paling diperhatikan)
SKALA_PETA = np.array([[30, 45, 110], [47, 127, 143], [95, 174, 127], [244, 201, 93], [214, 69, 65]], dtype=np.float32)


def warnai_peta(peta: np.ndarray) -> np.ndarray:
    """Ubah nilai 0-1 menjadi warna RGB dengan skala SKALA_PETA."""
    posisi = np.clip(peta, 0, 1) * (len(SKALA_PETA) - 1)
    bawah = np.floor(posisi).astype(int).clip(0, len(SKALA_PETA) - 2)
    t = (posisi - bawah)[..., None]
    return SKALA_PETA[bawah] * (1 - t) + SKALA_PETA[bawah + 1] * t


def tempel_gradcam(gambar: Image.Image, peta: np.ndarray, ukuran: int = 256, kekuatan: float = 0.5) -> Image.Image:
    """Tempelkan peta Grad-CAM berwarna di atas citra asli."""
    dasar = gambar.convert("RGB").resize((ukuran, ukuran), Image.BICUBIC)
    besar = np.asarray(Image.fromarray(np.uint8(peta * 255)).resize((ukuran, ukuran), Image.BICUBIC)) / 255
    warna = warnai_peta(besar)
    campur = np.asarray(dasar, dtype=np.float32) * (1 - kekuatan) + warna * kekuatan
    return Image.fromarray(np.uint8(np.clip(campur, 0, 255)))
