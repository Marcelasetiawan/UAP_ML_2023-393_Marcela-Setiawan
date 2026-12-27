"""Membuat pembatas "bukan citra satelit" untuk dashboard.

Fitur lapisan tengah EfficientNetB0 (EffNet-Aug) dari citra train EuroSAT diringkas menjadi
rata-rata tiap kelas dan sebarannya. Citra baru yang fiturnya terlalu jauh dianggap bukan citra satelit.
Ambang = persentil 99 jarak citra validasi (sekitar 1% citra satelit asli ikut ditandai).

Jalankan dari folder utama proyek: python scripts/buat_pembatas.py
"""

import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import keras
import numpy as np
import pandas as pd
from PIL import Image

PROYEK = sys.argv[1] if len(sys.argv) > 1 else "."
KELUAR = sys.argv[2] if len(sys.argv) > 2 else f"{PROYEK}/models/pembatas.npz"
DATA_DIR = f"{PROYEK}/data/raw/EuroSAT_RGB"
LAPISAN = ["block4c_add", "block5c_add"]
N_TRAIN, N_VAL, DIM = 600, 300, 64

KELAS = sorted(d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d)))
model = keras.models.load_model(f"{PROYEK}/models/effnet_aug.keras", compile=False)
resize = next(l for l in model.layers if l.__class__.__name__ == "Resizing")
base = next(l for l in model.layers if isinstance(l, keras.Model))
inp = keras.Input((64, 64, 3))
tengah = keras.Model(base.inputs, [base.get_layer(n).output for n in LAPISAN])(resize(inp))
model_fitur = keras.Model(inp, [keras.layers.GlobalAveragePooling2D()(t) for t in tengah])


def fitur(paths, bs=128):
    hasil = [[] for _ in LAPISAN]
    for i in range(0, len(paths), bs):
        x = np.stack([np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) for p in paths[i:i + bs]])
        for j, f in enumerate(model_fitur.predict(x, verbose=0)):
            hasil[j].append(f)
    return [np.concatenate(h) for h in hasil]


pembagian = pd.read_csv(f"{PROYEK}/outputs/pembagian_data.csv")


def ambil(split, n):
    d = pembagian[pembagian.split == split]
    d = pd.concat([g.sample(min(n, len(g)), random_state=42) for _, g in d.groupby("kelas")])
    return [f"{DATA_DIR}/{k}/{f}" for f, k in zip(d.file, d.kelas)], np.array([KELAS.index(k) for k in d.kelas])


p_tr, y_tr = ambil("train", N_TRAIN)
p_va, _ = ambil("val", N_VAL)
F_tr, F_va = fitur(p_tr), fitur(p_va)

simpan = {"lapisan": np.array(LAPISAN)}
jarak_va = []
for j, nama in enumerate(LAPISAN):
    F = F_tr[j]
    mu = F.mean(0)
    W = np.linalg.svd(F - mu, full_matrices=False)[2][:DIM].T
    Z = (F - mu) @ W
    pusat = np.stack([Z[y_tr == k].mean(0) for k in range(len(KELAS))])
    cov = sum(np.cov((Z[y_tr == k] - pusat[k]).T) for k in range(len(KELAS))) / len(KELAS)
    presisi = np.linalg.inv(cov + 1e-4 * np.eye(DIM))
    z = (F_va[j] - mu) @ W
    d = z[:, None] - pusat[None]
    jarak = np.sqrt(np.einsum("nkd,de,nke->nk", d, presisi, d).min(1))
    tengah_, sebar = np.median(jarak), np.percentile(jarak, 99) - np.median(jarak)
    jarak_va.append((jarak - tengah_) / sebar)
    simpan.update({f"{nama}_mu": mu, f"{nama}_W": W, f"{nama}_pusat": pusat, f"{nama}_presisi": presisi,
                   f"{nama}_tengah": tengah_, f"{nama}_sebar": sebar})
skor_va = np.mean(jarak_va, axis=0)
simpan["ambang"] = np.percentile(skor_va, 99)
np.savez_compressed(KELUAR, **{k: np.asarray(v, dtype=np.float32) if k != "lapisan" else v for k, v in simpan.items()})
print(f"Tersimpan: {KELUAR} ({os.path.getsize(KELUAR) / 1024:.0f} KB), ambang skor = {float(simpan['ambang']):.3f}")
