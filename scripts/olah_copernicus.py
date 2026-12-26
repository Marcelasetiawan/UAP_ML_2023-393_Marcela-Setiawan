"""Ubah band mentah Sentinel-2 L1C (B02, B03, B04) dari Copernicus Browser menjadi citra RGB ala EuroSAT.

Pemakaian:
    pdm run python scripts/olah_copernicus.py <zip_atau_folder> <nama_output> [--uji]

Contoh:
    pdm run python scripts/olah_copernicus.py data_copernicus/grunheide_2019-07-26_L1C_raw.zip grunheide_2019 --uji
"""

import argparse
import collections
import json
import math
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

UAP = Path(__file__).resolve().parents[1]
OUTPUT_DIR = UAP / "contoh_unggah" / "3_sebelum_sesudah"

RESOLUSI_EUROSAT = 10.0  # meter per piksel
SKALA = 0.2              # reflektansi 0.2 -> 255
UBIN = 64


def cari_band(folder: Path, band: str) -> Path:
    hasil = sorted(folder.rglob(f"*{band}*.tif*"))
    if not hasil:
        raise FileNotFoundError(f"Band {band} tidak ditemukan di {folder}")
    return hasil[0]


def ukuran_piksel_meter(berkas: Path) -> tuple[float, float]:
    tag = Image.open(berkas).tag_v2
    sx, sy = tag[33550][:2]
    if sx > 1:  # sudah dalam meter (misalnya EPSG:3857)
        lat = tag[33922][4] if 33922 in tag else 0
        k = math.cos(math.radians(lat)) if abs(lat) <= 90 else 1
        return sx * k, sy * k
    lat = tag[33922][4]
    return sx * 111_320 * math.cos(math.radians(lat)), sy * 111_320


def baca_rgb(folder: Path) -> np.ndarray:
    rgb = [np.asarray(Image.open(cari_band(folder, b)), dtype=np.float32) for b in ("B04", "B03", "B02")]
    mx, my = ukuran_piksel_meter(cari_band(folder, "B04"))
    h, w = rgb[0].shape
    baru = (round(w * mx / RESOLUSI_EUROSAT), round(h * my / RESOLUSI_EUROSAT))
    print(f"Piksel asli {mx:.1f} x {my:.1f} m, ukuran {w}x{h} -> {baru[0]}x{baru[1]} (10 m)")
    rgb = [np.asarray(Image.fromarray(b).resize(baru, Image.BILINEAR)) for b in rgb]
    return np.dstack(rgb)


def ke_citra(rgb: np.ndarray) -> Image.Image:
    return Image.fromarray((rgb / SKALA * 255).clip(0, 255).astype(np.uint8))


def uji(citra: Image.Image) -> None:
    import keras

    lm = json.loads((UAP / "models" / "label_map.json").read_text())
    kelas = [lm[str(i)] for i in range(len(lm))]
    a = np.asarray(citra, dtype=np.float32)
    h, w = a.shape[0] // UBIN, a.shape[1] // UBIN
    x = np.stack([a[r * UBIN:(r + 1) * UBIN, c * UBIN:(c + 1) * UBIN] for r in range(h) for c in range(w)])
    for kode in ("effnet_aug", "cnn_aug"):
        p = keras.models.load_model(UAP / "models" / f"{kode}.keras", compile=False).predict(x, verbose=0)
        hitung = collections.Counter(kelas[i] for i in p.argmax(1))
        print(f"\n{kode}: {h}x{w} ubin, keyakinan rata-rata {p.max(1).mean():.2f}")
        for k, n in hitung.most_common():
            print(f"  {k:<22}{n}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sumber", type=Path, help="file .zip dari Copernicus atau folder berisi .tiff")
    ap.add_argument("nama", help="nama file output tanpa ekstensi")
    ap.add_argument("--uji", action="store_true", help="tes hasilnya dengan model")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        folder = args.sumber
        if folder.suffix.lower() == ".zip":
            with zipfile.ZipFile(folder) as z:
                z.extractall(tmp)
            folder = Path(tmp)
        citra = ke_citra(baca_rgb(folder))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tujuan = OUTPUT_DIR / f"{args.nama}.png"
    citra.save(tujuan)
    print(f"Tersimpan: {tujuan}")

    if args.uji:
        uji(citra)


if __name__ == "__main__":
    main()
