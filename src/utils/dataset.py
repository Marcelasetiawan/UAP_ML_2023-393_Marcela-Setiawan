"""Contoh citra dari data test (src/assets/contoh_test, disalin oleh notebook bagian 9)."""

import re

import pandas as pd
import streamlit as st
from PIL import Image

from utils.info import KELAS, NAMA
from utils.tampilan import ASET

CONTOH = ASET / "contoh_test"


@st.cache_data
def daftar_contoh() -> pd.DataFrame:
    """200 citra test (20 per kelas): kolom file, label, asal."""
    return pd.read_csv(CONTOH / "daftar.csv")


def buka(file: str) -> Image.Image:
    return Image.open(CONTOH / file).convert("RGB")


def augmentasi(img: Image.Image, rng) -> tuple[Image.Image, str]:
    """Augmentasi yang sama dengan notebook (bagian 4.3): rotasi 90°, flip, kecerahan dan kontras ±15%."""
    import numpy as np

    arr = np.asarray(img.convert("RGB"))
    k, flip = int(rng.integers(0, 4)), bool(rng.integers(0, 2))
    if k == 0 and not flip:
        k = int(rng.integers(1, 4))
    out = np.rot90(arr, k)
    if flip:
        out = np.fliplr(out)
    terang, kontras = rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15)
    out = out.astype(np.float32)
    rata = out.mean()
    out = np.clip(((out - rata) * kontras + rata) * terang, 0, 255).astype(np.uint8)
    gerak = " + ".join(x for x in [f"putar {k * 90}°" if k else "", "cermin" if flip else ""] if x)
    return Image.fromarray(out), f"{gerak} · terang ×{terang:.2f} · kontras ×{kontras:.2f}".replace(".", ",")


def label_dari_nama(nama_file: str) -> str | None:
    """Tebak label asli dari nama file EuroSAT, misalnya 'Forest_123.jpg' atau 'river-7.png'."""
    awal = re.split(r"[_\-\s.]", nama_file)[0].lower()
    return next((k for k in KELAS if k.lower() == awal), None)


def pemilih_contoh(key: str) -> pd.Series | None:
    """Pilih satu citra test: acak atau berdasarkan nomor. Label asli tidak ditampilkan."""
    d = daftar_contoh()
    kunci = f"{key}_idx"
    st.session_state.setdefault(kunci, 0)

    def _acak() -> None:
        st.session_state[kunci] = int(pd.Series(range(len(d))).sample(1).iloc[0])

    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        st.selectbox(
            "Nomor citra",
            range(len(d)),
            format_func=lambda i: f"Citra #{i + 1:03d}",
            key=kunci,
        )
        st.button("Acak", icon=":material/casino:", key=f"{key}_acak", on_click=_acak)
    return d.iloc[st.session_state[kunci]]


def pemilih_batch(key: str) -> pd.DataFrame:
    """Pilih sekumpulan citra test: per kelas atau acak sejumlah tertentu."""
    d = daftar_contoh()
    cara = st.segmented_control(
        "Ambil citra",
        ["acak", "kelas"],
        format_func=lambda s: {"acak": ":material/shuffle: Acak campuran", "kelas": ":material/category: Pilih kelas"}[s],
        default="acak",
        required=True,
        key=f"{key}_cara",
    )
    if cara == "acak":
        kunci_seed = f"{key}_seed"
        st.session_state.setdefault(kunci_seed, 0)
        with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
            n = st.slider("Jumlah citra", 10, len(d), 40, step=10, key=f"{key}_n")
            st.button("Kocok ulang", icon=":material/shuffle:", key=f"{key}_kocok",
                      on_click=lambda: st.session_state.update({kunci_seed: st.session_state[kunci_seed] + 1}))
        return d.sample(n, random_state=st.session_state[kunci_seed])
    pilih = st.pills(
        "Kelas",
        KELAS,
        format_func=lambda k: NAMA[k],
        selection_mode="multi",
        default=["Pasture", "HerbaceousVegetation", "PermanentCrop"],
        key=f"{key}_kelas",
    )
    st.caption("Ketiga kelas bawaan ini yang paling sering tertukar, jadi menarik untuk diuji.")
    return d[d["label"].isin(pilih or [])]
