import random

import streamlit as st
from PIL import Image

from utils.dataset import buka, daftar_contoh
from utils.info import EMOJI, KELAS, KETERANGAN, MODEL, MODEL_TERBAIK, NAMA, metrik
from utils.model import prediksi
from utils.tampilan import kepala_halaman

kepala_halaman("Adu tebak", "Kamu dan model sama-sama menebak. Siapa yang lebih jeli membaca citra satelit?", ("Mini-game", "skor disimpan per sesi"))
st.space("small")

ss = st.session_state
ss.setdefault("adu", {"kamu": 0, "model": 0, "ronde": 0, "soal": None, "jawab": None})


def soal_baru() -> None:
    adu = ss.adu
    baris = daftar_contoh().sample(1).iloc[0]
    opsi = [baris["label"], *random.sample([k for k in KELAS if k != baris["label"]], 3)]
    random.shuffle(opsi)
    adu.update(soal={"file": baris["file"], "label": baris["label"], "opsi": opsi}, jawab=None, ronde=adu["ronde"] + 1)


def jawab(pilihan: str, kode: str) -> None:
    adu = ss.adu
    proba = prediksi(kode, buka(adu["soal"]["file"]))
    tebak_model = max(proba, key=proba.get)
    asli = adu["soal"]["label"]
    adu["kamu"] += pilihan == asli
    adu["model"] += tebak_model == asli
    adu["jawab"] = {"kamu": pilihan, "model": tebak_model, "yakin": proba[tebak_model], "kode": kode}
    adu["rayakan"] = pilihan == asli and tebak_model != asli  # kamu mengalahkan model


def ulang() -> None:
    ss.adu.update(kamu=0, model=0, ronde=0)
    soal_baru()


adu = ss.adu
if adu["soal"] is None:
    soal_baru()

lawan = st.segmented_control(
    "Lawan main",
    list(MODEL),
    format_func=lambda k: MODEL[k]["nama"],
    default=MODEL_TERBAIK,
    required=True,
    key="lawan_adu",
    help="Model yang menebak bersamamu. CNN-Ori paling mudah dikalahkan.",
)

soal, hasil = adu["soal"], adu["jawab"]
kiri, kanan = st.columns([1.1, 1], gap="large")

with kiri.container(border=True, key="kartu_soal"):
    st.markdown(f"#### :material/satellite_alt: Ronde {adu['ronde']}: wilayah apa ini?")
    with st.container(horizontal_alignment="center"):
        st.image(buka(soal["file"]).resize((256, 256), Image.NEAREST), width=256, alt="Citra satelit yang harus ditebak")
    st.caption("Satu kotak = 640 × 640 meter di permukaan bumi (resolusi 10 meter per piksel).")
    with st.grid(2, gap="small", key="opsi_adu"):
        for i, k in enumerate(soal["opsi"]):
            st.button(
                f"{EMOJI[k]} {NAMA[k]}",
                key=f"opsi_{adu['ronde']}_{i}",
                width="stretch",
                disabled=hasil is not None,
                on_click=jawab,
                args=(k, lawan),
            )
    with st.expander("Butuh petunjuk?", icon=":material/lightbulb:"):
        for k in soal["opsi"]:
            st.markdown(f"**{NAMA[k]}**: {KETERANGAN[k]}")

with kanan.container(border=True, key="kartu_krem_skor"):
    st.markdown("#### :material/scoreboard: Papan skor")
    nama_lawan = MODEL[hasil["kode"]]["nama"] if hasil else MODEL[lawan]["nama"]
    st.html(
        f'<div class="ms-skor"><div><span>Kamu</span><b>{adu["kamu"]}</b></div>'
        f'<div><span>Ronde</span><b>{adu["ronde"]}</b></div>'
        f'<div><span>Model</span><b>{adu["model"]}</b></div></div>'
    )
    st.space("small")
    if hasil is None:
        st.info("Pilih salah satu jawaban di kotak soal. Model akan menebak di saat yang sama.", icon=":material/touch_app:")
    else:
        asli = soal["label"]
        kamu_benar, model_benar = hasil["kamu"] == asli, hasil["model"] == asli
        if kamu_benar and not model_benar:
            kelas, teks = "menang", "🎉 Kamu menang ronde ini!"
        elif model_benar and not kamu_benar:
            kelas, teks = "kalah", f"🤖 {nama_lawan} menang ronde ini"
        elif kamu_benar:
            kelas, teks = "seri", "🤝 Seri, sama-sama jeli"
        else:
            kelas, teks = "kalah", "🙈 Dua-duanya meleset"
        if adu.pop("rayakan", False):
            st.balloons()
        st.html(
            f'<div class="ms-spanduk {kelas}">{teks}</div>'
            '<div class="ms-jawaban">'
            f'<div><span>Jawabanmu</span><b>{EMOJI[hasil["kamu"]]} {NAMA[hasil["kamu"]]}</b><em class="{"ok" if kamu_benar else "no"}">{"benar" if kamu_benar else "salah"}</em></div>'
            f'<div><span>Tebakan {nama_lawan} ({hasil["yakin"]:.0%} yakin)</span><b>{EMOJI[hasil["model"]]} {NAMA[hasil["model"]]}</b>'
            f'<em class="{"ok" if model_benar else "no"}">{"benar" if model_benar else "salah"}</em></div>'
            f'<div class="asli"><span>Jawaban sebenarnya</span><b>{EMOJI[asli]} {NAMA[asli]}</b></div>'
            "</div>"
        )
        st.caption(KETERANGAN[asli])
        if not model_benar:
            salah = (1 - metrik(hasil["kode"])["Accuracy"]) * 100
            st.caption(f"{nama_lawan} rata-rata hanya meleset {salah:.0f} dari 100 citra test. Kamu menemukan salah satunya!")
    st.space("small")
    with st.container(horizontal=True, gap="small"):
        st.button("Ronde berikutnya", type="primary", icon=":material/arrow_forward:", key="adu_lanjut", on_click=soal_baru, disabled=hasil is None, width="stretch")
        st.button("Mulai ulang", icon=":material/restart_alt:", key="adu_ulang", on_click=ulang)
