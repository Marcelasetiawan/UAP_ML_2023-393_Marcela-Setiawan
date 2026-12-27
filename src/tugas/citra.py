"""Klasifikasi citra satelit: single test (dengan Grad-CAM) dan batch test."""

import pandas as pd
import streamlit as st
from PIL import Image

from utils.dataset import buka, label_dari_nama, pemilih_batch, pemilih_contoh
from utils.info import EMOJI, KELAS, MODEL, NAMA
from utils.model import bukan_satelit, gradcam, muat_model, prediksi, prediksi_banyak, prediksi_semua_model, tempel_gradcam
from utils.tampilan import (
    galeri,
    gambar_uri,
    grafik_distribusi,
    grafik_probabilitas,
    heatmap_cm,
    kartu_hasil,
    legenda_peta,
    persen,
    status_label,
)

MAKS_BATCH = 200

PESAN_ASING = (
    "**Ini sepertinya bukan citra satelit.** Gambar ini tidak mirip dengan citra satelit yang dipelajari model "
    "(EuroSAT: Sentinel-2, 64×64 px, 10 m per piksel). Model hanya mengenal 10 jenis wilayah, jadi gambar apa pun, "
    "misalnya foto mobil atau orang, tetap dipaksa masuk ke salah satunya. **Tebakan di bawah tidak bisa dipercaya.**"
)


def tunggal(kode: str) -> None:
    muat_model(kode)
    nama_model = MODEL[kode]["nama"]

    kiri, kanan = st.columns([1, 1.15], gap="large")
    with kiri:
        with st.container(border=True, key="kartu_input"):
            st.markdown("#### :material/satellite_alt: 1 · Pilih citra satelit")
            sumber = st.segmented_control(
                "Sumber citra",
                ["contoh", "unggah"],
                format_func=lambda s: {"contoh": ":material/photo_library: Contoh data test", "unggah": ":material/upload: Unggah sendiri"}[s],
                default="contoh",
                required=True,
                key="sumber_tunggal",
            )
            gambar, id_gambar, label_asli = None, None, None
            if sumber == "contoh":
                baris = pemilih_contoh("contoh_tunggal")
                gambar, id_gambar, label_asli = buka(baris["file"]), f"contoh:{baris['file']}", baris["label"]
                st.caption("Citra ini tidak pernah dilihat model saat training. Label aslinya baru muncul setelah model menebak.")
            else:
                berkas = st.file_uploader("Unggah citra satelit", type=["png", "jpg", "jpeg", "tif", "tiff", "webp"], key="unggah_tunggal")
                st.caption(":material/folder_open: Contoh citra ada di folder `contoh_unggah/1_single_test`.")
                if berkas is not None:
                    gambar, id_gambar = Image.open(berkas).convert("RGB"), f"unggah:{berkas.file_id}"
                    label_asli = label_dari_nama(berkas.name)
            if gambar is not None:
                with st.container(horizontal_alignment="center"):
                    st.image(gambar.resize((224, 224), Image.NEAREST), width=224, alt="Citra satelit yang akan diklasifikasi")
                if gambar.size != (64, 64):
                    st.caption(f"Ukuran asli {gambar.size[0]}×{gambar.size[1]} px, nanti diperkecil ke 64×64 px seperti data training.")
            if st.button(f"Tebak dengan {nama_model}", type="primary", icon=":material/travel_explore:", key="tombol_tebak", width="stretch", disabled=gambar is None):
                proba_baru = prediksi(kode, gambar)
                # citra contoh pasti citra EuroSAT; hanya unggahan yang dicek
                asing = sumber == "unggah" and bool(bukan_satelit([gambar])[0])
                st.session_state.hasil_tunggal = {"id": id_gambar, "kode": kode, "gambar": gambar, "proba": proba_baru, "label": label_asli, "asing": asing}
                tebakan = max(proba_baru, key=proba_baru.get)
                if asing:
                    st.toast("Hati-hati, gambar ini sepertinya bukan citra satelit!", icon=":material/warning:")
                else:
                    st.toast(f"{nama_model} menebak **{NAMA[tebakan]}**!", icon=EMOJI[tebakan])

    with kanan:
        with st.container(border=True, key="kartu_krem_hasil"):
            st.markdown("#### :material/insights: 2 · Hasil tebakan")
            hasil = st.session_state.get("hasil_tunggal")
            if hasil is None or hasil["id"] != id_gambar or hasil["kode"] != kode:
                st.info(f"Tekan **Tebak dengan {nama_model}** untuk melihat hasilnya.", icon=":material/touch_app:")
                return
            proba = hasil["proba"]
            kelas = max(proba, key=proba.get)
            if hasil.get("asing"):
                st.error(PESAN_ASING, icon=":material/warning:")
            kartu_hasil(f"Ditebak oleh {nama_model}", kelas, proba[kelas], asing=hasil.get("asing", False))
            status_label(hasil["label"], kelas)
            st.markdown("**Lima kemungkinan teratas**")
            grafik_probabilitas(proba, key="grafik_tunggal", alt=f"Probabilitas tiap kelas, tertinggi {NAMA[kelas]} {proba[kelas]:.1%}", jumlah=5)

    _gradcam_dan_pendapat(kode, hasil["gambar"], kelas)


def _gradcam_dan_pendapat(kode: str, gambar: Image.Image, kelas: str) -> None:
    st.space("small")
    kiri, kanan = st.columns([1.15, 1], gap="large")
    with kiri.container(border=True, height="stretch", key="kartu_gradcam"):
        st.markdown("#### :material/visibility: Bagian mana yang dilihat model?")
        kuat = st.slider("Kekuatan warna peta", 0.0, 0.9, 0.5, 0.1, key="kuat_peta")
        peta = gradcam(kode, gambar, kelas)
        a, b = st.columns(2)
        a.image(gambar.resize((224, 224), Image.NEAREST), caption="Citra asli", width="stretch", alt="Citra asli")
        b.image(tempel_gradcam(gambar, peta, 224, kuat), caption=f"Grad-CAM untuk {NAMA[kelas]}", width="stretch", alt=f"Peta Grad-CAM untuk kelas {NAMA[kelas]}")
        legenda_peta()
        kasar = "8×8" if MODEL[kode]["arsitektur"] == "CNN" else "4×4"
        st.caption(
            f"Grad-CAM menandai area yang paling mendorong model memilih **{NAMA[kelas]}**. "
            f"Peta aslinya hanya {kasar} kotak, lalu diperhalus, jadi bacalah sebagai perkiraan kasar."
        )
    with kanan.container(border=True, height="stretch", key="kartu_pendapat"):
        st.markdown("#### :material/groups: Pendapat keempat model")
        pendapat = prediksi_semua_model(gambar)
        sama = (pendapat["Prediksi"] == kelas).sum()
        for _, r in pendapat.iterrows():
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.markdown(f"**{r['Model']}**" + (" :orange-badge[dipakai]" if r["kode"] == kode else ""), width="stretch")
                st.markdown(f"{NAMA[r['Prediksi']]} · {r['Keyakinan']:.0%}", width="content")
        if sama == len(pendapat):
            st.success("Keempat model kompak menebak hal yang sama.", icon=":material/handshake:")
        else:
            st.warning(f"Hanya {sama} dari {len(pendapat)} model yang setuju. Citra ini termasuk yang sulit.", icon=":material/forum:")


# ---------- batch test ----------
def _jalankan_batch(kode: str, berkas: list[tuple[str, Image.Image]], label: list, cek_asing: bool) -> None:
    proba = prediksi_banyak(kode, [g for _, g in berkas])
    hasil = pd.DataFrame({"File": [n for n, _ in berkas]})
    hasil["Prediksi"] = proba.idxmax(axis=1)
    hasil["Keyakinan"] = proba.max(axis=1)
    hasil["Label asli"] = label
    hasil["Bukan citra satelit"] = bukan_satelit([g for _, g in berkas]) if cek_asing else False
    for k in KELAS:
        hasil[f"P({k})"] = proba[k]
    st.session_state.hasil_batch = {"kode": kode, "tabel": hasil, "uri": [gambar_uri(g, 96) for _, g in berkas]}


def batch(kode: str) -> None:
    muat_model(kode)
    nama_model = MODEL[kode]["nama"]
    with st.container(border=True, key="kartu_batch"):
        st.markdown("#### :material/collections: Kumpulkan citra")
        sumber = st.segmented_control(
            "Sumber citra",
            ["contoh", "unggah"],
            format_func=lambda s: {"contoh": ":material/photo_library: Dari data test", "unggah": ":material/upload: Unggah banyak"}[s],
            default="contoh",
            required=True,
            key="sumber_batch",
        )
        if sumber == "contoh":
            pilihan = pemilih_batch("batch")
            berkas = [(r["file"], buka(r["file"])) for _, r in pilihan.iterrows()]
            label = pilihan["label"].tolist()
            st.caption("Label asli diketahui, jadi akurasi dan confusion matrix langsung dihitung.")
        else:
            unggahan = st.file_uploader(
                f"Unggah citra (maks. {MAKS_BATCH})",
                type=["png", "jpg", "jpeg", "tif", "tiff", "webp"],
                accept_multiple_files=True,
                key="unggah_batch",
            )
            berkas = [(u.name, Image.open(u).convert("RGB")) for u in (unggahan or [])[:MAKS_BATCH]]
            label = [label_dari_nama(n) for n, _ in berkas]
            st.caption(
                "Kalau nama file diawali nama kelas EuroSAT (misalnya `Forest_12.jpg`), akurasinya ikut dihitung. "
                ":material/folder_open: Contoh: pilih semua file di `contoh_unggah/2_batch_test`."
            )
        st.button(
            f"Tebak {len(berkas)} citra dengan {nama_model}",
            type="primary",
            icon=":material/play_arrow:",
            key="tombol_batch",
            width="stretch",
            disabled=not berkas,
            on_click=_jalankan_batch,
            args=(kode, berkas, label, sumber == "unggah"),
        )

    hasil = st.session_state.get("hasil_batch")
    if hasil is None:
        return
    if hasil["kode"] != kode:
        st.info(f"Hasil di bawah masih dari {MODEL[hasil['kode']]['nama']}. Tekan tombol di atas untuk menebak ulang dengan {nama_model}.", icon=":material/history:")
    _tampil_batch(hasil["tabel"], hasil["uri"], MODEL[hasil["kode"]]["nama"])


def _tampil_batch(tabel: pd.DataFrame, uri: list[str], nama_model: str) -> None:
    st.space("small")
    ada_label = tabel["Label asli"].notna().all()
    with st.container(horizontal=True, key="metrik_batch"):
        st.metric("Citra ditebak", len(tabel), border=True)
        st.metric("Rata-rata keyakinan", persen(tabel["Keyakinan"].mean(), 1), border=True)
        if ada_label:
            benar = int((tabel["Label asli"] == tabel["Prediksi"]).sum())
            st.metric("Akurasi", persen(benar / len(tabel), 1), f"{benar} benar, {len(tabel) - benar} meleset", delta_color="off", delta_arrow="off", border=True)
        else:
            st.metric("Akurasi", "–", "label asli tidak diketahui", delta_color="off", delta_arrow="off", border=True)
    asing = tabel.get("Bukan citra satelit", pd.Series(False, index=tabel.index)).astype(bool)
    if asing.any():
        nama = ", ".join(f"`{n}`" for n in tabel.loc[asing, "File"].head(10))
        lebih = f" dan {int(asing.sum()) - 10} lainnya" if asing.sum() > 10 else ""
        st.error(
            f"**{int(asing.sum())} dari {len(tabel)} gambar sepertinya bukan citra satelit:** {nama}{lebih}. "
            "Gambar-gambar ini tidak mirip citra EuroSAT, jadi tebakannya tidak bisa dipercaya. "
            "Di galeri, gambar tersebut diberi tanda **⚠ bukan citra satelit?**",
            icon=":material/warning:",
        )

    kiri, kanan = st.columns([1, 1.25], gap="large")
    with kiri.container(border=True, height="stretch", key="kartu_batch_dist"):
        st.markdown("#### :material/donut_large: Sebaran tebakan")
        jumlah = tabel["Prediksi"].value_counts().reindex(KELAS, fill_value=0).to_dict()
        grafik_distribusi(jumlah, key="dist_batch", alt="Jumlah citra per kelas tebakan")
    with kanan.container(border=True, height="stretch", key="kartu_batch_cm"):
        st.markdown("#### :material/grid_on: Confusion matrix")
        if ada_label:
            cm = [[int(((tabel["Label asli"] == a) & (tabel["Prediksi"] == p)).sum()) for p in KELAS] for a in KELAS]
            heatmap_cm(cm, key="cm_batch", alt=f"Confusion matrix {nama_model} pada citra batch", tinggi=420)
        else:
            st.info("Label asli tidak diketahui dari nama file, jadi confusion matrix tidak bisa dibuat.", icon=":material/info:")

    with st.container(border=True, key="kartu_krem_galeri"):
        st.markdown("#### :material/grid_view: Hasil tiap citra")
        urut = st.segmented_control(
            "Tampilkan",
            ["semua", "meleset"],
            format_func=lambda s: {"semua": "Semua citra", "meleset": "Yang meleset saja"}[s],
            default="semua",
            required=True,
            key="tampil_galeri",
            disabled=not ada_label,
        )
        item = [
            {"uri": u, "nama": r["File"], "prediksi": r["Prediksi"], "keyakinan": r["Keyakinan"],
             "label": r["Label asli"] if pd.notna(r["Label asli"]) else None, "asing": a}
            for (_, r), u, a in zip(tabel.iterrows(), uri, asing)
        ]
        if urut == "meleset":
            item = [it for it in item if it["label"] and it["label"] != it["prediksi"]]
            if not item:
                st.success("Tidak ada yang meleset. Semua tebakan benar!", icon=":material/celebration:")
        galeri(item)
        with st.expander("Tabel lengkap", icon=":material/table:"):
            st.dataframe(
                tabel,
                hide_index=True,
                column_config={c: st.column_config.ProgressColumn(c, format="percent", min_value=0, max_value=1) for c in tabel.columns if c == "Keyakinan" or c.startswith("P(")},
            )
        st.download_button(
            "Unduh hasil (CSV)",
            tabel.to_csv(index=False).encode(),
            file_name="hasil_batch_eurosat.csv",
            mime="text/csv",
            icon=":material/download:",
            key="unduh_batch",
        )
