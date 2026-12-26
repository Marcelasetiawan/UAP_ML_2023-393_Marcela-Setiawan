import pandas as pd
import streamlit as st

from utils.info import KELAS, MODEL, MODEL_TERBAIK, NAMA, evaluasi, perbandingan, riwayat
from utils.tampilan import KORAL, LAUT, MATAHARI, TINTA, angka, grafik_metrik_kelas, heatmap_cm, kepala_halaman, persen

ev = evaluasi()
tabel = perbandingan()

kepala_halaman("Performa model", "Seberapa jago keempat model menebak citra yang belum pernah dilihat", ("Data test", f"{angka(ev['data']['test'])} citra"))
st.space("small")

# ---------- ringkasan keempat model ----------
with st.container(border=True, key="kartu_krem_tabel"):
    st.markdown("#### :material/leaderboard: Perbandingan keempat model")
    tampil = tabel[["Arsitektur", "Data", "Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "Gap overfitting", "Waktu training (menit)"]]
    st.dataframe(
        tampil,
        column_config={
            **{c: st.column_config.ProgressColumn(c, format="percent", min_value=0.9, max_value=1) for c in ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]},
            "Gap overfitting": st.column_config.NumberColumn("Selisih train−val", format="percent"),
            "Waktu training (menit)": st.column_config.NumberColumn("Training (menit)", format="%.0f"),
        },
    )
    terbaik = tabel.loc[MODEL[MODEL_TERBAIK]["nama"]]
    salah = round((1 - terbaik["Accuracy"]) * ev["data"]["test"])
    st.caption(
        f"Model terbaik {MODEL[MODEL_TERBAIK]['nama']} hanya meleset {salah} dari {angka(ev['data']['test'])} citra. "
        "Selisih antarmodel kecil (sekitar 20–50 citra), jadi urutannya bisa sedikit berubah kalau training diulang dengan seed lain."
    )

kiri, kanan = st.columns(2, gap="large")
with kiri.container(border=True, height="stretch", key="kartu_akurasi"):
    st.markdown("#### :material/bar_chart: Akurasi: data asli vs augmentasi")
    pv = tabel.pivot(index="Arsitektur", columns="Data", values="Accuracy")[["Original", "Augmentasi"]].reset_index()
    st.echarts_chart(
        {
            "dataset": {"source": pv},
            "legend": {"bottom": 0},
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "grid": {"left": 8, "right": 8, "top": 26, "bottom": 34, "containLabel": True},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "min": 0.95, "max": 0.99, "axisLabel": {"formatter": "percent"}},
            "color": ["#9fb7b4", KORAL],
            "series": [
                {"type": "bar", "name": s, "encode": {"x": "Arsitektur", "y": s}, "barWidth": 46,
                 "label": {"show": True, "position": "top", "formatter": "percent", "fontWeight": 700},
                 "itemStyle": {"borderColor": TINTA, "borderWidth": 1.5, "borderRadius": [6, 6, 0, 0]}}
                for s in ["Original", "Augmentasi"]
            ],
        },
        height=300,
        key="grafik_akurasi",
        alt="Akurasi naik setelah augmentasi untuk CNN dan EfficientNetB0",
    )
    st.caption("Sumbu tegak dimulai dari 95% supaya selisih kecilnya kelihatan.")
with kanan.container(border=True, height="stretch", key="kartu_gap"):
    st.markdown("#### :material/compare_arrows: Selisih akurasi train dan validation")
    gap = tabel.reset_index()[["Model", "Gap overfitting"]]
    st.echarts_chart(
        {
            "dataset": {"source": gap},
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "grid": {"left": 8, "right": 40, "top": 10, "bottom": 10, "containLabel": True},
            "xAxis": {"type": "value", "axisLabel": {"formatter": "percent"}, "max": 0.05},
            "yAxis": {"type": "category", "inverse": True},
            "series": [{"type": "bar", "encode": {"x": "Gap overfitting", "y": "Model"}, "barWidth": 22, "name": "Selisih",
                        "label": {"show": True, "position": "right", "formatter": "percent", "fontWeight": 700},
                        "itemStyle": {"color": MATAHARI, "borderColor": TINTA, "borderWidth": 1.5, "borderRadius": [0, 6, 6, 0]}}],
        },
        height=300,
        key="grafik_gap",
        alt="Selisih train dan validation semua model di bawah 3,1 persen",
    )
    st.caption("Semua di bawah 5%, jadi tidak ada yang overfitting parah. Augmentasi membuat selisihnya lebih kecil.")

# ---------- detail per model ----------
st.space("small")
st.subheader("Lihat lebih dekat satu model", icon=":material/zoom_in:")
kode = st.segmented_control("Model", list(MODEL), format_func=lambda k: MODEL[k]["nama"], default=MODEL_TERBAIK, required=True, key="model_performa")
detail = ev["model"][MODEL[kode]["nama"]]
cm = detail["confusion_matrix"]

kiri, kanan = st.columns([1.2, 1], gap="large")
with kiri.container(border=True, height="stretch", key="kartu_cm"):
    st.markdown(f"#### :material/grid_on: Confusion matrix {MODEL[kode]['nama']}")
    benar = sum(cm[i][i] for i in range(len(KELAS)))
    heatmap_cm(cm, key=f"cm_{kode}", alt=f"Confusion matrix {MODEL[kode]['nama']}, {benar} dari {ev['data']['test']} benar")
    st.caption("Hijau = tebakan benar (diagonal). Merah = salah tebak; makin merah makin sering.")
with kanan.container(border=True, height="stretch", key="kartu_krem_tertukar"):
    st.markdown("#### :material/swap_horiz: Paling sering tertukar")
    pasangan = sorted(((cm[i][j], KELAS[i], KELAS[j]) for i in range(len(KELAS)) for j in range(len(KELAS)) if i != j), reverse=True)[:6]
    st.dataframe(
        pd.DataFrame([{"Label asli": NAMA[a], "Ditebak sebagai": NAMA[p], "Jumlah": n} for n, a, p in pasangan]),
        hide_index=True,
    )
    st.markdown(
        "Kesalahan paling banyak terjadi di antara kelas **tumbuhan**: padang rumput, semak, perkebunan, dan "
        "lahan pertanian. Dari atas, warna dan teksturnya memang mirip, apalagi di citra yang hanya 64×64 piksel. "
        "Sungai juga kadang dikira jalan raya karena sama-sama berbentuk garis panjang."
    )

with st.container(border=True, key="kartu_f1"):
    st.markdown("#### :material/equalizer: Precision, recall, dan F1 per kelas")
    per = pd.DataFrame(
        [{"Kelas": NAMA[k], "Precision": v["precision"], "Recall": v["recall"], "F1-score": v["f1"]} for k, v in detail["per_kelas"].items()]
    )
    grafik_metrik_kelas(per, key=f"f1_{kode}", alt=f"Metrik per kelas {MODEL[kode]['nama']}, F1 terendah {per.loc[per['F1-score'].idxmin(), 'Kelas']}")
    lemah = per.nsmallest(2, "F1-score")["Kelas"].tolist()
    st.caption(f"Kelas paling sulit untuk model ini: {lemah[0]} dan {lemah[1]}.")

# ---------- kurva training ----------
st.space("small")
with st.container(border=True, key="kartu_krem_kurva"):
    st.markdown(f"#### :material/show_chart: Kurva training {MODEL[kode]['nama']}")
    h = riwayat()[MODEL[kode]["nama"]]
    df = pd.DataFrame(h["history"])
    df.insert(0, "epoch", range(1, len(df) + 1))
    terbaik_ep = int(df["val_accuracy"].idxmax()) + 1
    selisih = df.loc[terbaik_ep - 1, "accuracy"] - df.loc[terbaik_ep - 1, "val_accuracy"]
    status = "Bagus" if selisih <= 0.05 else "Overfitting"
    if df.loc[terbaik_ep - 1, "accuracy"] < 0.9:
        status = "Underfitting"
    st.markdown(
        f"Epoch terbaik **{terbaik_ep}** · akurasi train {persen(df.loc[terbaik_ep - 1, 'accuracy'])} · "
        f"validation {persen(df.loc[terbaik_ep - 1, 'val_accuracy'])} · selisih {persen(selisih)} → "
        + (":green-badge[Bagus]" if status == "Bagus" else f":red-badge[{status}]")
    )
    tanda = [{"xAxis": terbaik_ep, "label": {"formatter": "terbaik"}}]
    if h.get("finetune_start_epoch"):
        tanda.append({"xAxis": h["finetune_start_epoch"] + 1, "label": {"formatter": "mulai fine-tuning"}})

    def kurva(metrik_: str, judul: str, key: str) -> None:
        st.echarts_chart(
            {
                "title": {"text": judul, "textStyle": {"fontSize": 14, "color": TINTA}},
                "dataset": {"source": df},
                "legend": {"bottom": 0},
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 8, "right": 16, "top": 40, "bottom": 36, "containLabel": True},
                "xAxis": {"type": "category", "name": "epoch"},
                "yAxis": {"type": "value", "scale": True},
                "color": [LAUT, KORAL],
                "series": [
                    {"type": "line", "name": "train", "encode": {"x": "epoch", "y": metrik_}, "symbolSize": 6, "lineStyle": {"width": 3},
                     "markLine": {"symbol": "none", "lineStyle": {"color": TINTA, "type": "dashed"}, "data": tanda}},
                    {"type": "line", "name": "validation", "encode": {"x": "epoch", "y": "val_" + metrik_}, "symbolSize": 6, "lineStyle": {"width": 3}},
                ],
            },
            height=300,
            key=key,
            alt=f"Kurva {judul} train dan validation {MODEL[kode]['nama']}",
        )

    a, b = st.columns(2, gap="medium")
    with a:
        kurva("accuracy", "Akurasi", f"kurva_acc_{kode}")
    with b:
        kurva("loss", "Loss", f"kurva_loss_{kode}")
    st.caption("Garis train dan validation yang berdekatan berarti model belajar pola umum, bukan menghafal data training.")
