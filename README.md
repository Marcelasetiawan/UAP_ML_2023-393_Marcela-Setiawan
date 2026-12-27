# TerraWatch
### Klasifikasi Jenis Wilayah dari Citra Satelit EuroSAT dengan Deep Learning

> ***Terra*** (bumi) + ***watch*** (mengawasi): dashboard yang mengawasi bumi dari citra satelit. Ia menebak jenis wilayah di tiap potongan citra dan memantau perubahan lahan dari waktu ke waktu.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://terrawatch-eurosat.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange?logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-3.16-red?logo=keras)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-ff4b4b?logo=streamlit)
![PDM](https://img.shields.io/badge/PDM-package%20manager-blueviolet)

<div align="center">
  <img src="https://img.shields.io/badge/Akurasi%20terbaik-98%2C18%25-brightgreen" alt="Akurasi terbaik">
  <img src="https://img.shields.io/badge/Model-4-blue" alt="Model">
  <img src="https://img.shields.io/badge/Kelas-10-purple" alt="Kelas">
  <img src="https://img.shields.io/badge/XAI-Grad--CAM-orange" alt="Grad-CAM">
</div>

**Live Demo:** [terrawatch-eurosat.streamlit.app](https://terrawatch-eurosat.streamlit.app/)

---

## Daftar Isi

- [1. Deskripsi Proyek](#1-deskripsi-proyek)
  - [1.1 Latar Belakang](#11-latar-belakang)
  - [1.2 Tujuan](#12-tujuan)
  - [1.3 Konteks Akademik](#13-konteks-akademik)
  - [1.4 Poin Utama](#14-poin-utama)
- [2. Dataset](#2-dataset)
  - [2.1 Sumber](#21-sumber)
  - [2.2 Informasi Dataset](#22-informasi-dataset)
  - [2.3 Contoh Citra Tiap Kelas](#23-contoh-citra-tiap-kelas)
  - [2.4 Distribusi Kelas](#24-distribusi-kelas)
  - [2.5 Augmentasi](#25-augmentasi)
- [3. Deskripsi Model](#3-deskripsi-model)
  - [3.1 CNN dari Nol (Base Model)](#31-cnn-dari-nol-base-model)
  - [3.2 EfficientNetB0 (Transfer Learning, bobot ImageNet)](#32-efficientnetb0-transfer-learning-bobot-imagenet)
  - [3.3 Konfigurasi Training (semua model)](#33-konfigurasi-training-semua-model)
- [4. Hasil dan Analisis](#4-hasil-dan-analisis)
  - [4.1 Perbandingan Model (data test, 4.010 citra)](#41-perbandingan-model-data-test-4010-citra)
  - [4.2 Visualisasi Performa](#42-visualisasi-performa)
  - [4.3 Kurva Akurasi dan Loss](#43-kurva-akurasi-dan-loss)
- [5. Performa per Kelas](#5-performa-per-kelas)
  - [5.1 F1-Score per kelas untuk keempat model](#51-f1-score-per-kelas-untuk-keempat-model)
  - [5.2 Persentase benar dan salah tiap kelas](#52-persentase-benar-dan-salah-tiap-kelas)
- [6. Analisis Kesalahan](#6-analisis-kesalahan)
  - [6.1 Ringkasan kesalahan tiap model](#61-ringkasan-kesalahan-tiap-model)
  - [6.2 EffNet-Aug (model terbaik): pola kesalahan](#62-effnet-aug-model-terbaik-pola-kesalahan)
- [7. Grad-CAM (Explainable AI)](#7-grad-cam-explainable-ai)
  - [7.1 Apa itu Grad-CAM?](#71-apa-itu-grad-cam)
  - [7.2 Grad-CAM tiap kelas](#72-grad-cam-tiap-kelas)
  - [7.3 Grad-CAM pada salah prediksi](#73-grad-cam-pada-salah-prediksi)
- [8. Perbandingan Menyeluruh](#8-perbandingan-menyeluruh)
  - [8.1 Pembanding dari Paper EuroSAT](#81-pembanding-dari-paper-eurosat)
- [9. Fitur Dashboard](#9-fitur-dashboard)
  - [9.1 Beranda](#91-beranda)
  - [9.2 Single test](#92-single-test)
  - [9.3 Batch test](#93-batch-test)
  - [9.4 Mesin Waktu Lahan](#94-mesin-waktu-lahan)
  - [9.5 Pembatas: peringatan jika bukan citra satelit](#95-pembatas-peringatan-jika-bukan-citra-satelit)
  - [9.6 Halaman lainnya](#96-halaman-lainnya)
- [10. Langkah Instalasi](#10-langkah-instalasi)
  - [10.1 Prasyarat](#101-prasyarat)
  - [10.2 Clone repository](#102-clone-repository)
  - [10.3 Install dependensi](#103-install-dependensi)
  - [10.4 Model](#104-model)
  - [10.5 Dataset (hanya jika ingin menjalankan notebook training)](#105-dataset-hanya-jika-ingin-menjalankan-notebook-training)
- [11. Cara Menjalankan](#11-cara-menjalankan)
  - [11.1 Dashboard](#111-dashboard)
  - [11.2 Cara memakai dashboard](#112-cara-memakai-dashboard)
  - [11.3 Notebook](#113-notebook)
  - [11.4 Contoh kode prediksi](#114-contoh-kode-prediksi)
- [12. Live Demo](#12-live-demo)
  - [12.1 Coba sekarang](#121-coba-sekarang)
  - [12.2 Fitur di demo](#122-fitur-di-demo)
- [13. Struktur Proyek](#13-struktur-proyek)
- [14. Teknologi](#14-teknologi)
- [15. Pengembangan Selanjutnya](#15-pengembangan-selanjutnya)
- [16. Referensi](#16-referensi)
  - [16.1 Dataset](#161-dataset)
  - [16.2 Model dan Metode](#162-model-dan-metode)
  - [16.3 Tools](#163-tools)
- [17. Tautan Proyek](#17-tautan-proyek)
- [18. Ringkasan Singkat](#18-ringkasan-singkat)

---

## 1. Deskripsi Proyek

### 1.1 Latar Belakang

Citra satelit dipakai untuk memantau tata guna lahan: berapa luas hutan, lahan pertanian, permukiman, sungai, dan sebagainya. Kalau dikerjakan manual, setiap citra harus dilihat satu per satu oleh orang. Proyek ini mengotomatiskannya: model deep learning melihat potongan citra satelit 64×64 piksel, lalu menebak jenis wilayahnya.

### 1.2 Tujuan

1. Membangun dan membandingkan dua arsitektur deep learning, **CNN dari nol** dan **EfficientNetB0 (transfer learning)**, untuk klasifikasi 10 jenis wilayah.
2. Mengukur pengaruh **augmentasi data** terhadap performa dan overfitting.
3. Menyajikan model dalam **dashboard web interaktif** yang dilengkapi penjelasan visual (**Grad-CAM**).

### 1.3 Konteks Akademik

- **Mata kuliah:** Praktikum Machine Learning
- **Tugas:** Ujian Akhir Praktikum (UAP)
- **Institusi:** Universitas Muhammadiyah Malang

### 1.4 Poin Utama

- Dataset 27.000 citra, 10 kelas (syarat UAP: ≥5.000 data dan ≥3 kelas)
- Pembersihan duplikat (MD5 + dHash) sebelum split → 26.731 citra
- Augmentasi 1:1 hanya pada data train (batas UAP maksimal 1:4)
- 2 arsitektur × 2 jenis data = **4 model** dibandingkan
- Model terbaik: **EfficientNetB0 + augmentasi, akurasi test 98,18%**
- Dashboard Streamlit 10 halaman: single & batch test, **Grad-CAM**, deteksi perubahan lahan, dan mini game

---

## 2. Dataset

### 2.1 Sumber

**EuroSAT RGB**, Helber dkk. (2019): citra satelit Sentinel-2 dari 34 negara Eropa.

- Zenodo (file yang dipakai: `EuroSAT_RGB.zip`): https://zenodo.org/records/7711810
- Kaggle: https://www.kaggle.com/datasets/apollo2506/eurosat-dataset

### 2.2 Informasi Dataset

| Keterangan | Nilai |
|---|---|
| Jumlah citra awal | 27.000 |
| Duplikat dibuang | 269 (semuanya kelas SeaLake) |
| Jumlah setelah dibersihkan | 26.731 |
| Ukuran citra | 64 × 64 piksel, RGB (10 m per piksel) |
| Jumlah kelas | 10 |
| Pembagian data | 70% train / 15% validasi / 15% test (stratified, seed 42) |

### 2.3 Contoh Citra Tiap Kelas

<table>
  <tr>
    <td align="center"><img src="src/assets/kelas/AnnualCrop.png" width="96"><br><b>AnnualCrop</b><br>Lahan pertanian</td>
    <td align="center"><img src="src/assets/kelas/Forest.png" width="96"><br><b>Forest</b><br>Hutan</td>
    <td align="center"><img src="src/assets/kelas/HerbaceousVegetation.png" width="96"><br><b>HerbaceousVegetation</b><br>Semak & rumput liar</td>
    <td align="center"><img src="src/assets/kelas/Highway.png" width="96"><br><b>Highway</b><br>Jalan raya</td>
    <td align="center"><img src="src/assets/kelas/Industrial.png" width="96"><br><b>Industrial</b><br>Kawasan industri</td>
  </tr>
  <tr>
    <td align="center"><img src="src/assets/kelas/Pasture.png" width="96"><br><b>Pasture</b><br>Padang rumput</td>
    <td align="center"><img src="src/assets/kelas/PermanentCrop.png" width="96"><br><b>PermanentCrop</b><br>Perkebunan</td>
    <td align="center"><img src="src/assets/kelas/Residential.png" width="96"><br><b>Residential</b><br>Permukiman</td>
    <td align="center"><img src="src/assets/kelas/River.png" width="96"><br><b>River</b><br>Sungai</td>
    <td align="center"><img src="src/assets/kelas/SeaLake.png" width="96"><br><b>SeaLake</b><br>Laut / danau</td>
  </tr>
</table>

| Kelas | Ciri yang terlihat di citra |
|---|---|
| AnnualCrop | Petak-petak sawah/ladang dengan batas lurus, warnanya berganti-ganti (hijau, cokelat, kuning) |
| Forest | Hijau tua merata, teksturnya kasar seperti kumpulan pohon |
| HerbaceousVegetation | Hijau-kecokelatan tanpa pola yang jelas |
| Highway | Garis abu-abu memanjang yang membelah lahan |
| Industrial | Atap bangunan besar berwarna terang, sedikit tanaman |
| Pasture | Hamparan hijau muda yang halus dan rata |
| PermanentCrop | Barisan tanaman kebun (anggur, zaitun, buah) yang tersusun rapi |
| Residential | Rumah-rumah kecil yang padat dengan jalan kecil di antaranya |
| River | Garis gelap berkelok (air) di antara daratan |
| SeaLake | Hampir seluruhnya biru gelap atau hitam (air) |

<details>
<summary>Lihat lebih banyak contoh (6 citra per kelas)</summary>

![Contoh citra per kelas](outputs/contoh_citra.png)

</details>

### 2.4 Distribusi Kelas

| Kelas | Arti | Train | Validasi | Test |
|---|---|---:|---:|---:|
| AnnualCrop | Lahan pertanian | 2.100 | 450 | 450 |
| Forest | Hutan | 2.100 | 450 | 450 |
| HerbaceousVegetation | Semak & rumput liar | 2.100 | 450 | 450 |
| Highway | Jalan raya | 1.750 | 375 | 375 |
| Industrial | Kawasan industri | 1.750 | 375 | 375 |
| Pasture | Padang rumput | 1.400 | 300 | 300 |
| PermanentCrop | Perkebunan | 1.750 | 375 | 375 |
| Residential | Permukiman | 2.100 | 450 | 450 |
| River | Sungai | 1.750 | 375 | 375 |
| SeaLake | Laut / danau | 1.911 | 410 | 410 |
| **Total** | | **18.711** | **4.010** | **4.010** |

![Distribusi split per kelas](outputs/distribusi_split.png)

Setiap kelas terbagi tepat 70/15/15 karena split memakai `stratify`. Daftar lengkap citra beserta bagiannya (train/val/test) disimpan di [`outputs/pembagian_data.csv`](outputs/pembagian_data.csv):

```
file,kelas,split
AnnualCrop_1.jpg,AnnualCrop,train
AnnualCrop_10.jpg,AnnualCrop,test
...
```

Notebook juga menyalin citra ke folder `data/split/{train,val,test}/{kelas}/` dan membuat `data/EuroSAT_split.zip` (±93 MB). Keduanya tidak ikut di-upload ke GitHub karena ukurannya besar, tetapi bisa dibuat ulang dari `pembagian_data.csv` atau dengan menjalankan notebook.

```
AnnualCrop            ████████████████████  3.000
Forest                ████████████████████  3.000
HerbaceousVegetation  ████████████████████  3.000
Residential           ████████████████████  3.000
SeaLake               ██████████████████    2.731
Highway               █████████████████     2.500
Industrial            █████████████████     2.500
PermanentCrop         █████████████████     2.500
River                 █████████████████     2.500
Pasture               █████████████         2.000
```

![Distribusi kelas](outputs/distribusi_kelas.png)

Sebaran kelas cukup seimbang (kelas terkecil 2.000, terbesar 3.000), jadi tidak dipakai *class weight*. Untuk mengukur performa tiap kelas dengan adil, dipakai **F1 macro**.

### 2.5 Augmentasi

Augmentasi dilakukan **setelah** split dan **hanya pada data train**, supaya data validasi dan test tetap murni (tidak ada "kembaran" citra train di data uji).

- Rasio **1:1**: setiap citra train dibuatkan 1 versi baru (18.711 → 37.422 citra train)
- Jenis augmentasi: rotasi kelipatan 90°, flip, kecerahan dan kontras ±15%
- Rotasi/flip dipilih karena citra satelit diambil dari atas, jadi tidak punya arah "atas-bawah" yang pasti

![Original vs augmentasi](outputs/contoh_ori_vs_aug.png)

**Jumlah data train sebelum dan sesudah augmentasi.** Setiap kelas tepat menjadi dua kali lipat, jadi perbandingan antarkelas tidak berubah.

![Jumlah original vs augmentasi](outputs/jumlah_ori_vs_aug.png)

**Sebaran kecerahan.** Karena kecerahan dan kontras ikut diubah ±15%, citra hasil augmentasi sedikit memperlebar rentang pencahayaan (ekor kiri dan kanan grafik lebih panjang). Model jadi terbiasa dengan citra yang sedikit lebih gelap atau lebih terang, misalnya karena perbedaan cuaca atau waktu pemotretan.

![Distribusi kecerahan](outputs/distribusi_kecerahan.png)

---

## 3. Deskripsi Model

### 3.1 CNN dari Nol (Base Model)

**Arsitektur:**
```
Input (64×64×3)
   ↓
Rescaling (0–1)
   ↓
Blok 1: [Conv3×3 → BN → ReLU] ×2 → MaxPool   (32 filter)   → 32×32
Blok 2: [Conv3×3 → BN → ReLU] ×2 → MaxPool   (64 filter)   → 16×16
Blok 3: [Conv3×3 → BN → ReLU] ×2 → MaxPool   (128 filter)  → 8×8
Blok 4: [Conv3×3 → BN → ReLU] ×2 → MaxPool   (256 filter)  → 4×4
   ↓
GlobalAveragePooling (256)
   ↓
Dropout (0,4)
   ↓
Dense (10, softmax)
```

**Ciri utama:**
- Jumlah filter dua kali lipat di setiap blok (32 → 64 → 128 → 256)
- Batch Normalization setelah setiap konvolusi agar training stabil
- GlobalAveragePooling sebagai pengganti Flatten, jadi parameternya jauh lebih sedikit dan lebih tahan overfitting
- Normalisasi (Rescaling) ada **di dalam model**, sehingga dashboard cukup mengirim citra 0–255
- **Total parameter:** 1.177.706

**Konfigurasi training:** Adam (lr 1e-3), 30 epoch, batch 64.

---

### 3.2 EfficientNetB0 (Transfer Learning, bobot ImageNet)

**Arsitektur:**
```
Input (64×64×3)
   ↓
Resizing → 128×128
   ↓
EfficientNetB0 (pretrained ImageNet, include_top=False, pooling=avg) → 1.280 fitur
   ↓
Dropout (0,3)
   ↓
Dense (10, softmax)
```

**Strategi transfer learning (dua tahap):**
- **Tahap 1** (5 epoch, lr 1e-3): base model dibekukan, hanya kepala klasifikasi yang dilatih (12.810 parameter)
- **Tahap 2** (10 epoch, lr 1e-4): fine-tuning mulai dari `block5a_expand_conv`, BatchNorm tetap dibekukan (3.677.874 parameter ikut dilatih)
- **Total parameter:** 4.062.381

**Kenapa EfficientNetB0?**
- Akurasi ImageNet tinggi (77,1%) dengan ukuran kecil (5,3 juta parameter). ResNet50 sekitar 5× lebih besar dan VGG16 sekitar 26× lebih besar.
- Cukup ringan untuk dilatih di CPU dan di-deploy di Streamlit Community Cloud.
- Normalisasi bawaan ada di dalam model, sehingga input tetap 0–255, sama seperti CNN.
- Citra diperbesar ke 128×128 karena EfficientNet mengecilkan ukuran 32×. Dari 64×64 hasilnya tinggal 2×2, terlalu sedikit informasi.

---

### 3.3 Konfigurasi Training (semua model)

| Pengaturan | Nilai |
|---|---|
| Optimizer | Adam |
| Batch size | 64 |
| Loss | Sparse categorical crossentropy |
| EarlyStopping | pantau `val_accuracy`, patience 6, kembali ke bobot terbaik |
| ReduceLROnPlateau | pantau `val_loss`, faktor 0,5, patience 3, min lr 1e-6 |
| ModelCheckpoint | simpan model `.keras` dengan `val_accuracy` terbaik |
| Seed | 42 |
| Perangkat | CPU |

---

## 4. Hasil dan Analisis

### 4.1 Perbandingan Model (data test, 4.010 citra)

| Model | Accuracy | Precision | Recall | F1-Score | Gap (train−val) | Epoch terbaik | Waktu training | Inferensi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN-Ori | 96,91% | 0,9686 | 0,9681 | 0,9683 | 3,04% | 30 | 47,0 menit | 1,3 ms |
| CNN-Aug | 97,66% | 0,9761 | 0,9755 | 0,9758 | 2,06% | 29 | 106,3 menit | 1,2 ms |
| EffNet-Ori | 97,66% | 0,9762 | 0,9754 | 0,9757 | 2,16% | 14 | 40,1 menit | 4,3 ms |
| **EffNet-Aug** (terbaik) | **98,18%** | **0,9816** | **0,9811** | **0,9813** | **1,88%** | 14 | 73,5 menit | 4,4 ms |

*Precision, recall, dan F1 memakai rata-rata macro. Inferensi = waktu prediksi per citra di CPU.*

### 4.2 Visualisasi Performa

```
Akurasi test
CNN-Ori     ████████████████████████████████████████████████▍  96,91%
CNN-Aug     ████████████████████████████████████████████████▊  97,66%
EffNet-Ori  ████████████████████████████████████████████████▊  97,66%
EffNet-Aug  █████████████████████████████████████████████████  98,18%
```

![Perbandingan akurasi](outputs/perbandingan_akurasi.png)

**Hal yang terlihat:**

1. **Augmentasi membantu kedua arsitektur.** CNN naik 0,75 poin (96,91% → 97,66%) dan EfficientNet naik 0,52 poin (97,66% → 98,18%). Gap train−validasi juga mengecil, artinya model lebih sedikit "menghafal".
2. **Transfer learning lebih unggul.** EffNet-Ori yang memakai data asli sudah setara dengan CNN yang memakai augmentasi, dan butuh epoch jauh lebih sedikit (14 vs 29–30).
3. **Ada harga yang dibayar.** EfficientNet sekitar 3,5× lebih lambat saat memprediksi dan ukuran filenya sekitar 3× lebih besar (46,6 MB vs 14 MB). Untuk perangkat yang terbatas, CNN-Aug masih jadi pilihan yang masuk akal.

### 4.3 Kurva Akurasi dan Loss

**Model dengan data original**

![Kurva original](outputs/kurva_original.png)

**Model dengan data augmentasi**

![Kurva augmentasi](outputs/kurva_augmentasi.png)

**Kondisi training (good fit / overfitting / underfitting)**

![Kondisi training](outputs/kondisi_training.png)

Keempat model masuk kategori **good fit**: akurasi train di atas 90% dan gap train−validasi di bawah 5%. Garis titik-titik pada kurva menandai epoch terbaik (model yang disimpan). Pada EfficientNet, fine-tuning dimulai setelah epoch ke-5.

---

## 5. Performa per Kelas

### 5.1 F1-Score per kelas untuk keempat model

| Kelas | CNN-Ori | CNN-Aug | EffNet-Ori | EffNet-Aug |
|---|---:|---:|---:|---:|
| AnnualCrop | 0,9612 | 0,9713 | 0,9688 | **0,9798** |
| Forest | 0,9967 | **0,9978** | 0,9922 | 0,9967 |
| HerbaceousVegetation | 0,9499 | 0,9665 | 0,9617 | **0,9693** |
| Highway | 0,9678 | 0,9749 | 0,9695 | **0,9773** |
| Industrial | 0,9720 | 0,9786 | **0,9908** | 0,9854 |
| Pasture | 0,9601 | 0,9646 | 0,9545 | **0,9749** |
| PermanentCrop | 0,9319 | 0,9483 | 0,9557 | **0,9601** |
| Residential | 0,9899 | 0,9889 | **0,9944** | 0,9933 |
| River | 0,9596 | 0,9719 | 0,9772 | **0,9812** |
| SeaLake | 0,9939 | 0,9951 | 0,9927 | **0,9951** |

*Nilai tebal = terbaik di baris tersebut.*

![F1 per kelas](outputs/f1_per_kelas.png)

**Pemenang: EffNet-Aug**, terbaik di 7 dari 10 kelas.

- **Kelas termudah:** Forest dan SeaLake (F1 ≥ 0,99 di semua model). Warna dan teksturnya seragam dan khas.
- **Kelas tersulit:** PermanentCrop, terendah di semua model (0,9319 → 0,9601). Kenaikan terbesar juga terjadi di kelas ini (+2,8 poin dari CNN-Ori ke EffNet-Aug).
- **Industrial** dan **Residential** paling bagus di EffNet-Ori. Selisihnya dengan EffNet-Aug sangat tipis (< 0,006).

### 5.2 Persentase benar dan salah tiap kelas

Persentase benar = jumlah citra test suatu kelas yang ditebak benar dibagi jumlah citra test kelas itu (sama dengan *recall*). Sisanya adalah persentase salah.

![Persentase benar dan salah tiap kelas](outputs/benar_salah_per_kelas.png)

*Sumbu dimulai dari 85% supaya bagian merah (salah) terlihat jelas.*

| Kelas | CNN-Ori | CNN-Aug | EffNet-Ori | EffNet-Aug |
|---|---|---|---|---|
| AnnualCrop | 96,22% / 3,78% | **97,78% / 2,22%** | 96,44% / 3,56% | 96,89% / 3,11% |
| Forest | 99,56% / 0,44% | **99,78% / 0,22%** | 98,89% / 1,11% | 99,56% / 0,44% |
| HerbaceousVegetation | 96,89% / 3,11% | 96,22% / 3,78% | 97,78% / 2,22% | **98,22% / 1,78%** |
| Highway | 96,27% / 3,73% | **98,40% / 1,60%** | 97,60% / 2,40% | 97,60% / 2,40% |
| Industrial | 97,33% / 2,67% | 97,60% / 2,40% | **100,00% / 0,00%** | 98,93% / 1,07% |
| Pasture | 96,33% / 3,67% | 95,33% / 4,67% | 94,33% / 5,67% | **97,00% / 3,00%** |
| PermanentCrop | 93,07% / 6,93% | 95,47% / 4,53% | 94,93% / 5,07% | **96,27% / 3,73%** |
| Residential | 98,44% / 1,56% | 98,89% / 1,11% | 98,89% / 1,11% | **99,56% / 0,44%** |
| River | 94,93% / 5,07% | 96,80% / 3,20% | 97,07% / 2,93% | **97,60% / 2,40%** |
| SeaLake | 99,02% / 0,98% | 99,27% / 0,73% | **99,51% / 0,49%** | **99,51% / 0,49%** |

*Format: benar / salah. Nilai tebal = persentase benar tertinggi di baris tersebut.*

- **Paling sering salah:** PermanentCrop di CNN-Ori (6,93% salah) dan Pasture di EffNet-Ori (5,67% salah).
- **Paling jarang salah:** Industrial di EffNet-Ori (0% salah, semua 375 citra benar) dan Forest di CNN-Aug (0,22%).
- Di **EffNet-Aug**, tidak ada kelas yang salahnya lebih dari 3,73%.

---

## 6. Analisis Kesalahan

### 6.1 Ringkasan kesalahan tiap model

| Model | Salah tebak (dari 4.010) | Kesalahan terbanyak | Recall terendah |
|---|---:|---|---|
| CNN-Ori | 124 | PermanentCrop → HerbaceousVegetation (16) | PermanentCrop 93,07% |
| CNN-Aug | 94 | HerbaceousVegetation → PermanentCrop (11) | Pasture 95,33% |
| EffNet-Ori | 94 | PermanentCrop → HerbaceousVegetation (11) | Pasture 94,33% |
| **EffNet-Aug** | **73** | AnnualCrop → PermanentCrop (10) | PermanentCrop 96,27% |

### 6.2 EffNet-Aug (model terbaik): pola kesalahan

![Confusion matrix](outputs/confusion_matrix.png)

| Kelas asli | Ditebak sebagai | Jumlah | Kemungkinan penyebab |
|---|---|---:|---|
| AnnualCrop | PermanentCrop | 10 | Sama-sama lahan tanam berpetak, warnanya mirip |
| PermanentCrop | HerbaceousVegetation | 9 | Kebun yang rapat terlihat seperti vegetasi liar |
| River | Highway | 7 | Sama-sama bentuk garis memanjang |
| Pasture | HerbaceousVegetation | 7 | Sama-sama hamparan hijau tanpa pola jelas |
| HerbaceousVegetation | PermanentCrop | 5 | Kebalikan dari kasus di atas |
| Industrial | Residential | 4 | Sama-sama bangunan padat |
| Highway | River | 4 | Kebalikan dari River → Highway |

#### 6.2.1 Confusion matrix dalam persen

Setiap baris berjumlah 100%. Angka di diagonal = persentase benar, angka di luar diagonal = persentase citra kelas itu yang tertukar ke kelas lain.

![Confusion matrix persen](outputs/confusion_matrix_persen.png)

#### 6.2.2 Ke mana kesalahan tiap kelas (EffNet-Aug)

| Kelas aktual | Salah | Paling sering ditebak | Jumlah | Porsi dari kesalahan kelas ini |
|---|---:|---|---:|---:|
| AnnualCrop | 14 | PermanentCrop | 10 | 71,4% |
| Forest | 2 | HerbaceousVegetation | 1 | 50,0% |
| HerbaceousVegetation | 8 | PermanentCrop | 5 | 62,5% |
| Highway | 9 | River | 4 | 44,4% |
| Industrial | 4 | Residential | 4 | 100,0% |
| Pasture | 9 | HerbaceousVegetation | 7 | 77,8% |
| PermanentCrop | 14 | HerbaceousVegetation | 9 | 64,3% |
| Residential | 2 | Industrial | 2 | 100,0% |
| River | 9 | Highway | 7 | 77,8% |
| SeaLake | 2 | HerbaceousVegetation | 1 | 50,0% |

Contoh cara membaca: AnnualCrop salah 14 kali, dan 10 di antaranya (71,4%) ditebak sebagai PermanentCrop. Industrial dan Residential hanya tertukar satu sama lain (100%), karena keduanya sama-sama bangunan.

#### 6.2.3 Tingkat keyakinan saat salah tebak

| Keyakinan saat salah | CNN-Ori | CNN-Aug | EffNet-Ori | EffNet-Aug |
|---|---:|---:|---:|---:|
| Rendah (< 60%) | 21 (16,9%) | 11 (11,7%) | 16 (17,0%) | 8 (11,0%) |
| Sedang (60–80%) | 25 (20,2%) | 20 (21,3%) | 22 (23,4%) | 11 (15,1%) |
| Tinggi (≥ 80%) | 78 (62,9%) | 63 (67,0%) | 56 (59,6%) | 54 (74,0%) |
| **Total salah** | **124** | **94** | **94** | **73** |

Sebagian besar kesalahan terjadi saat model **yakin** (≥ 80%). Artinya keyakinan tinggi tidak menjamin tebakan benar, terutama pada kelompok vegetasi yang memang mirip. Kesalahan dengan keyakinan rendah (< 60%) bisa dijadikan tanda bahwa citra perlu dicek manual. Di dashboard, kasus ini ditandai dengan reaksi "Hmm, agak ragu...".

#### 6.2.4 Contoh salah prediksi

![Contoh salah prediksi](outputs/contoh_salah_prediksi.png)

**Kesimpulan analisis:**

- Kelas dengan ciri khas (hutan, laut/danau, permukiman) hampir tidak pernah salah.
- Kesalahan menumpuk di kelompok **vegetasi** (AnnualCrop, PermanentCrop, Pasture, HerbaceousVegetation). Di resolusi 64×64 piksel, perbedaan keempatnya memang tipis, bahkan bagi mata manusia.
- Pasangan **River ↔ Highway** tertukar karena bentuknya sama-sama garis; pembedanya hanya warna.
- Di keempat model, pola kesalahannya sama (kelompok vegetasi). Artinya masalahnya ada pada **kemiripan data**, bukan pada satu arsitektur tertentu.

---

## 7. Grad-CAM (Explainable AI)

### 7.1 Apa itu Grad-CAM?

Akurasi saja tidak menjelaskan *kenapa* model menebak sesuatu. Grad-CAM (Selvaraju dkk., 2017) membuat **peta panas** di atas citra yang menunjukkan bagian mana yang paling memengaruhi tebakan model.

- **Merah/kuning** = bagian yang paling diperhatikan model
- **Biru/gelap** = bagian yang hampir diabaikan
- Model yang baik seharusnya memperhatikan **ciri khas kelasnya** (misalnya garis sungai untuk River), bukan bagian acak

| | CNN | EfficientNetB0 |
|---|---|---|
| Lapisan yang dipakai | ReLU terakhir (blok 4, sebelum MaxPool) | `top_activation` (lapisan terakhir EfficientNetB0) |
| Ukuran peta asli | 8×8 | 4×4 |
| Hasil | lebih detail, mengikuti bentuk objek | lebih kasar (kotak-kotak besar), tapi menangkap area yang lebih luas |

Peta asli lalu diperbesar ke 64×64 dan ditumpuk di atas citra.

### 7.2 Grad-CAM tiap kelas

Baris atas: citra asli. Baris tengah: Grad-CAM **CNN-Aug**. Baris bawah: Grad-CAM **EffNet-Aug**. Semua citra diambil dari data test.

![Grad-CAM per kelas](outputs/gradcam/gradcam_per_kelas.png)

| Kelas | Yang diperhatikan CNN-Aug | Yang diperhatikan EffNet-Aug | Masuk akal? |
|---|---|---|---|
| AnnualCrop | batas-batas petak ladang | menyebar tipis ke seluruh citra | Ya (CNN), pola petak memang ciri utamanya |
| Forest | bagian bawah kanopi | sisi kiri, tekstur pohon secara umum | Ya, hutan tidak punya satu titik khusus |
| HerbaceousVegetation | pojok dan tepi citra | bagian tengah atas | Cukup, kelas ini memang tanpa pola jelas |
| Highway | sepanjang garis jalan | jalan di kanan bawah | Ya, keduanya fokus ke jalan |
| Industrial | blok bangunan | bangunan besar di sisi kanan | Ya |
| Pasture | area hijau di kiri atas | hamparan hijau yang luas, bangunan kecil diabaikan | Ya |
| PermanentCrop | susunan petak kebun | salah satu petak kebun | Ya |
| Residential | rumah-rumah yang padat | rumah padat, area luas | Ya |
| River | garis sungai (sangat jelas) | garis sungai (sangat jelas) | Ya, contoh paling meyakinkan |
| SeaLake | bingkai/tepi citra | area air yang luas, objek kecil diabaikan | Ya (EffNet), air adalah ciri utamanya |

**Hal yang terlihat:**

1. Pada kelas dengan bentuk jelas (**River, Highway, Residential, Industrial**), kedua model menyorot objek yang benar. Artinya model memang "melihat" sungai, jalan, atau bangunan, bukan menebak dari warna latar saja.
2. **CNN-Aug** lebih detail karena petanya 8×8; sorotannya mengikuti garis dan batas petak.
3. **EffNet-Aug** lebih kasar (4×4), tetapi cenderung melihat **area yang luas**. Ini cocok untuk kelas seperti Pasture dan SeaLake yang cirinya berupa hamparan.
4. Pada kelas tanpa pola tegas (**HerbaceousVegetation, AnnualCrop**), sorotan menyebar. Ini sejalan dengan analisis kesalahan: kelompok vegetasi memang paling sering tertukar.

### 7.3 Grad-CAM pada salah prediksi

Enam contoh citra test yang ditebak salah oleh **EffNet-Aug**. Tiap baris: citra asli, Grad-CAM untuk kelas yang *ditebak*, dan Grad-CAM untuk kelas yang *seharusnya*.

![Grad-CAM pada salah prediksi](outputs/gradcam/gradcam_salah_prediksi.png)

| No | Kelas asli | Ditebak sebagai | Keyakinan | Kemungkinan penyebab |
|---:|---|---|---:|---|
| 1 | AnnualCrop | PermanentCrop | 100% | Petak ladang tersusun rapi seperti barisan kebun |
| 2 | HerbaceousVegetation | PermanentCrop | 88% | Ada pola baris samar yang mirip kebun |
| 3 | River | AnnualCrop | 57% | Sungai kecil tertutup oleh petak ladang di sekitarnya |
| 4 | PermanentCrop | HerbaceousVegetation | 53% | Kebun rapat sehingga barisnya tidak terlihat |
| 5 | River | Highway | 79% | Sungai lurus dan terang, bentuknya mirip jalan |
| 6 | HerbaceousVegetation | PermanentCrop | 100% | Tekstur hijau berbaris seperti perkebunan |

**Kesimpulan Grad-CAM:**

- Saat salah, model **tidak asal menebak**: ia tetap menyorot pola yang memang mirip dengan kelas tebakannya (baris, petak, atau garis).
- Kasus 3 dan 4 punya keyakinan rendah (53–57%), jadi model sebenarnya "ragu". Di dashboard, keyakinan rendah seperti ini bisa jadi tanda citra perlu dicek manual.
- Kasus 1 dan 6 yakin 100% padahal salah. Ini menunjukkan batas kemampuan citra 64×64: beberapa citra memang sangat mirip dengan kelas lain.
- Grad-CAM juga tersedia **langsung di dashboard** (halaman Single test), lengkap dengan slider kekuatan warna.

---

## 8. Perbandingan Menyeluruh

| Model | Kelebihan | Kekurangan | Cocok untuk |
|---|---|---|---|
| **CNN-Ori** | • Paling ringan (14 MB)<br>• Cepat (±1,3 ms/citra)<br>• Tidak bergantung bobot pretrained | • Akurasi terendah (96,91%)<br>• Gap paling besar (3,04%)<br>• Masih membaik di epoch terakhir | Pembanding dasar (*baseline*) |
| **CNN-Aug** | • Akurasi naik tanpa menambah ukuran model<br>• Prediksi tercepat (±1,2 ms/citra) | • Training paling lama (106 menit)<br>• Masih kalah dari EfficientNet | Perangkat terbatas / butuh prediksi cepat |
| **EffNet-Ori** | • Akurasi tinggi dengan sedikit epoch (14)<br>• Training tercepat (40 menit)<br>• Terbaik di Industrial & Residential | • File besar (46,6 MB)<br>• Inferensi ±3,5× lebih lambat dari CNN | Data terbatas, ingin hasil cepat |
| **EffNet-Aug** (terbaik) | • Akurasi & F1 terbaik (98,18% / 0,9813)<br>• Gap terkecil (1,88%)<br>• Salah paling sedikit (73) | • Paling berat dari sisi ukuran dan waktu prediksi | Model utama di dashboard (akurasi paling penting) |

### 8.1 Pembanding dari Paper EuroSAT

Sebagai gambaran (paper memakai split 80/20, jadi tidak bisa dibandingkan persis):

| Model (Helber dkk., 2019, RGB) | Akurasi | Sumber |
|---|---:|---|
| CNN 2 lapis | 87,96% | Tabel II, split 80/20 |
| ResNet-50 dari nol | 96,43% | Tabel II, split 80/20 |
| ResNet-50 pretrained | 98,57% | Tabel III, kolom EuroSAT |
| **EffNet-Aug (proyek ini)** | **98,18%** | split 70/15/15 |

---

## 9. Fitur Dashboard

Dashboard **TerraWatch** dibuat dengan Streamlit dan memiliki **10 halaman**. Model dipilih langsung di halaman Single test dan Batch test (bawaannya model terbaik).

| Menu | Halaman | Isi |
|---|---|---|
| Utama | Beranda | Ringkasan proyek, metrik utama, 10 kelas wilayah |
| Pengujian | Single test | Unggah 1 citra (atau pilih contoh test), lihat tebakan, top-5 probabilitas, **Grad-CAM**, dan pendapat keempat model |
| Pengujian | Batch test | Unggah banyak citra sekaligus (maks. 200), lihat akurasi, confusion matrix, galeri, filter yang meleset, unduh CSV |
| Pengujian | Mesin Waktu Lahan | Deteksi perubahan lahan dari dua citra (sebelum & sesudah): citra dipotong per ubin 64×64, tiap ubin ditebak, lalu dibandingkan |
| Seru-seruan | Adu tebak | Mini game: tebak jenis wilayah melawan model |
| Model | Model yang dipakai | Alur arsitektur CNN dan EfficientNetB0, ringkasan layer |
| Model | Performa model | Tabel perbandingan, confusion matrix, metrik per kelas, kurva training |
| Model | Perbandingan skenario | Bandingkan 2 model: apa yang diubah dan bagaimana pengaruhnya, lengkap dengan bukti di 200 citra test |
| Data | Original vs augmentasi | Jumlah data sebelum/sesudah dan demo augmentasi langsung |
| Data | Dataset & proses | Tentang EuroSAT, distribusi kelas, alur pengolahan data |

### 9.1 Beranda

![Beranda](docs/tampilan/beranda.jpg)

### 9.2 Single test
- Pilih model (CNN / EfficientNetB0, data asli / augmentasi)
- Pilih contoh dari data test atau unggah citra sendiri (JPG/PNG)
- Tampil: kelas tebakan, tingkat keyakinan, top-5 probabilitas, status benar/salah (jika label diketahui)
- **Grad-CAM** menampilkan bagian citra yang paling diperhatikan model, dengan slider kekuatan warna
- Pendapat keempat model untuk citra yang sama

![Single test](docs/tampilan/single_test.jpg)

### 9.3 Batch test
- Ambil acak dari data test, per kelas, atau unggah banyak citra sekaligus
- Ringkasan: jumlah citra, rata-rata keyakinan, akurasi, sebaran tebakan, confusion matrix
- Galeri hasil (bisa ditampilkan yang meleset saja) dan **unduh hasil CSV**

![Batch test](docs/tampilan/batch_test.jpg)

### 9.4 Mesin Waktu Lahan
- Tiga sumber citra: simulasi dari data test, foto Sentinel-2 asli (Grünheide, Jerman, 2019 vs 2023), atau unggah sendiri
- Peta kelas per ubin, peta perubahan, tabel "berubah dari apa menjadi apa", dan perkiraan luas (1 ubin = 0,41 km²)

![Mesin Waktu Lahan](docs/tampilan/mesin_waktu_lahan.jpg)

### 9.5 Pembatas: peringatan jika bukan citra satelit

Model hanya mengenal 10 jenis wilayah, jadi gambar apa pun (misalnya foto mobil) tetap dipaksa masuk ke salah satunya, sering dengan keyakinan tinggi. Di pengujian, foto mobil rata-rata ditebak dengan keyakinan **88%**, dan foto wayang bahkan ditebak "Kawasan industri" **100%**. Karena itu, keyakinan model tidak bisa dipakai sebagai pembatas.

**Cara kerja pembatas:**
1. Dari model EffNet-Aug diambil fitur lapisan tengah (`block4c_add` dan `block5c_add`). Lapisan ini masih mengenali bentuk umum seperti tekstur lahan, roda, atau wajah.
2. Fitur 6.000 citra train EuroSAT diringkas menjadi rata-rata tiap kelas beserta sebarannya.
3. Untuk citra baru dihitung **jarak Mahalanobis** ke kelas terdekat. Jika jaraknya lebih jauh dari 99% citra validasi EuroSAT, citra dianggap **bukan citra satelit** dan muncul peringatan.

Ringkasan fitur disimpan di `models/pembatas.npz` (77 KB) dan dibuat dengan `python scripts/buat_pembatas.py`. Pembatas aktif untuk citra yang **diunggah** di Single test, Batch test, dan Mesin Waktu Lahan (peringatan muncul jika ≥30% ubin tidak mirip citra satelit).

**Hasil uji pembatas:**

| Kelompok gambar | Jumlah | Ditandai "bukan citra satelit" |
|---|---:|---:|
| Citra test EuroSAT | 4.010 | 1,6% (salah alarm) |
| Contoh unggahan (`contoh_unggah/`) | 40 | 0% |
| Ubin Sentinel-2 Copernicus 10 m (Grünheide) | 212 | 0–2,5% |
| Foto mobil | 400 | **98,0%** |
| Foto motor | 400 | **98,5%** |
| Foto kuda dan rusa | 400 | **99,8%** |
| Foto tangan (batu-gunting-kertas) | 400 | **100%** |
| Foto wayang | 400 | **99,0%** |
| Warna polos dan noise acak | 60 | **100%** |

Citra satelit dengan pengolahan warna atau skala yang jauh berbeda dari EuroSAT (misalnya mosaik Sentinel-2 cloudless dari s2maps) juga bisa ditandai. Ini wajar, karena pada citra seperti itu tebakan model memang kurang bisa dipercaya.

<table>
  <tr>
    <td align="center" width="50%"><img src="docs/tampilan/peringatan_single.jpg"><br><b>Single test</b>: foto mobil diberi peringatan</td>
    <td align="center" width="50%"><img src="docs/tampilan/peringatan_batch.jpg"><br><b>Batch test</b>: 3 dari 8 gambar ditandai</td>
  </tr>
</table>

### 9.6 Halaman lainnya

<table>
  <tr>
    <td align="center" width="50%"><img src="docs/tampilan/adu_tebak.jpg"><br><b>Adu tebak</b>: mini game melawan model</td>
    <td align="center" width="50%"><img src="docs/tampilan/model_dipakai.jpg"><br><b>Model yang dipakai</b>: alur arsitektur</td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="docs/tampilan/performa_model.jpg"><br><b>Performa model</b>: tabel, confusion matrix, kurva</td>
    <td align="center" width="50%"><img src="docs/tampilan/perbandingan_skenario.jpg"><br><b>Perbandingan skenario</b>: adu 2 model</td>
  </tr>
</table>

Contoh citra untuk dicoba ada di folder [`contoh_unggah/`](contoh_unggah/):
- `1_single_test/`: 1 citra per kelas
- `2_batch_test/`: 30 citra (3 per kelas)
- `3_sebelum_sesudah/`: pasangan citra sebelum & sesudah untuk Mesin Waktu Lahan

Nama file contoh memakai format `Kelas_nomor.jpg`, sehingga dashboard bisa mengenali label aslinya dan menghitung akurasi.

---

## 10. Langkah Instalasi

### 10.1 Prasyarat

- Python 3.12
- [PDM](https://pdm-project.org/) (`pip install pdm`)
- Git
- RAM ±4 GB (GPU tidak wajib; seluruh training proyek ini dilakukan di CPU)

### 10.2 Clone repository

```bash
git clone https://github.com/Marcelasetiawan/UAP_ML_2023-393_Marcela-Setiawan.git
cd UAP_ML_2023-393_Marcela-Setiawan
```

### 10.3 Install dependensi

**Dengan PDM (disarankan):**

```bash
pdm install
```

**Atau dengan pip:**

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / Mac
pip install -r requirements.txt
```

> `requirements.txt` hanya berisi paket untuk menjalankan dashboard (dipakai juga untuk deploy). Untuk menjalankan notebook, pakai `pdm install` karena butuh paket tambahan seperti matplotlib, seaborn, dan scikit-learn.

### 10.4 Model

Keempat model sudah ada di folder `models/` (`cnn_ori.keras`, `cnn_aug.keras`, `effnet_ori.keras`, `effnet_aug.keras`), jadi dashboard bisa langsung dijalankan tanpa training ulang.

### 10.5 Dataset (hanya jika ingin menjalankan notebook training)

Dataset tidak ikut di-upload karena ukurannya besar (±95 MB zip, ±234 MB setelah diekstrak). Notebook akan **mengunduh `EuroSAT_RGB.zip` dari [Zenodo](https://zenodo.org/records/7711810) secara otomatis** jika file belum ada, lalu mengekstraknya. Jika ingin mengunduh manual, letakkan file di:

```
data/raw/EuroSAT_RGB.zip
```

---

## 11. Cara Menjalankan

### 11.1 Dashboard

```bash
pdm run start
```

atau

```bash
pdm run streamlit run src/app.py
```

Jalankan dari folder utama proyek (`UAP_ML_2023-393_Marcela-Setiawan`, agar tema di `.streamlit/config.toml` terbaca), lalu buka http://localhost:8501 di browser.

### 11.2 Cara memakai dashboard

1. **Pilih halaman** di sidebar (Beranda, Single test, Batch test, dan lainnya).
2. **Single test:** pilih model → pilih sumber citra (contoh data test / unggah) → klik **Tebak** → lihat hasil, top-5, dan Grad-CAM.
3. **Batch test:** pilih model → pilih sumber dan jumlah citra → klik **Tebak … citra** → lihat ringkasan dan unduh CSV.
4. **Mesin Waktu Lahan:** pilih sumber citra sebelum & sesudah → lihat peta perubahan.

### 11.3 Notebook

| Notebook | Isi |
|---|---|
| `notebooks/UAP_EuroSAT_Klasifikasi_Citra_Satelit.ipynb` | Notebook utama: load data, EDA, preprocessing, augmentasi, training 4 model, evaluasi, Grad-CAM, simpan model |
| `notebooks/Olah_Copernicus_Sebelum_Sesudah.ipynb` | Mengolah unduhan Sentinel-2 (Copernicus) menjadi citra 10 m/piksel untuk Mesin Waktu Lahan |

Di notebook utama, atur `LATIH_ULANG = False` agar notebook memuat model yang sudah dilatih (tanpa training ulang ±4,4 jam di CPU).

#### 11.3.1 Menjalankan di laptop atau Google Colab

Notebook utama otomatis mendeteksi tempat ia dijalankan:

| | Laptop (VS Code + PDM) | Google Colab |
|---|---|---|
| Folder proyek | folder repo ini (`..` dari `notebooks/`) | `My Drive/UAP` di Google Drive (di-*mount* otomatis) |
| Dataset | `data/raw/EuroSAT_RGB/` | diekstrak ke `/content/EuroSAT_RGB` (lebih cepat) |
| Model & outputs | `models/`, `outputs/` | `My Drive/UAP/models`, `My Drive/UAP/outputs` |
| Hasil split | `data/split/` + `data/EuroSAT_split.zip` | `/content/split`, zip disimpan ke `My Drive/UAP/data/` |

Langkah di Colab:
1. Upload folder repo ke Google Drive sebagai `My Drive/UAP` (minimal `notebooks/`, `models/`, `outputs/`).
2. Buka notebook dengan Colab, lalu pilih *Runtime → Change runtime type → GPU*.
3. *Run all*, lalu izinkan akses Google Drive.

Jika versi TensorFlow di Colab tidak dapat memuat model `.keras`, ubah `LATIH_ULANG = True` untuk melatih ulang dengan GPU Colab.

### 11.4 Contoh kode prediksi

```python
import numpy as np
import keras
from PIL import Image

KELAS = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
         "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]

model = keras.models.load_model("models/effnet_aug.keras", compile=False)

citra = Image.open("contoh_unggah/1_single_test/Forest_1017.jpg").convert("RGB").resize((64, 64))
x = np.asarray(citra, dtype=np.float32)[None]      # (1, 64, 64, 3), nilai 0–255

proba = model.predict(x, verbose=0)[0]
print(f"Kelas: {KELAS[proba.argmax()]} ({proba.max():.2%})")
```

Normalisasi dan resize ke 128×128 sudah ada di dalam model, jadi citra cukup diubah ke 64×64 RGB.

---

## 12. Live Demo

### 12.1 Coba sekarang

Dashboard dapat diakses di: **[TerraWatch di Streamlit Community Cloud](https://terrawatch-eurosat.streamlit.app/)**

### 12.2 Fitur di demo

- Keempat model tersedia
- Single & batch test dengan Grad-CAM
- Peringatan otomatis jika gambar yang diunggah bukan citra satelit
- Mesin Waktu Lahan (deteksi perubahan lahan)
- Mini game Adu tebak
- Tanpa instalasi

Gunakan citra dari folder [`contoh_unggah/`](contoh_unggah/) atau citra satelit 64×64 milikmu sendiri.

---

## 13. Struktur Proyek

```
UAP_ML_2023-393_Marcela-Setiawan/
├── .streamlit/
│   └── config.toml              # tema dashboard
├── contoh_unggah/               # contoh citra untuk dicoba di dashboard
│   ├── 1_single_test/
│   ├── 2_batch_test/
│   └── 3_sebelum_sesudah/
├── data_copernicus/             # unduhan mentah Sentinel-2 L1C (Grünheide)
├── docs/
│   └── tampilan/                # tangkapan layar dashboard untuk README
├── models/
│   ├── cnn_ori.keras
│   ├── cnn_aug.keras
│   ├── effnet_ori.keras
│   ├── effnet_aug.keras
│   ├── pembatas.npz             # ringkasan fitur EuroSAT untuk peringatan "bukan citra satelit"
│   ├── label_map.json           # nomor → nama kelas
│   └── evaluasi.json            # confusion matrix & metrik per kelas
├── notebooks/
│   ├── UAP_EuroSAT_Klasifikasi_Citra_Satelit.ipynb
│   └── Olah_Copernicus_Sebelum_Sesudah.ipynb
├── outputs/                     # grafik, history training, tabel perbandingan
│   ├── gradcam/                 # Grad-CAM per kelas & pada salah prediksi
│   ├── pembagian_data.csv       # daftar citra: train / val / test
│   └── distribusi_split.png     # grafik jumlah & proporsi tiap kelas setelah split
├── scripts/
│   ├── olah_copernicus.py       # versi skrip dari notebook Copernicus
│   └── buat_pembatas.py         # membuat models/pembatas.npz
├── src/
│   ├── app.py                   # entry point Streamlit
│   ├── app_pages/               # 10 halaman dashboard
│   ├── tugas/
│   │   └── citra.py             # logika single & batch test
│   ├── utils/
│   │   ├── info.py              # info kelas, model, dan pembaca hasil evaluasi
│   │   ├── model.py             # muat model, prediksi, Grad-CAM
│   │   ├── dataset.py           # contoh citra & augmentasi
│   │   ├── perubahan.py         # Mesin Waktu Lahan (potong ubin, bandingkan)
│   │   └── tampilan.py          # gaya & komponen tampilan
│   └── assets/                  # logo, gambar kelas, contoh citra test, citra sebelum-sesudah
├── pyproject.toml
├── pdm.lock
├── requirements.txt
└── README.md
```

---

## 14. Teknologi

| Kategori | Yang dipakai |
|---|---|
| Bahasa | ![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python) |
| Deep learning | ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange?logo=tensorflow) ![Keras](https://img.shields.io/badge/Keras-3.16-red?logo=keras) |
| Olah data | NumPy, Pandas, Pillow, scikit-learn |
| Visualisasi | Matplotlib, Seaborn, ECharts (di dashboard) |
| Dashboard | ![Streamlit](https://img.shields.io/badge/Streamlit-1.68-ff4b4b?logo=streamlit) |
| Manajemen paket | ![PDM](https://img.shields.io/badge/PDM-package%20manager-blueviolet) |

---

## 15. Pengembangan Selanjutnya

1. **Memakai 13 band Sentinel-2**, tidak hanya RGB (paper EuroSAT menunjukkan band tambahan bisa menaikkan akurasi).
2. **Menambah data dari wilayah lain** (misalnya Indonesia). EuroSAT hanya berisi wilayah Eropa, sehingga model bisa kurang tepat pada citra dari daerah dengan pola lahan berbeda (*domain shift*).
3. **Ensemble** keempat model (voting) untuk kelas yang sering tertukar.
4. **Menambah epoch** untuk CNN-Ori, karena epoch terbaiknya masih di epoch terakhir (30).
5. **Mencoba arsitektur lain** (ResNet50, MobileNetV2) sebagai pembanding tambahan.
6. **REST API** terpisah agar model bisa dipakai aplikasi lain.

---

## 16. Referensi

### 16.1 Dataset
- Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 12(7), 2217–2226. https://arxiv.org/abs/1709.00029
- Citra sebelum-sesudah: Copernicus Sentinel-2 (Copernicus Browser) dan Sentinel-2 cloudless (https://s2maps.eu, EOX IT Services GmbH, CC BY-NC-SA 4.0). Contains modified Copernicus Sentinel data 2019 dan 2023.

### 16.2 Model dan Metode
- Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019.
- Selvaraju, R. R., dkk. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.

### 16.3 Tools
- Dokumentasi TensorFlow/Keras: https://www.tensorflow.org/
- Dokumentasi Streamlit: https://docs.streamlit.io/

---

## 17. Tautan Proyek

- **Live Demo:** [Streamlit Community Cloud](https://terrawatch-eurosat.streamlit.app/)
- **Repository:** [GitHub](https://github.com/Marcelasetiawan/UAP_ML_2023-393_Marcela-Setiawan)
- **Dataset:** [Zenodo – EuroSAT](https://zenodo.org/records/7711810)

---

## 18. Ringkasan Singkat

<div align="center">

| Metrik | Nilai |
|---|---|
| Akurasi terbaik | **98,18%** (EffNet-Aug) |
| F1 terbaik | **0,9813** (EffNet-Aug) |
| Model dibandingkan | 4 |
| Kelas | 10 |
| Total citra | 26.731 (setelah dibersihkan) |
| Citra test | 4.010 |
| Inferensi | ±1,2 ms (CNN) – ±4,4 ms (EfficientNet) per citra |
| Halaman dashboard | 10 |

</div>
