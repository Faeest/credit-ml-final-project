# Exit-ticket Pertemuan 11 — Data Bersih + Baseline

**Nama:** Faiz Ramadhan · **NIM:** 241111011 · **Kelas:** IF24KB53-A (PM A)
Kelompok Solid. Semua angka dari `notebooks/01_data_bersih_baseline.ipynb` (Run-All, seed 42) → `outputs/cp1/metrics_cp1.json`.

---

**1) Data kelompok Anda: `df.shape` sebelum dan sesudah dibersihkan, dan satu keputusan pembersihan beserta alasannya.**

Data kelompok saya **30.000 × 25** sebelum dibersihkan dan **30.000 × 24** sesudahnya. Keputusan pembersihan yang paling berdampak: **3.932 nilai `BILL_AMT1`–`BILL_AMT6` yang negatif (tersebar di 1.930 baris) dipotong ke 0**, karena tagihan negatif berarti nasabah kelebihan bayar sehingga utangnya nol — kalau dibiarkan, model bisa memperlakukan "saldo lebih bayar" sebagai sinyal risiko padahal artinya sebaliknya. Selain itu `ID` saya buang (identitas, 30.000 nilai unik, nol daya generalisasi) dan kode tidak terdokumentasi `EDUCATION` 0/5/6 serta `MARRIAGE` 0 digabung ke kategori "lainnya".

**2) Baseline kelompok Anda: model Dummy dan model sederhana apa, metrik utamanya apa, dan berapa angkanya di data uji?**

Baseline saya **DummyClassifier (stratified)** dan **Logistic Regression di dalam Pipeline** (one-hot untuk SEX/EDUCATION/MARRIAGE + standardisasi untuk numerik), metrik utama **ROC-AUC** karena bebas ambang dan tahan pada kelas positif 22,12%. Di data uji Dummy dapat **ROC-AUC 0.4951** (setara tebak acak) dan LogReg **0.7101**, sementara di CV LogReg **0.7272 ± 0.0129** — selisih Dummy vs LogReg **0.2150** di uji. Akurasi tidak saya jadikan metrik utama: menebak "semua lancar" sudah memberi **0.7788**.

**3) Bagian yang Anda kerjakan sendiri sampai Pertemuan 12, dan commit apa yang akan Anda dorong ke repositori minggu ini.**

Bagian saya seluruh notebook pembersihan data, justifikasi pembagian data, dan tabel baseline, termasuk memastikan data uji hanya disentuh satu kali di sel terakhir. Commit yang saya dorong minggu ini: `notebooks/01_data_bersih_baseline.ipynb` beserta `outputs/cp1/` (metrics JSON, `tabel_cv_baseline.csv`, `tabel_baseline.csv`, dua gambar), lalu lanjut `notebooks/02_model_diperbaiki_prototipe.ipynb` untuk model yang diperbaiki.