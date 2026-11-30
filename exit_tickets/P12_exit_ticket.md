# Exit-ticket Pertemuan 12 — Model Diperbaiki + Prototipe

**Nama:** Faiz Ramadhan · **NIM:** 241111011 · **Kelas:** IF24KB53-A (PM A)
Kelompok Solid. Angka dari `notebooks/02_model_diperbaiki_prototipe.ipynb` + `models/model_meta.json` (Run-All, seed 42).

---

**1) Model terbaik kelompok Anda saat ini dan baseline-nya: metrik utama hasil CV (rata-rata dan simpangan) keduanya. Apakah selisihnya lebih besar dari simpangan? Kalau data Anda berurutan waktu, pembagian apa yang Anda pakai?**

Model terbaik **Random Forest 400 pohon (M2)**: **ROC-AUC CV 0.7861 ± 0.0045**, baseline **LogReg polos (B2) 0.7272 ± 0.0129** — selisih **+0.0589**, jauh lebih besar dari simpangan keduanya, bahkan dari `mean − std` → `mean + std`. Saya cek berpasangan per lipatan (bukan membandingkan std dua model): delta **+0.0589**, CI95 t **[+0.0440, +0.0738]**, p = **0.0004**, dan kelima lipatan positif — jadi ini bukan derau. Data saya **tidak berurutan waktu** (tidak ada kolom tanggal, ID unik per nasabah), jadi yang saya pakai holdout berstrata 80/20 dan CV `StratifiedKFold(5)`; kalau ada kolom tanggal, saya akan memakai pembagian temporal (latih = periode lama, uji = periode terbaru) dan bukan CV acak.

**2) Prototipe kelompok Anda: bentuknya apa, apa yang diisi pengguna, dan siapa tiga orang awam yang akan mencobanya?**

Prototipe berupa **aplikasi Streamlit luring** (`app.py`) yang memuat `models/model.joblib` versi 1.0.0. Pengguna mengisi **8 kolom**: limit kredit, usia, jenis kelamin, pendidikan, status pernikahan, status bayar bulan terakhir, tagihan terakhir, dan pembayaran terakhir — sisanya diisi median/modus data latih, lalu keluar probabilitas, tindakan (setujui / tinjau manual / tolak), dan dua isian paling berpengaruh. Tiga penguji awam di luar kelas: **tetangga saya**, **saudara saya**, dan **rekan kerja non-mahasiswa** (nama lengkap tidak dicantumkan); hasil uji masuk tabel checkpoint, belum saya klaim sebelum benar-benar dijalankan.

**3) Bagian yang Anda kerjakan sendiri sampai Pertemuan 13, dan commit apa yang akan Anda dorong ke repositori minggu ini?**

Bagian saya: fitur turunan (utilisasi limit, rasio bayar, hitungan tunggakan), tabel 5 kandidat dengan CV, uji berpasangan, analisis 10 error terbesar dari OOF, dan ekspor artefak model. Commit yang saya dorong: `notebooks/02_model_diperbaiki_prototipe.ipynb`, `models/model.joblib` + `model_meta.json`, `outputs/cp2/` (tabel CV, error, threshold, gambar), dan `app.py` bersama README — lalu catatan 1 halaman Checkpoint 2 berisi tautan repo, tabel model, dan tabel uji orang awam.