# credit-ml-final-project

UAS Machine Learning - Credit Scoring Final Project: memprediksi probabilitas gagal bayar
(default) kartu kredit dan menyajikannya sebagai prototipe penyaring risiko berbasis
Streamlit.

## Topik

- Prediksi **credit default** (klasifikasi biner tidak seimbang) pada data kartu kredit.
- Praktik pipeline scikit-learn: prapemrosesan, encoding, scaling, tanpa kebocoran data.
- Metrik evaluasi yang sadar kelas minoritas: ROC-AUC, PR-AUC, confusion matrix, biaya FN vs FP.
- Pemilihan model + hyperparameter tuning, ensemble, dan **kalibrasi probabilitas**.
- **Penentuan ambang keputusan** (threshold) sebagai kebijakan risiko, bukan kebenaran statistik.
- Interpretasi lokal sederhana (satu kode untuk kolom berkode, ±10% untuk nominal) untuk menjelaskan dua isian paling berpengaruh.
- Etika dan keterbatasan: atribut SEX/MARRIAGE/EDUCATION sebagai proksi, data lama, bukan keputusan otomatis.

## Dataset

- **Nama**: Default of Credit Card Clients (ID 350), Yeh & Lien (2009).
- **Sumber**: UCI Machine Learning Repository - <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>
- **Lisensi**: CC BY 4.0.
- **Isi**: 30.000 pemegang kartu di Taiwan (April-September 2005), 23 fitur
  (`LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`, `PAY_0..PAY_6`,
  `BILL_AMT1..6`, `PAY_AMT1..6`), target `default payment next month`.
- Salinan lokal: `data/UCI_Credit_Card.csv`.

## Struktur repositori

```
UAS/
├── app.py                      # prototipe Streamlit (UI + fungsi murni)
├── README.md
├── requirements.txt
├── data/
│   └── UCI_Credit_Card.csv     # dataset mentah UCI 350
├── models/
│   ├── model.joblib            # artefak model (dibuat notebook CP2)
│   └── model_meta.json         # CV, uji, ambang, driver
├── notebooks/
│   ├── 01_data_bersih_baseline.ipynb
│   └── 02_model_diperbaiki_prototipe.ipynb
├── notes/
│   ├── CP1_Catatan.pdf
│   ├── CP2_Catatan.pdf
│   └── _build_notes.py         # generator catatan 1 halaman
├── outputs/
│   ├── cp1/                    # tabel CV/uji, metrics_cp1.json, gambar
│   └── cp2/                    # tabel CV/error/threshold, gambar, tangkapan layar
└── exit_tickets/
    ├── P11_exit_ticket.md
    └── P12_exit_ticket.md
```

## Cara menjalankan

Semua perintah dijalankan dari direktori `UAS/`. Virtualenv proyek ada di `../.venv`
(dikelola `uv`, tanpa `pip`).

1. Pasang dependensi jika belum ada:

   ```powershell
   uv pip install -r requirements.txt --python ..\.venv\Scripts\python.exe
   ```

2. Jalankan ulang notebook (Checkpoint 1 lalu Checkpoint 2) untuk mereproduksi angka
   dan artefak model:

   ```powershell
   ..\.venv\Scripts\python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ml-kuliah "notebooks/01_data_bersih_baseline.ipynb"
   ..\.venv\Scripts\python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ml-kuliah "notebooks/02_model_diperbaiki_prototipe.ipynb"
   ```

   Notebook 02 menghasilkan `models/model.joblib` berisi `pipeline`, `features`,
   `defaults`, `version`, `threshold_review`, `threshold_reject`.

3. Jalankan prototipe:

   ```powershell
   ..\.venv\Scripts\streamlit run app.py
   ```

   Model dibaca dari `models/model.joblib`; set variabel lingkungan `MODEL_PATH`
   untuk menunjuk file lain. Aplikasi berjalan offline (tanpa API, tanpa telemetry).

4. Buka `http://localhost:8501`, isi 8 isian pada formulir, lalu tekan **Hitung risiko**.

5. Bangun ulang catatan 1 halaman (opsional):

   ```powershell
   ..\.venv\Scripts\python notes\_build_notes.py
   ```

## Tangkapan layar prototipe

![Prototipe penyaring risiko kartu kredit](outputs/cp2/prototipe_screenshot.png)

## Hasil

<!-- HASIL-OTOMATIS -->
Semua angka dari eksekusi notebook (seed 42); detail di `outputs/cp1/metrics_cp1.json` dan
`models/model_meta.json`.

| Tahap | Model | ROC-AUC CV | F1 CV @0,5 | ROC-AUC uji | F1 uji |
|---|---|---|---|---|---|
| CP1 | Dummy (stratified) | 0.4980 ± 0.0054 | 0.2173 ± 0.0085 | 0.4951 | 0.2126 |
| CP1 | LogReg Pipeline | 0.7272 ± 0.0129 | 0.3656 ± 0.0164 | 0.7101 | 0.3621 |
| CP2 | M1 LogReg + fitur turunan | 0.7583 ± 0.0087 | 0.4070 ± 0.0160 | — | — |
| CP2 | **M2 Random Forest (terpilih)** | **0.7861 ± 0.0045** | **0.4759 ± 0.0041** | **0.7784** | **0.4596** |
| CP2 | M3 HistGradientBoosting | 0.7818 ± 0.0052 | 0.4759 ± 0.0062 | — | — |

- Metrik utama **ROC-AUC**; akurasi tidak dipakai (menebak semua lancar sudah 0.7788).
- Selisih berpasangan M2 − baseline LogReg: **+0.0589**, CI95 (t, df=4) **[0.0440, 0.0738]**, p = 0.0004.
- Data uji disentuh **tepat satu kali** per checkpoint.
- Ambang kebijakan dari OOF latih: tinjau **0.1454** (recall 0.800), tolak **0.2638** (F1-maks).
- Model versi 1.0.0; artefak `models/model.joblib`.
<!-- /HASIL-OTOMATIS -->

## Catatan keterbatasan

- Data pelatihan berasal dari Taiwan tahun 2005; distribusi perilaku kredit sudah bergeser.
- Ambang `threshold_review` dan `threshold_reject` adalah **setelan kebijakan**, bukan kebenaran mutlak;
  ubah hanya bersama perhitungan dampaknya pada data validasi.
- Prototipe ini alat bantu penyaringan awal, bukan keputusan kredit otomatis.

## Kontrak data, log, dan etika

- **Kontrak dan validasi input (8 isian)**: `validate()` di `app.py` memeriksa seluruh 8 isian
  sebelum inferensi: `LIMIT_BAL` (`(0, 1.000.000]`), `AGE` (bilangan bulat `18..100`), `SEX`
  (bilangan bulat `{1, 2}`), `EDUCATION` (bilangan bulat `{1, 2, 3, 4}`), `MARRIAGE` (bilangan
  bulat `{1, 2, 3}`), `PAY_0` (bilangan bulat `-2..8`), `BILL_AMT1` (`[0, 1.000.000]`), dan
  `PAY_AMT1` (`[0, 1.000.000]`). Kolom UCI 350 lain yang tidak diisi di formulir diisi dengan
  nilai default dari artefak model.
- **Log prediksi lokal aman-privasi**: setiap prediksi dari UI mencatat satu baris JSON ke
  `logs/prediksi.jsonl` (dapat diarahkan lewat `PRED_LOG_PATH`; diabaikan di `.gitignore`) yang
  hanya berisi `timestamp` (UTC ISO-8601), `model_version`, `probability`, dan `decision` — tanpa
  data mentah pemohon atau PII. Kegagalan penulisan log (`OSError`) tidak menghentikan UI.
- **Pertimbangan etika (`SEX`, `MARRIAGE`)**: kolom sensitif `SEX` dan `MARRIAGE` tetap
  disertakan agar fitur masukan konsisten dengan dataset tolok ukur UCI 350 (2005), namun
  ditandai sebagai atribut berisiko proksi yang memerlukan peninjauan manusia dan tidak boleh
  dipakai sebagai dasar penolakan otomatis.
