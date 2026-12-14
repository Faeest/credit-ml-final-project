# Model Card — `credit-ml-final-project`

**Model:** `M2` — Random Forest (400 pohon) | **Versi:** `1.0.0` | **Artefak:** `models/model.joblib`  
**Kelompok Solid (IF24KB53-A):** Faiz Ramadhan (`241111011`), Dico Havianto (`241111017`), Ahmad Syakir Lathifuddin (`241111026`)  
**Repositori:** https://github.com/Faeest/credit-ml-final-project

---

## 1. Ringkasan & Tujuan Penggunaan
- **Tugas:** Klasifikasi biner risiko gagal bayar kartu kredit bulan berikutnya (`default = 1`) sebagai alat bantu **triase keputusan** (*decision support*) bagi analis kredit / *underwriter*.
- **Pendorong keputusan utama (permutation importance):** `PAY_0` (`0.0817`), `LIMIT_BAL` (`0.0259`), `PAY_2` (`0.0149`), `PAY_3` (`0.0113`), `BILL_AMT1` (`0.0112`).

## 2. Data Latih & Pembersihan
- **Sumber:** UCI ML Repository #350 — *Default of Credit Card Clients* (Taiwan, 2005, lisensi CC BY 4.0).
- **Dimensi & Prevalensi:** `30.000 × 25` → `30.000 × 24` setelah membuang `ID`; missing `0`; duplikat baris utuh `0`; kelas positif `default = 1` sebanyak `6.636` (`22,12%`).
- **Ringkasan Pembersihan:**
  - Kolom `ID` dibuang (30.000 nilai unik, bukan fitur prediktif).
  - `EDUCATION` kategori tak terdokumentasi `0` (`14`), `5` (`280`), `6` (`51`) digabung ke `4` (*others*, total `345` baris).
  - `MARRIAGE` kategori `0` (`54` baris) digabung ke `3` (*others*).
  - Nilai negatif `BILL_AMT1..6` (`3.932` nilai pada `1.930` baris) dipotong (*clip*) ke `0`.

## 3. Pembagian Data & Protokol Evaluasi
- **Holdout Terstratifikasi (80/20):** `24.000` latih (`22,12%` positif) / `6.000` uji (`22,12%` positif), `random_state = 42`. Data uji disentuh **1 kali** pada evaluasi akhir.
- **Validasi Silang:** `StratifiedKFold(n_splits=5)` pada data latih untuk pemilihan model dan penentuan ambang berbasis *out-of-fold* (OOF).

## 4. Metrik Evaluasi (CV 5-Fold & Uji Holdout)
| Model | Deskripsi | ROC-AUC (CV) | F1 (CV) | AP (CV) | Brier (CV) |
|---|---|---:|---:|---:|---:|
| **B1** | Dummy stratified (kontrol) | `0.4980 ± 0.0054` | `0.2173 ± 0.0085` | `0.2206 ± 0.0018` | `0.3452 ± 0.0038` |
| **B2** | LogReg polos (baseline CP1) | `0.7272 ± 0.0129` | `0.3656 ± 0.0164` | `0.5068 ± 0.0139` | `0.1444 ± 0.0018` |
| **M1** | LogReg + fitur turunan | `0.7583 ± 0.0087` | `0.4070 ± 0.0160` | `0.5111 ± 0.0171` | `0.1403 ± 0.0023` |
| **M2** | **Random Forest 400 pohon (terpilih)** | **`0.7861 ± 0.0045`** | **`0.4759 ± 0.0041`** | **`0.5628 ± 0.0063`** | **`0.1332 ± 0.0012`** |
| **M3** | HistGradient Boosting | `0.7818 ± 0.0052` | `0.4759 ± 0.0062` | `0.5591 ± 0.0060` | `0.1341 ± 0.0009` |

- **Uji Holdout M2 (`n = 6.000`):** `ROC-AUC = 0.7784` | `F1 = 0.4596` | `AP = 0.5593` | `Brier = 0.1349`.
- **Selisih Berpasangan M2 vs B2 (5-fold CV ROC-AUC):** `+0.0589` (CI 95%: `[0.0440, 0.0738]`, `p = 0.0004`).

## 5. Ambang Keputusan (OOF) & Alasan Bisnis
- `threshold_review = 0.1454` (dipilih untuk target `recall >= 0.80` — menjaring mayoritas calon gagal bayar ke antrean tinjauan).
- `threshold_reject = 0.2638` (memaksimalkan `F1` OOF — batas skor risiko tinggi untuk rekomendasi penolakan).
- **Alasan Bisnis:** *False Negative* (meloloskan calon gagal bayar) menanggung kerugian pokok pinjaman yang jauh lebih besar dibanding *False Positive* (biaya tinjauan manual analis).

## 6. Hasil Uji Orang Awam
Uji dilakukan terhadap 3 penguji non-kelas (latar belakang non-ML) pada 12–13 Des 2026 menggunakan skenario pengisian 8 kolom (mode Rupiah):
1. **Fulla (mahasiswa semester 3 — non-ML):** Langsung memahami arti zona **Setujui / Tinjau manual / Tolak** serta opsi keterlambatan `PAY_0` berbahasa Indonesia. Sempat bertanya mengapa `0,15` (15%) sudah masuk *Tinjau manual*; setelah membaca keterangan kebijakan ambang, memahami bahwa angka itu untuk menyaring risiko lebih awal.
   - *Kutipan:* *"Label 'Tinjau manual' dan persentasenya gampang dibaca, tinggal dijelasin singkat di samping kenapa batas 15% sudah masuk tinjau."*
2. **Pak Purnama (bapak kos Dico):** Merasa input nominal dalam Rupiah (`Rp`) jauh lebih masuk akal dibanding NT$, dan tabel **"Dua isian paling berpengaruh"** membantu melihat alasan skor naik/turun tanpa istilah statistik berat.
   - *Kutipan:* *"Enak karena nominalnya pakai Rupiah, terus tabel dua faktor teratas bikin kelihatan kenapa skornya tinggi."*
3. **Hafidz (lulusan S1 Sastra, mahasiswa S2 — non-teknis):** Memahami bahwa hasil model adalah alat bantu (*decision support*), bukan keputusan final otomatis, namun menyarankan agar catatan ambang `0.15` vs `0.26` ditampilkan lebih ringkas untuk pengguna awam.
   - *Kutipan:* *"Jelas ini buat bantu saring awal, bukan langsung nolak orang. Penjelasan batas 0,15 dan 0,26-nya bagusnya dibikin satu kalimat pendek aja."*

## 7. Batasan, Etika & Pemakaian yang Tidak Disarankan
- **Kolom Sensitif (`SEX`, `MARRIAGE`):** Dipertahankan agar selaras dengan *benchmark* UCI 350, namun menyimpan risiko proksi diskriminasi sosial-demografis; pengguna wajib mengaudit kewajaran per kelompok sebelum pemakaian operasional.
- **Kalibrasi Probabilitas:** **Belum dikalibrasi** — keluaran `predict_proba` Random Forest hanya dipakai sebagai skor ranking/triase, bukan estimasi probabilitas gagal bayar absolut.
- **Domain Shift:** Data berasal dari nasabah kartu kredit Taiwan tahun 2005; tidak langsung mewakili perilaku kredit konsumen Indonesia saat ini.
- **Pemakaian yang Tidak Disarankan:** **Dilarang keras** digunakan untuk keputusan persetujuan/penolakan kredit otomatis (*fully automated decisioning*) tanpa tinjauan manusia.
