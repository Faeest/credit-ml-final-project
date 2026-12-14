# Konten Poster Pameran (Untuk Murid Sekolah & Orang Awam)

> **Catatan:** Ini adalah **isi/teks poster** yang ramah pembaca umum (tanpa istilah teknis seperti *ROC-AUC, Brier, StratifiedKFold, OOF*). Desain visual/tata letak dibuat terpisah.
> Untuk versi teknis penilaian kelas, tetap ada di `notes/poster_p14.html`.

---

## 1. Judul & Hook Utama (Bagian Atas)
- **Judul Besar:** **Pinjam Dulu atau Cek Ulang? AI Bantu Saring Risiko Kredit**
- **Subjudul:** Prototipe aplikasi yang membantu petugas kredit menebak apakah calon peminjam berisiko telat bayar bulan depan — dalam hitungan detik.

---

## 2. Masalah Sehari-hari (Kenapa Ini Penting?)
- Bayangkan bank atau koperasi memberi pinjaman ke ribuan orang setiap bulan.
- **Kalau salah meloloskan** orang yang ternyata macet bayar → **uang pinjaman hilang** (rugi besar).
- **Kalau cuma salah curiga** ke orang yang sebenarnya lancar → petugas tinggal **cek berkas sebentar** (rugi kecil).
- Karena itu, butuh alat bantu cepat untuk menyaring mana yang aman, mana yang perlu dicek lagi.

---

## 3. Cara Kerja Aplikasi (3 Langkah Mudah)
1. **Isi 8 Data Dasar:** Masukkan batas kredit, usia, status bayar bulan lalu, jumlah tagihan, dan pembayaran terakhir (dalam **Rupiah**).
2. **AI Menghitung Skor Risiko:** Model belajar dari **30.000 data historis** pemegang kartu kredit untuk melihat pola kebiasaan bayar (terutama riwayat telat bayar & besar tagihan).
3. **Hasil Langsung Keluar:**
   - **Setujui (Hijau):** Risiko rendah (< 15%).
   - **Tinjau Manual (Kuning):** Risiko sedang (15% – 26%) → perlu dicek petugas.
   - **Tolak / Risiko Tinggi (Merah):** Risiko tinggi (> 26%).
   - Disertai **2 alasan utama** kenapa skornya naik atau turun.

---

## 4. Kenapa Batas "Cek Ulang" Dipasang di 15%?
*(Menjawab pertanyaan: kenapa sekitar setengah pengajuan ikut dicek?)*
- **Target utama: jangan sampai kecolongan.**
- Dengan batas **15%**, sekitar **separuh (50,9%) pengajuan** memang masuk antrean cek ulang petugas — hasilnya **8 dari 10 calon penunggak** berhasil ketahuan lebih awal.
- **Biaya salah tandanya:**
  - Dari yang masuk antrean cek ulang, sekitar **2 dari 3 orang sebenarnya lancar bayar**. Tapi biayanya **hanya waktu petugas mengecek ulang** (tidak langsung ditolak).
  - Sebaliknya, meloloskan 1 orang yang gagal bayar jauh lebih mahal karena **uang pinjaman tidak kembali**.

---

## 5. Kata Mereka yang Sudah Mencoba (3 Penguji Umum)
- **Fulla (Mahasiswa Semester 3):** *"Label 'Tinjau manual' dan persentasenya gampang dibaca, langsung kebayang maksudnya."*
- **Pak Purnama (Bapak Kos):** *"Enak karena nominalnya pakai Rupiah, terus tabel dua faktor teratas bikin kelihatan kenapa skornya tinggi."*
- **Hafidz (Mahasiswa S2 Sastra):** *"Jelas ini buat bantu saring awal, bukan langsung nolak orang."*

---

## 6. Penting Diingat! (Etika & Batasan)
- **AI bukan hakim:** Aplikasi ini **hanya alat bantu petugas**, bukan penentu otomatis yang langsung menolak orang.
- **Data lama:** AI dilatih dari data kartu kredit Taiwan tahun 2005, jadi tetap butuh pertimbangan kondisi nyata pemohon saat ini.

---

## 7. Ayo Coba Langsung! (CTA & Info Tim)
- **Coba di HP kamu:** `https://credit.faeest.my.id` *(pasang QR Code di sini)*
- **Kelompok Solid (IF24KB53-A):** Faiz Ramadhan · Dico Havianto · Ahmad Syakir Lathifuddin
- **Kode Sumber:** `github.com/Faeest/credit-ml-final-project`
