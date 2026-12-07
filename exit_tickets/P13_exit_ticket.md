# Exit-ticket Pertemuan 13 — Uji Orang Awam

**Nama:** Faiz Ramadhan · **NIM:** 241111011 · **Kelas:** IF24KB53-A (PM A)
Kelompok Solid. Angka model dari `models/model_meta.json` (Run-All, seed 42).

---

**1) Uji orang awam kelompok Anda: berapa orang (bukan mahasiswa kelas ini) sudah mencoba prototipe, satu bagian yang membingungkan mereka (kutipan kata-katanya), dan apa yang Anda ubah. Kalau belum ada, kapan dan dengan siapa (hubungan dengan Anda, tanpa nama lengkap).**

Belum dilakukan ke penguji luar kelas; rencananya dilaksanakan **malam ini (Senin, 7 Desember 2026) hingga besok (Selasa, 8 Desember 2026)** dengan tiga penguji non-mahasiswa kelas ini: **tetangga saya**, **saudara saya**, dan **rekan kerja non-mahasiswa** (tanpa nama lengkap), masing-masing ~10 menit memakai protokol *think aloud* pada prototipe Streamlit `app.py`. Hasil uji, kutipan kata-kata penguji, dan perbaikan kode yang dilakukan akan langsung diisikan ke tabel Checkpoint 2 sebelum tenggat 13 Desember 2026.

**2) Dari bacaan RL hari ini: mengapa satu angka dari satu seed belum cukup untuk menyimpulkan konfigurasi A lebih baik dari B? Apa padanannya di model proyek kelompok Anda?**

Pada hasil DQN P13, konfigurasi C sempat mencapai skor `241` di seed 42 tetapi jatuh ke `20` di seed 2026 (`144 ± 113`), sehingga satu seed dapat menipu karena variasi acak yang besar. Padanannya di proyek prediksi gagal bayar kartu kredit kami adalah melaporkan evaluasi `StratifiedKFold(5)` pada data latih sebagai rata-rata ± simpangan (Random Forest M2 `0.7861 ± 0.0045` vs baseline LogReg B2 `0.7272 ± 0.0129`) beserta selisih berpasangan per lipatan (`+0.0589`, CI95 `[0.0440, 0.0738]`, p = `0.0004`), bukan satu angka split tunggal.

**3) Bagian yang Anda kerjakan sendiri untuk poster atau model card Pertemuan 14, dan commit apa yang akan Anda dorong ke repositori minggu ini.**

Bagian saya menyusun **poster satu halaman bagian metode** (alur pembersihan data, justifikasi holdout berstrata, serta tabel baseline vs kandidat model), sementara rekan kelompok menyusun *model card* dan naskah demo. Commit yang akan saya dorong ke repositori `Faeest/credit-ml-final-project` minggu ini: `exit_tickets/P13_exit_ticket.md`, penguatan validasi input & log prediksi pada `app.py` beserta perbaikan hasil uji orang awam, pembaruan `notes/CP2_Catatan.pdf`, serta draf `MODEL_CARD.md` dan poster Pertemuan 14.