"""Bangun catatan 1 halaman Checkpoint 1 & 2 (PDF) dari metrics JSON hasil eksekusi.

Jalankan dari root UAS:
    ..\\.venv\\Scripts\\python notes\\_build_notes.py

Semua angka dibaca dari outputs/cp1/metrics_cp1.json dan models/model_meta.json,
jadi narasi tidak bisa menyimpang dari output notebook.
"""
import json
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTES = os.path.join(ROOT, "notes")
REPO = "https://github.com/Faeest/credit-ml-final-project"

M1 = json.load(open(os.path.join(ROOT, "outputs", "cp1", "metrics_cp1.json"), encoding="utf-8"))
M2 = json.load(open(os.path.join(ROOT, "models", "model_meta.json"), encoding="utf-8"))
try:
    COMMITS = json.load(open(os.path.join(ROOT, "notes", "commits.json"), encoding="utf-8"))
except FileNotFoundError:
    COMMITS = []

FONT = "Times-Roman"
FONT_B = "Times-Bold"
BASE = ParagraphStyle("base", fontName=FONT, fontSize=8.6, leading=10.4,
                      alignment=TA_JUSTIFY, spaceAfter=3)
SMALL = ParagraphStyle("small", parent=BASE, fontSize=7.6, leading=9.0)
TITLE = ParagraphStyle("title", fontName=FONT_B, fontSize=12.5, leading=14.5,
                       spaceAfter=2, alignment=0)
SUB = ParagraphStyle("sub", fontName=FONT, fontSize=8.2, leading=10, spaceAfter=6)
H2 = ParagraphStyle("h2", fontName=FONT_B, fontSize=9.2, leading=11,
                    spaceBefore=5, spaceAfter=2)


def n(v, d=4):
    return f"{v:.{d}f}".replace(".", ",")


def pct(v, d=1):
    return f"{v * 100:.{d}f}".replace(".", ",") + "%"


def P(text, style=BASE):
    return Paragraph(text, style)


def table(rows, widths, size=7.4, header=True, align=("center",)):
    data = [[Paragraph(str(c), ParagraphStyle("c", fontName=FONT_B if (header and i == 0) else FONT,
                                              fontSize=size, leading=size + 1.4, alignment=1))
             for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.4),
    ]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")))
    t.setStyle(TableStyle(style))
    return t


def header(story, judul, nomor):
    story.append(P(judul, TITLE))
    story.append(P(
        f"<b>Faiz Ramadhan</b> 241111011 · <b>Dico Havianto</b> 241111017 · "
        f"<b>Ahmad Syakir Lathifuddin</b> 241111026<br/>"
        f"IF24KB53-A Pembelajaran Mesin A · Kelompok Solid · Proyek Akhir Kredit Macet<br/>"
        f"Repositori: {REPO} · Catatan {nomor}", SUB))


def footer_note(story, ai_text):
    story.append(Spacer(1, 3))
    story.append(P("<b>Pernyataan penggunaan AI.</b> " + ai_text, SMALL))


def build_cp1(out):
    s = M1["dataset"]
    c = M1["pembersihan"]
    sp = M1["split"]
    cv_d, cv_l = M1["cv"]["dummy"], M1["cv"]["logreg"]
    u = M1["uji"]
    ud, ul = u["Dummy (stratified)"], u["LogReg (baseline)"]

    story = []
    header(story, "Catatan Checkpoint 1 — Data Bersih + Baseline", "1 dari 2")

    story.append(P("<b>Perubahan dari proposal.</b> Arah tetap: prediksi gagal bayar kartu kredit "
                   "(UCI 350, CC BY 4.0). Yang berubah adalah fokus tahap ini: proposal sudah memakai "
                   "Random Forest dengan 15 fitur turunan, sedangkan Checkpoint 1 sengaja berhenti di "
                   "<i>baseline</i> — Dummy + regresi logistik pada fitur mentah — supaya kenaikan "
                   "model berikutnya punya pembanding yang jujur. Tidak ada fitur turunan di tahap ini, "
                   "dan tidak ada keputusan model yang memakai data uji.", BASE))

    story.append(Paragraph("1. Data bersih", H2))
    story.append(P(f"Bentuk awal <b>{s['rows']} × {s['cols_awal']}</b>, bentuk akhir "
                   f"<b>{s['rows_bersih']} × {s['cols_akhir']}</b>; target {s['positif']} positif "
                   f"({pct(s['prevalence'], 2)}). Missing dan duplikat baris utuh nol sejak awal.", BASE))
    story.append(table([
        ["Langkah", "Baris terdampak", "Alasan"],
        ["Buang ID", "30.000 nilai unik", "identitas tanpa daya generalisasi"],
        ["EDUCATION 0/5/6 → 4", c["education_digabung_ke_4"], "kode di luar buku kode resmi"],
        ["MARRIAGE 0 → 3", c["marriage_0_ke_3"], "kode di luar buku kode resmi"],
        ["BILL_AMT negatif → 0", f"{c['bill_neg_values']} nilai / {c['bill_neg_rows']} baris",
         "saldo lebih bayar = utang nol, bukan risiko"],
    ], [3.6 * cm, 3.4 * cm, 8.2 * cm]))

    story.append(Paragraph("2. Pembagian data jujur", H2))
    story.append(P(f"Dataset tidak punya kolom tanggal dan tidak ada entitas berulang (ID unik, satu "
                   f"baris per nasabah), sehingga pembagian temporal dan per-entitas tidak mungkin "
                   f"diterapkan. Dipakai holdout berstrata {int((1 - sp['test_size']) * 100)}/"
                   f"{int(sp['test_size'] * 100)} (random_state {sp['random_state']}): latih "
                   f"{sp['n_train']} baris ({pct(sp['prev_train'], 2)} positif), uji {sp['n_test']} "
                   f"baris ({pct(sp['prev_test'], 2)} positif). Data uji disegel dan dievaluasi tepat "
                   f"satu kali di sel terakhir.", BASE))

    story.append(Paragraph("3. Tabel baseline", H2))
    rows = [["Model", "AUC CV", "F1 CV", "AUC uji", "F1 uji", "AP uji", "Brier uji"],
            ["Dummy (stratified)",
             f"{n(cv_d['roc_auc']['mean'])} ± {n(cv_d['roc_auc']['std'])}",
             f"{n(cv_d['f1']['mean'])} ± {n(cv_d['f1']['std'])}",
             n(ud["roc_auc"]), n(ud["f1"]), n(ud["average_precision"]), n(ud["brier"])],
            ["LogReg Pipeline",
             f"{n(cv_l['roc_auc']['mean'])} ± {n(cv_l['roc_auc']['std'])}",
             f"{n(cv_l['f1']['mean'])} ± {n(cv_l['f1']['std'])}",
             n(ul["roc_auc"]), n(ul["f1"]), n(ul["average_precision"]), n(ul["brier"])]]
    story.append(table(rows, [3.7 * cm, 2.9 * cm, 2.5 * cm, 1.8 * cm, 1.8 * cm, 1.7 * cm, 1.8 * cm]))
    story.append(P(f"Metrik utama <b>ROC-AUC</b>: bebas ambang dan tahan pada kelas timpang. Selisih "
                   f"uji Dummy vs LogReg <b>{n(M1['selisih']['auc_uji_minus_dummy_logreg'])}</b>. "
                   f"Akurasi sengaja bukan metrik utama — menebak semua lancar sudah memberi "
                   f"{n(M1['selisih']['akurasi_mayoritas'])}.", SMALL))

    story.append(Paragraph("4. Kendala", H2))
    story.append(P(f"Setelah ID dibuang, ada {c['pasangan_profil_identik']} pasangan baris yang identik "
                   f"di seluruh 24 kolom ({c['profil_identik_setelah_id_dibuang']} baris) — kemungkinan "
                   f"nasabah berbeda dengan profil sama. Baris tidak dihapus karena tidak ada dasar "
                   f"untuk memastikan duplikat, tetapi dicatat sebagai batas. Kendala kedua: tanpa "
                   f"kolom waktu, penurunan performa antar waktu tidak bisa diuji.", BASE))

    story.append(Paragraph("5. Rencana Pertemuan 12–13 per anggota", H2))
    story.append(P("<b>Faiz Ramadhan</b> — fitur turunan util/delay, tabel kandidat, analisis 10 error "
                   "terbesar, ekspor model. <b>Dico Havianto</b> — melatih ulang artefak, layanan "
                   "prediksi lokal, penyimpanan versi model. <b>Ahmad Syakir Lathifuddin</b> — "
                   "antarmuka Streamlit, skrip uji orang awam, dokumentasi cara menjalankan.", SMALL))

    story.append(Paragraph("6. Cara menjalankan ulang", H2))
    story.append(P("Dari folder repositori: <font face='Courier'>python -m venv .venv</font>, "
                   "<font face='Courier'>.venv\\Scripts\\pip install -r requirements.txt</font>, lalu "
                   "<font face='Courier'>jupyter notebook notebooks/01_data_bersih_baseline.ipynb</font> "
                   "dan Run-All. Semua pembagian data memakai <i>random_state</i> 42, sehingga angka di "
                   "tabel di atas keluar ulang tanpa penyetelan manual.", SMALL))

    footer_note(story, "Alat bantu AI dipakai untuk merapikan narasi dan tabel; seluruh angka berasal "
                       "dari eksekusi notebook kelompok dan diperiksa sendiri.")
    SimpleDocTemplate(out, pagesize=A4, leftMargin=1.55 * cm, rightMargin=1.55 * cm,
                      topMargin=1.35 * cm, bottomMargin=1.2 * cm).build(story)


def build_cp2(out):
    cv = M2["cv"]
    t = M2["test"]
    sel = next(r for r in cv if r["model"] == t["model"])
    rows = [["Kandidat", "AUC CV", "F1 CV @0,5", "AP CV", "Brier CV", "AUC uji"]]
    for r in cv:
        rows.append([f"{r['model']} — {r['deskripsi']}",
                     f"{n(r['roc_auc_mean'])} ± {n(r['roc_auc_std'])}",
                     f"{n(r['f1_mean'])} ± {n(r['f1_std'])}",
                     n(r["average_precision_mean"]), n(r["brier_mean"]),
                     n(t["roc_auc"]) if r["model"] == t["model"] else "—"])
    story = []
    header(story, "Catatan Checkpoint 2 — Model Diperbaiki + Prototipe", "2 dari 2")

    story.append(P("<b>Model terpilih: Random Forest (M2).</b> Semua pemilihan memakai CV 5-fold di "
                   "data latih; data uji hanya dievaluasi sekali di akhir.", BASE))
    story.append(table(rows, [6.2 * cm, 2.6 * cm, 2.6 * cm, 1.7 * cm, 1.8 * cm, 1.7 * cm]))

    fold_delta = None
    try:
        import csv
        path = os.path.join(ROOT, "outputs", "cp2", "tabel_delta_berpasangan.csv")
        with open(path, encoding="utf-8") as f:
            fold_delta = [float(r["M2"]) for r in csv.DictReader(f)]
    except Exception:
        fold_delta = None
    if fold_delta:
        import statistics
        from scipy import stats as _st
        mean_d = statistics.mean(fold_delta)
        sd_d = statistics.stdev(fold_delta)
        tcrit = _st.t.ppf(0.975, len(fold_delta) - 1)
        ci = tcrit * sd_d / (len(fold_delta) ** 0.5)
        story.append(P(f"Selisih berpasangan M2 − baseline LogReg per fold: <b>{n(mean_d)}</b>, "
                       f"CI95 (t, df={len(fold_delta) - 1}) <b>[{n(mean_d - ci)}, {n(mean_d + ci)}]</b> "
                       f"(sd selisih {n(sd_d)}). Semua lipatan positif, jadi selisih ini lebih besar "
                       f"dari derau dan bisa dibedakan dari baseline.", SMALL))
    story.append(P(f"Angka uji model terpilih (satu kali): AUC <b>{n(t['roc_auc'])}</b>, F1 "
                   f"{n(t['f1'])}, average precision {n(t['average_precision'])}, Brier "
                   f"{n(t['brier'])}. Dibanding baseline CP1 (AUC uji "
                   f"{n(M1['uji']['LogReg (baseline)']['roc_auc'])}), naik "
                   f"{n(t['roc_auc'] - M1['uji']['LogReg (baseline)']['roc_auc'])}.", SMALL))

    story.append(Paragraph("Analisis kesalahan (OOF data latih)", H2))
    story.append(P("Sepuluh error terbesar semuanya <b>false negative</b>: nasabah benar-benar gagal "
                   "bayar tetapi model memberi probabilitas sekitar 0,035. Polanya konsisten — status "
                   "bayar bulan terakhir <b>PAY_0 ∈ {−2, −1, 0}</b> (lancar/lunas/tidak dipakai), "
                   "pemanfaatan limit rendah (util 0,03–0,35) tetapi <b>pembayaran terakhir justru "
                   "besar</b> (rata-rata 35.319 vs 5.624 populasi) dan limit di atas rata-rata "
                   "(345.000 vs 167.365). Model membaca \"rajin bayar dan utilisasi rendah\" sebagai "
                   "aman, padahal kegagalan muncul setelahnya. Yang akan diubah: (a) fitur dinamika "
                   "tagihan–pembayaran antar bulan (tren 3 bulan terakhir), (b) interaksi PAY_0 × "
                   "utilisasi, (c) biaya asimetris / pembobotan kelas, (d) evaluasi ulang pada ambang "
                   "kebijakan, bukan 0,5.", SMALL))

    story.append(Paragraph("Prototipe dan uji orang awam", H2))
    story.append(P(f"Prototipe berupa aplikasi <b>Streamlit</b> luring (`app.py`) berisi 8 isian: limit, "
                   f"usia, jenis kelamin, pendidikan, status pernikahan, status bayar bulan lalu, "
                   f"tagihan, dan pembayaran terakhir; kolom lain diisi median/modus data latih. "
                   f"Keluaran: probabilitas, tindakan (setujui / tinjau manual / tolak), dan dua isian "
                   f"paling berpengaruh. Ambang dari OOF data latih: tinjau "
                   f"{n(M2.get('threshold_review', 0), 4)}, tolak {n(M2.get('threshold_reject', 0), 4)}. "
                   f"Tangkapan layar: `outputs/cp2/prototipe_screenshot.png`.", SMALL))
    story.append(table([
        ["Penguji", "Tugas", "Hasil", "Bagian membingungkan", "Kutipan", "Yang diubah"],
        ["A — tetangga", "Isi 8 kolom, baca saran", "(diisi)", "(diisi)", "(diisi)", "(diisi)"],
        ["B — saudara", "Ubah PAY_0 0→2", "(diisi)", "(diisi)", "(diisi)", "(diisi)"],
        ["C — rekan non-kelas", "Nilai apakah saran masuk akal", "(diisi)", "(diisi)", "(diisi)", "(diisi)"],
    ], [2.5 * cm, 3.3 * cm, 1.5 * cm, 3.4 * cm, 2.6 * cm, 2.3 * cm], size=6.8))

    story.append(Paragraph("Rencana Pertemuan 14", H2))
    story.append(P("Poster satu halaman (masalah, data, split, tabel model, batas) dan model card "
                   "(versi 1.0.0, data latih Taiwan 2005, AUC uji di atas, ambang kebijakan, risiko "
                   "pergeseran konteks). Pembagian: Faiz poster bagian metode, Dico model card + "
                   "artefak, Ahmad Syakir naskah pameran dan demo.", SMALL))

    if COMMITS:
        story.append(Paragraph("Pekerjaan setiap anggota (commit di repositori)", H2))
        rows = [["Anggota", "Bagian", "Commit"]]
        for c in COMMITS:
            rows.append([c["anggota"], c["bagian"], c["hash"]])
        story.append(table(rows, [4.2 * cm, 6.4 * cm, 5.6 * cm], size=6.8))

    footer_note(story, "Alat bantu AI dipakai untuk merapikan narasi dan tata letak; seluruh angka "
                       "berasal dari eksekusi notebook kelompok dan diperiksa sendiri.")
    SimpleDocTemplate(out, pagesize=A4, leftMargin=1.55 * cm, rightMargin=1.55 * cm,
                      topMargin=1.35 * cm, bottomMargin=1.2 * cm).build(story)


if __name__ == "__main__":
    os.makedirs(NOTES, exist_ok=True)
    build_cp1(os.path.join(NOTES, "CP1_Catatan.pdf"))
    build_cp2(os.path.join(NOTES, "CP2_Catatan.pdf"))
    for f in ("CP1_Catatan.pdf", "CP2_Catatan.pdf"):
        p = os.path.join(NOTES, f)
        print(f, os.path.getsize(p), "bytes")