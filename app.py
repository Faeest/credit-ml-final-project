"""Prototipe penyaring risiko kartu kredit (UAS Machine Learning).

Jalankan:  streamlit run app.py

Logika inti (build_row, predict, drivers, decide, validate) sengaja dibuat
fungsi murni tanpa panggilan Streamlit supaya bisa diuji headless.
Model dibaca dari models/model.joblib (bisa dioverride lewat env MODEL_PATH).
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

DEFAULT_MODEL_PATH = str(Path(__file__).with_name("models") / "model.joblib")

FORM_FIELDS = [
    "LIMIT_BAL",
    "AGE",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "PAY_0",
    "BILL_AMT1",
    "PAY_AMT1",
]

FIELD_LABELS = {
    "LIMIT_BAL": "Batas kredit (LIMIT_BAL)",
    "AGE": "Usia (AGE)",
    "SEX": "Jenis kelamin (SEX)",
    "EDUCATION": "Pendidikan (EDUCATION)",
    "MARRIAGE": "Status pernikahan (MARRIAGE)",
    "PAY_0": "Riwayat bayar bulan terakhir (PAY_0)",
    "BILL_AMT1": "Tagihan terakhir (BILL_AMT1)",
    "PAY_AMT1": "Pembayaran terakhir (PAY_AMT1)",
}

FIELD_RANGES = {
    "LIMIT_BAL": (0, 1_000_000),
    "AGE": (18, 100),
    "SEX": (1, 2),
    "EDUCATION": (1, 4),
    "MARRIAGE": (1, 3),
    "PAY_0": (-2, 8),
    "BILL_AMT1": (0, 1_000_000),
    "PAY_AMT1": (0, 1_000_000),
}

# Isian yang nilainya kode kategori, bukan besaran nominal.
CODE_FIELDS = ("SEX", "EDUCATION", "MARRIAGE", "PAY_0")

PAY_0_HELP = (
    "-2 = kartu tidak dipakai bulan itu; -1 = lunas; 0 = hanya bayar minimum; "
    "1..8 = jumlah bulan tunggakan."
)

DISCLAIMER = (
    "Data pelatihan berasal dari pemegang kartu di Taiwan tahun 2005. Model ini "
    "hanya alat bantu penyaringan awal, bukan keputusan otomatis. Keputusan "
    "kredit tetap diambil analis dengan mempertimbangkan dokumen dan konteks "
    "pemohon."
)


# ---------------------------------------------------------------- model I/O ---
def model_path() -> Path:
    """Lokasi artefak model; env MODEL_PATH menang (dipakai untuk pengujian)."""
    return Path(os.environ.get("MODEL_PATH") or DEFAULT_MODEL_PATH)


def load_artifact(path: str | os.PathLike) -> dict:
    """Muat artefak tanpa cache Streamlit (dipakai juga oleh pengujian headless)."""
    with open(path, "rb") as fh:
        artifact = joblib.load(fh)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError("Artefak model tidak sesuai kontrak (butuh dict berisi 'pipeline').")
    return artifact


@st.cache_resource(show_spinner=False)
def get_artifact(path: str) -> dict:
    return load_artifact(path)


# ------------------------------------------------------------- pure helpers ---
def validate(values: dict) -> list[str]:
    """Kembalikan pesan galat per isian yang tidak masuk akal (kosong = valid)."""
    errors: list[str] = []

    limit_bal = _num(values.get("LIMIT_BAL"))
    if limit_bal is None or limit_bal <= 0:
        errors.append(
            f"Batas kredit (LIMIT_BAL) harus lebih besar dari 0; nilai sekarang {values.get('LIMIT_BAL')}."
        )
    elif limit_bal > FIELD_RANGES["LIMIT_BAL"][1]:
        errors.append(
            "Batas kredit (LIMIT_BAL) di luar jangkauan data pelatihan (maksimal 1.000.000); "
            f"nilai sekarang {values.get('LIMIT_BAL')}."
        )

    age = _num(values.get("AGE"))
    if age is None or not 18 <= age <= 100:
        errors.append(
            f"Usia (AGE) harus di antara 18 dan 100 tahun; nilai sekarang {values.get('AGE')}."
        )

    pay_0 = _num(values.get("PAY_0"))
    if pay_0 is None or not -2 <= pay_0 <= 8:
        errors.append(
            "Riwayat bayar bulan terakhir (PAY_0) harus di antara -2 dan 8 "
            f"(jumlah bulan tunggakan); nilai sekarang {values.get('PAY_0')}."
        )

    return errors


def build_row(values: dict, features: list[str], defaults: dict) -> pd.DataFrame:
    """Satu baris fitur sesuai urutan `features`; kolom tak diisi diambil dari `defaults`."""
    merged = {col: defaults.get(col, 0) for col in features}
    for col, value in values.items():
        if col in merged:
            merged[col] = value
    row = pd.DataFrame([merged], columns=list(features))
    return row.apply(pd.to_numeric, errors="coerce")


def predict(artifact: dict, values: dict) -> float:
    """Probabilitas gagal bayar (default) untuk satu pemohon."""
    row = build_row(values, artifact["features"], artifact.get("defaults", {}))
    proba = artifact["pipeline"].predict_proba(row)[0]
    classes = list(getattr(artifact["pipeline"], "classes_", [0, 1]))
    idx = classes.index(1) if 1 in classes else len(classes) - 1
    return float(proba[idx])


def decide(p: float, threshold_review: float, threshold_reject: float) -> str:
    """Label kebijakan dari ambang batas (ambang = kebijakan, bukan kebenaran)."""
    if p < threshold_review:
        return "Setujui"
    if p < threshold_reject:
        return "Tinjau manual"
    return "Turunkan limit / tolak"


def drivers(artifact: dict, values: dict, top_n: int = 2) -> list[dict]:
    """Top-N isian paling berpengaruh: geser tiap isian +/-10%, ambil delta terbesar.

    ponytail: heuristik deterministik ini pengganti SHAP. Ganti ke
    shap.TreeExplainer/LinearExplainer kalau skripsi butuh atribusi eksak.
    Nilai 0 tidak bergeser (0 * 1.1 == 0), jadi isian bernilai nol dilaporkan
    "tidak berpengaruh" apa adanya.
    """
    base_values = {**artifact.get("defaults", {}), **values}
    base = predict(artifact, base_values)
    scored: list[dict] = []
    # Isian berkode (SEX/EDUCATION/MARRIAGE/PAY_0) digeser satu kode; isian
    # nominal digeser +/-10%. Perkalian 10% pada kode bulat akan dibulatkan
    # kembali sehingga PAY_0 tampak "tidak berpengaruh".
    for field in FORM_FIELDS:
        current = float(base_values.get(field, 0))
        low, high = FIELD_RANGES[field]
        deltas: list[float] = []
        for step in (1.0, -1.0):
            trial = dict(base_values)
            if field in CODE_FIELDS:
                trial[field] = min(max(current + step, low), high)
            else:
                trial[field] = min(max(current * (1 + 0.1 * step), low), high)
            deltas.append(predict(artifact, trial) - base)
        delta = max(deltas, key=abs)
        if delta > 0:
            direction = "menaikkan risiko"
        elif delta < 0:
            direction = "menurunkan risiko"
        else:
            direction = "tidak berpengaruh"
        scored.append(
            {"field": field, "label": FIELD_LABELS[field], "delta": delta, "direction": direction}
        )

    scored.sort(key=lambda item: abs(item["delta"]), reverse=True)
    return scored[:top_n]


def _num(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------------- UI ---
def main() -> None:
    st.set_page_config(page_title="Penyaring Risiko Kartu Kredit", layout="wide")

    st.title("Penyaring Risiko Kartu Kredit")
    st.caption("Prototipe UAS Machine Learning - prediksi probabilitas gagal bayar pemohon.")

    path = model_path()
    if not path.exists():
        st.error(
            f"Model tidak ditemukan di `{path}`. Jalankan notebook CP2 "
            "(`notebooks/`) untuk membuat `models/model.joblib`, lalu muat ulang halaman ini."
        )
        st.stop()

    try:
        artifact = get_artifact(str(path))
    except Exception as exc:  # artefak rusak / versi sklearn tak cocok
        st.error(
            f"Model di `{path}` gagal dimuat ({exc}). Jalankan ulang notebook CP2 "
            "untuk membuat artefak yang valid."
        )
        st.stop()

    defaults = artifact.get("defaults", {})
    threshold_review = float(artifact.get("threshold_review", 0.15))
    threshold_reject = float(artifact.get("threshold_reject", 0.35))

    st.caption(f"Versi model: `{artifact.get('version', 'tidak diketahui')}`")

    with st.form("form_pemohon"):
        col1, col2 = st.columns(2)

        limit_bal = col1.number_input(
            "Batas kredit (LIMIT_BAL)",
            min_value=10_000,
            max_value=1_000_000,
            value=50_000,
            step=10_000,
            help="Plafon kredit dalam NT$ (dolar Taiwan).",
        )
        age = col2.number_input("Usia (AGE)", min_value=18, max_value=100, value=35, step=1)

        sex = col1.selectbox(
            "Jenis kelamin (SEX)",
            options=[1, 2],
            format_func=lambda v: "1 = Laki-laki" if v == 1 else "2 = Perempuan",
        )
        education = col2.selectbox(
            "Pendidikan (EDUCATION)",
            options=[1, 2, 3, 4],
            format_func=lambda v: {
                1: "1 = S3 (pascasarjana)",
                2: "2 = S1 (universitas)",
                3: "3 = SMA",
                4: "4 = Lainnya",
            }[v],
        )

        marriage = col1.selectbox(
            "Status pernikahan (MARRIAGE)",
            options=[1, 2, 3],
            format_func=lambda v: {1: "1 = Menikah", 2: "2 = Lajang", 3: "3 = Lainnya"}[v],
        )
        pay_0 = col2.selectbox(
            "Riwayat bayar bulan terakhir (PAY_0)",
            options=list(range(-2, 9)),
            index=2,
            help=PAY_0_HELP,
        )

        bill_amt1 = col1.number_input(
            "Tagihan terakhir (BILL_AMT1)",
            min_value=0,
            max_value=1_000_000,
            value=int(defaults.get("BILL_AMT1", 0)),
            step=1_000,
            help="Sisa tagihan bulan terakhir (NT$).",
        )
        pay_amt1 = col2.number_input(
            "Pembayaran terakhir (PAY_AMT1)",
            min_value=0,
            max_value=1_000_000,
            value=int(defaults.get("PAY_AMT1", 0)),
            step=1_000,
            help="Nominal yang dibayar bulan terakhir (NT$).",
        )

        submitted = st.form_submit_button("Hitung risiko", type="primary")

    if submitted:
        values = {
            "LIMIT_BAL": limit_bal,
            "AGE": age,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "PAY_0": pay_0,
            "BILL_AMT1": bill_amt1,
            "PAY_AMT1": pay_amt1,
        }

        errors = validate(values)
        for message in errors:
            st.error(message)
        if errors:
            return

        p = predict(artifact, values)
        action = decide(p, threshold_review, threshold_reject)

        metric_col, action_col = st.columns([1, 2])
        with metric_col:
            st.metric("Probabilitas gagal bayar", f"{p * 100:.1f}%")
        with action_col:
            if action == "Setujui":
                st.success(f"Keputusan: **{action}**")
            elif action == "Tinjau manual":
                st.warning(f"Keputusan: **{action}**")
            else:
                st.error(f"Keputusan: **{action}**")

        st.caption(
            "Ambang keputusan adalah setelan kebijakan bisnis, bukan kebenaran mutlak: "
            f"`threshold_review` = {threshold_review:.2f} dan "
            f"`threshold_reject` = {threshold_reject:.2f}. Ubah angkanya bila kebijakan "
            "risiko berubah, dan hitung ulang dampaknya terhadap data validasi."
        )

        st.subheader("Dua isian paling berpengaruh")
        top = drivers(artifact, values)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Isian": item["label"],
                        "Arah": item["direction"],
                        "Perubahan probabilitas": f"{item['delta'] * 100:+.1f} poin persen",
                    }
                    for item in top
                ]
            ),
            hide_index=True,
        )
        st.caption(
            "Diukur dengan menggeser tiap isian: kolom berkode (jenis kelamin, pendidikan, "
            "status pernikahan, status bayar) digeser satu kode, kolom nominal digeser +/-10%, "
            "lalu dilihat perubahan probabilitasnya. Ini heuristik lokal, bukan atribusi eksak."
        )

        with st.expander("Tabel input lengkap (8 isian + nilai default)"):
            st.dataframe(build_row(values, artifact["features"], defaults), hide_index=True)

    st.divider()
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
