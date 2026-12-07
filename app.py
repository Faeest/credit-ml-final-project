"""Prototipe penyaring risiko kartu kredit (UAS Machine Learning).

Jalankan:  streamlit run app.py

Logika inti (build_row, predict, drivers, decide, validate, log_prediction) sengaja dibuat
fungsi murni tanpa panggilan Streamlit supaya bisa diuji headless.
Model dibaca dari models/model.joblib (bisa dioverride lewat env MODEL_PATH).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

DEFAULT_MODEL_PATH = str(Path(__file__).with_name("models") / "model.joblib")
IDR_PER_NTD = 500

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

PAY_0_LABELS = {
    -2: "Kartu tidak dipakai bulan lalu (tanpa tagihan)",
    -1: "Bayar lunas tepat waktu",
    0: "Bayar minimum / dicicil (lancar)",
    **{n: f"Telat bayar {n} bulan" for n in range(1, 8)},
    8: "Telat bayar 8 bulan atau lebih",
}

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
_INT_CHOICES = {
    "SEX": (1, 2),
    "EDUCATION": (1, 2, 3, 4),
    "MARRIAGE": (1, 2, 3),
}
_INT_RANGES = {
    "AGE": FIELD_RANGES["AGE"],
    "PAY_0": FIELD_RANGES["PAY_0"],
}
_NOMINAL_RANGES = ("BILL_AMT1", "PAY_AMT1")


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

    for field, (low, high) in _INT_RANGES.items():
        val = _num(values.get(field))
        if val is None or not val.is_integer() or not low <= val <= high:
            errors.append(
                f"{FIELD_LABELS[field]} harus bilangan bulat di antara {low} dan {high}; "
                f"nilai sekarang {values.get(field)}."
            )

    for field, choices in _INT_CHOICES.items():
        val = _num(values.get(field))
        if val is None or not val.is_integer() or int(val) not in choices:
            errors.append(
                f"{FIELD_LABELS[field]} harus bilangan bulat dalam {choices}; "
                f"nilai sekarang {values.get(field)}."
            )

    for field in _NOMINAL_RANGES:
        low, high = FIELD_RANGES[field]
        val = _num(values.get(field))
        if val is None or not low <= val <= high:
            errors.append(
                f"{FIELD_LABELS[field]} harus di antara {low} dan {high:,}; ".replace(",", ".")
                + f"nilai sekarang {values.get(field)}."
            )

    return errors


def log_prediction(
    p: float,
    decision: str,
    version: str,
    log_path: Path | None = None,
) -> Path:
    """Catat ringkasan prediksi ke JSONL lokal tanpa input mentah / PII."""
    if log_path is not None:
        target = Path(log_path)
    elif os.environ.get("PRED_LOG_PATH"):
        target = Path(os.environ["PRED_LOG_PATH"])
    else:
        target = Path(__file__).with_name("logs") / "prediksi.jsonl"

    target.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": version,
        "probability": round(float(p), 6),
        "decision": decision,
    }
    with open(target, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return target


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


def idr_to_ntd(amount_idr: float, rate: float = 500.0) -> float:
    """Konversi nominal Rupiah (IDR) ke Dolar Taiwan (NT$) untuk input model."""
    return float(amount_idr) / float(rate)


def _format_thousands(amount: float) -> str:
    return f"{round(float(amount)):,}".replace(",", ".")


def format_idr(amount: float) -> str:
    """Format nominal Rupiah dengan pemisah ribuan titik (contoh: 'Rp 25.000.000')."""
    return f"Rp {_format_thousands(amount)}"


def format_ntd(amount: float) -> str:
    """Format nominal Dolar Taiwan dengan pemisah ribuan titik (contoh: 'NT$ 50.000')."""
    return f"NT$ {_format_thousands(amount)}"


def _nominal_preview(amount: float, use_idr: bool) -> str:
    if use_idr:
        return f"Terbaca: **{format_idr(amount)}** (≈ {format_ntd(idr_to_ntd(amount))})"
    return f"Terbaca: **{format_ntd(amount)}** (≈ {format_idr(amount * IDR_PER_NTD)})"


def _num(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def parse_nominal(text: str) -> int | None:
    cleaned = str(text).strip().lower()
    for prefix in ("rp", "nt$"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    cleaned = cleaned.replace(".", "").replace(",", "").replace("_", "").replace(" ", "")
    return int(cleaned) if cleaned.isdigit() else None


def _format_field_state(key: str) -> None:
    val = parse_nominal(st.session_state.get(key, ""))
    if val is not None:
        st.session_state[key] = _format_thousands(val)


def _nominal_text_input(
    container, label: str, key: str, default_value: int, help_text: str
) -> int | None:
    if key not in st.session_state:
        st.session_state[key] = _format_thousands(default_value)
    container.text_input(
        label,
        key=key,
        help=help_text,
        on_change=_format_field_state,
        args=(key,),
    )
    return parse_nominal(st.session_state[key])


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

    currency = st.radio(
        "Mata uang input",
        options=["Rupiah (IDR)", "Dolar Taiwan (NT$)"],
        index=0,
        horizontal=True,
    )
    use_idr = currency == "Rupiah (IDR)"
    suffix = "idr" if use_idr else "ntd"
    invalid_nominal_msg = "Masukkan angka bulat tanpa huruf (contoh: 25.000.000)."
    st.caption(
        "Model ini dilatih pada data Taiwan tahun 2005 dalam Dolar Taiwan (NT$). "
        f"Input Rupiah otomatis dikonversi memakai kurs patokan `1 NT$ = Rp {IDR_PER_NTD}` "
        "(khusus penyaringan prototipe; daya beli antarnegara berbeda)."
    )

    col1, col2 = st.columns(2)

    if use_idr:
        limit_bal_raw = _nominal_text_input(
            col1,
            "Batas kredit (Rp)",
            f"limit_bal_{suffix}",
            25_000_000,
            "Plafon maksimal kartu kredit Anda dalam Rupiah (kolom model: LIMIT_BAL).",
        )
    else:
        limit_bal_raw = _nominal_text_input(
            col1,
            "Batas kredit (NT$)",
            f"limit_bal_{suffix}",
            50_000,
            "Plafon maksimal kartu kredit dalam Dolar Taiwan (kolom model: LIMIT_BAL).",
        )
    col1.caption(
        _nominal_preview(limit_bal_raw, use_idr)
        if limit_bal_raw is not None
        else invalid_nominal_msg
    )
    age = col2.number_input(
        "Usia",
        min_value=18,
        max_value=100,
        value=35,
        step=1,
        help="Usia pemohon dalam tahun, minimal 18 tahun (kolom model: AGE).",
    )

    sex = col1.selectbox(
        "Jenis kelamin",
        options=[1, 2],
        format_func=lambda v: "Laki-laki" if v == 1 else "Perempuan",
        help="Jenis kelamin pemohon (kolom model: SEX).",
    )
    education = col2.selectbox(
        "Pendidikan terakhir",
        options=[1, 2, 3, 4],
        format_func=lambda v: {
            1: "Pascasarjana (S2/S3)",
            2: "Sarjana (S1/Diploma)",
            3: "SMA / sederajat",
            4: "Lainnya",
        }[v],
        help="Jenjang pendidikan terakhir (kolom model: EDUCATION).",
    )

    marriage = col1.selectbox(
        "Status pernikahan",
        options=[1, 2, 3],
        format_func=lambda v: {
            1: "Menikah",
            2: "Lajang / belum menikah",
            3: "Lainnya",
        }[v],
        help="Status pernikahan saat ini (kolom model: MARRIAGE).",
    )
    pay_0 = col2.selectbox(
        "Riwayat bayar bulan terakhir",
        options=list(range(-2, 9)),
        index=1,
        format_func=lambda v: PAY_0_LABELS[v],
        help="Status pembayaran tagihan bulan terakhir (kolom model: PAY_0).",
    )

    if use_idr:
        bill_amt1_raw = _nominal_text_input(
            col1,
            "Tagihan bulan terakhir (Rp)",
            f"bill_amt1_{suffix}",
            int(defaults.get("BILL_AMT1", 0)) * IDR_PER_NTD,
            "Total tagihan pada bulan terakhir dalam Rupiah (kolom model: BILL_AMT1).",
        )
        pay_amt1_raw = _nominal_text_input(
            col2,
            "Pembayaran bulan terakhir (Rp)",
            f"pay_amt1_{suffix}",
            int(defaults.get("PAY_AMT1", 0)) * IDR_PER_NTD,
            "Nominal yang dibayar pada bulan terakhir dalam Rupiah (kolom model: PAY_AMT1).",
        )
    else:
        bill_amt1_raw = _nominal_text_input(
            col1,
            "Tagihan bulan terakhir (NT$)",
            f"bill_amt1_{suffix}",
            int(defaults.get("BILL_AMT1", 0)),
            "Total tagihan pada bulan terakhir dalam Dolar Taiwan (kolom model: BILL_AMT1).",
        )
        pay_amt1_raw = _nominal_text_input(
            col2,
            "Pembayaran bulan terakhir (NT$)",
            f"pay_amt1_{suffix}",
            int(defaults.get("PAY_AMT1", 0)),
            "Nominal yang dibayar pada bulan terakhir dalam Dolar Taiwan (kolom model: PAY_AMT1).",
        )
    col1.caption(
        _nominal_preview(bill_amt1_raw, use_idr)
        if bill_amt1_raw is not None
        else invalid_nominal_msg
    )
    col2.caption(
        _nominal_preview(pay_amt1_raw, use_idr)
        if pay_amt1_raw is not None
        else invalid_nominal_msg
    )

    submitted = st.button("Hitung risiko", type="primary")

    if submitted:
        def _to_ntd(raw: int | None) -> float | None:
            if raw is None:
                return None
            return idr_to_ntd(raw) if use_idr else raw

        limit_bal = _to_ntd(limit_bal_raw)
        bill_amt1 = _to_ntd(bill_amt1_raw)
        pay_amt1 = _to_ntd(pay_amt1_raw)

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
        try:
            log_prediction(p, action, str(artifact.get("version", "tidak diketahui")))
        except OSError:
            pass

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

        if use_idr:
            st.caption(
                "Konversi ke skala model (NT$): "
                f"Batas kredit = {format_ntd(limit_bal)}, "
                f"Tagihan = {format_ntd(bill_amt1)}, "
                f"Pembayaran = {format_ntd(pay_amt1)}."
            )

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
    with st.expander("Catatan etika & atribut sensitif (SEX, MARRIAGE)"):
        st.markdown(
            "Kolom `SEX` dan `MARRIAGE` dipertahankan dari dataset historis Taiwan 2005 "
            "(UCI 350) agar fitur selaras dengan artefak latih dan tolok ukur evaluasi. "
            "Keduanya dapat berperan sebagai proksi sosial-ekonomi, sehingga prototipe ini "
            "hanya berfungsi sebagai alat bantu penyaringan awal — bukan penolakan otomatis. "
            "Risiko keadilan (fairness) dan proksi dijelaskan lebih lanjut di `README.md`."
        )


if __name__ == "__main__":
    main()
