"""
Aplikasi Streamlit - Skrining Risiko Stroke
Final Project Data Mining dan Visualisasi

Membaca `stroke_model.pkl` yang dihasilkan notebook (sel 5.10), sehingga tidak ada training ulang.
Form input mengikuti daftar fitur di file model, jadi tetap berfungsi
bila jumlah fitur terpilih berubah.
"""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Skrining Risiko Stroke", page_icon="🧠", layout="centered")

APP_DIR = Path(__file__).parent
MODEL_NAMES = ["stroke_model.pkl", "stroke_model.joblib"]   # .pkl utama; .joblib untuk kompatibilitas
MODEL_FILES = [d / n for d in (APP_DIR, APP_DIR / "output") for n in MODEL_NAMES]
BASE_RATE = 249 / 5109   # proporsi kasus stroke pada dataset (sekitar 4,9%)

# Definisi widget untuk setiap fitur yang mungkin dipilih model
UI = {
    "age": dict(kind="number", label="Usia (tahun)", min=0.0, max=100.0, value=60.0, step=1.0),
    "avg_glucose_level": dict(kind="number", label="Rata-rata kadar glukosa (mg/dL)",
                              min=40.0, max=300.0, value=100.0, step=1.0),
    "bmi": dict(kind="number", label="BMI (kg/m²)", min=10.0, max=70.0, value=27.0, step=0.1, optional=True),
    "hypertension": dict(kind="binary", label="Riwayat hipertensi"),
    "heart_disease": dict(kind="binary", label="Riwayat penyakit jantung"),
    "gender": dict(kind="choice", label="Jenis kelamin",
                   options={"Perempuan": "Female", "Laki-laki": "Male"}),
    "ever_married": dict(kind="choice", label="Pernah menikah", options={"Ya": "Yes", "Tidak": "No"}),
    "work_type": dict(kind="choice", label="Jenis pekerjaan",
                      options={"Swasta": "Private", "Wiraswasta": "Self-employed",
                               "Pegawai pemerintah": "Govt_job", "Anak-anak": "children",
                               "Tidak pernah bekerja": "Never_worked"}),
    "Residence_type": dict(kind="choice", label="Tempat tinggal",
                           options={"Perkotaan": "Urban", "Pedesaan": "Rural"}),
    "smoking_status": dict(kind="choice", label="Status merokok",
                           options={"Tidak pernah merokok": "never smoked", "Mantan perokok": "formerly smoked",
                                    "Perokok aktif": "smokes", "Tidak diketahui": "Unknown"}),
}


@st.cache_resource(show_spinner="Memuat model...")
def load_artifacts():
    for path in MODEL_FILES:
        if path.exists():
            try:
                return joblib.load(path), None
            except Exception as exc:  # versi library tidak cocok, file rusak, dst.
                return None, f"Model gagal dimuat: {exc}"
    return None, ("File `stroke_model.pkl` tidak ditemukan. Letakkan file tersebut (hasil notebook sel 5.10) "
                  "di folder yang sama dengan `app.py`.")


def version_mismatches(art):
    out = []
    for pkg, saved in art.get("versions", {}).items():
        try:
            current = version(pkg)
        except PackageNotFoundError:
            current = "tidak terpasang"
        if current != saved:
            out.append(f"{pkg}: model dibuat dengan {saved}, aplikasi memakai {current}")
    return out


def render_inputs(features):
    values, cols = {}, st.columns(2)
    for i, f in enumerate(features):
        spec = UI[f]
        with cols[i % 2]:
            if spec["kind"] == "number":
                # Catatan: widget di dalam st.form tidak memicu rerun saat diubah, sehingga kolom isian tidak
                # boleh di-disable berdasarkan checkbox. Nilai cukup diabaikan saat form dikirim.
                unknown = spec.get("optional") and st.checkbox(
                    f"{spec['label']} tidak diketahui (nilai di bawah diabaikan)", key=f"unk_{f}")
                val = st.number_input(spec["label"], min_value=spec["min"], max_value=spec["max"],
                                      value=spec["value"], step=spec["step"], key=f)
                values[f] = np.nan if unknown else float(val)
            elif spec["kind"] == "binary":
                values[f] = 1 if st.selectbox(spec["label"], ["Tidak", "Ya"], key=f) == "Ya" else 0
            else:
                values[f] = spec["options"][st.selectbox(spec["label"], list(spec["options"]), key=f)]
    return values


def predict_all(art, row):
    probs = {n: float(m.predict_proba(row)[0, 1]) for n, m in art["models"].items()}
    members = art.get("ensemble_members", list(art["models"]))
    probs["Ensemble"] = float(np.mean([probs[n] for n in members]))
    return probs


# ------------------------------------------------------------------ halaman
st.title("🧠 Skrining Risiko Stroke")
st.caption("Alat bantu skrining berbasis data. Bukan alat diagnosis dan tidak menggantikan pemeriksaan tenaga kesehatan.")

art, error = load_artifacts()
if art is None:
    st.error(error)
    st.stop()

features = art["features"]
unsupported = [f for f in features if f not in UI]
if unsupported:
    st.error(f"Fitur belum didukung oleh form: {unsupported}")
    st.stop()

mismatch = version_mismatches(art)
if mismatch:
    st.warning("Versi library berbeda dari saat model dibuat. Hasil bisa tidak akurat atau model gagal dimuat. "
               "Gunakan `requirements.txt` yang dihasilkan notebook.\n\n- " + "\n- ".join(mismatch))

with st.sidebar:
    st.header("Pengaturan")
    model_choice = st.selectbox("Model", ["Ensemble"] + list(art["models"]),
                                help="Ensemble = rata-rata probabilitas anggota ensemble (LR dan XGBoost). Disarankan.")
    scenarios = [k for k in art["thresholds"] if not k.startswith("Threshold_default")]
    default_idx = next((i for i, k in enumerate(scenarios) if "recall_90" in k.lower()), 0)
    scenario = st.selectbox("Titik operasi (ambang skrining)", scenarios, index=default_idx,
                            format_func=lambda k: k.replace("_", " "),
                            help="Ambang probabilitas di atas mana pasien ditandai berisiko.")
    st.caption("Ambang ditentukan dari data latih. Ambang lebih rendah menangkap lebih banyak kasus stroke, "
               "tetapi lebih banyak pasien sehat ikut ditandai.")
    if model_choice == "RF":
        st.caption("Probabilitas RF tidak terkalibrasi (memakai class weight), jadi nilainya tidak sebanding dengan model lain.")

tab_pred, tab_info = st.tabs(["Prediksi", "Tentang model"])

with tab_pred:
    with st.form("input_form"):
        values = render_inputs(features)
        submitted = st.form_submit_button("Hitung risiko", type="primary")
    if submitted:
        st.session_state["row"] = pd.DataFrame([values])[features]

    if "row" in st.session_state:
        row = st.session_state["row"]
        probs = predict_all(art, row)
        thr_map = art["thresholds"][scenario]
        prob, thr = probs[model_choice], thr_map[model_choice]
        flagged = prob >= thr

        c1, c2, c3 = st.columns(3)
        c1.metric("Probabilitas model", f"{prob:.1%}")
        c2.metric("Ambang skrining", f"{thr:.1%}")
        if model_choice == "RF":
            c3.metric("Keputusan", "Di atas ambang" if flagged else "Di bawah ambang")
        else:
            c3.metric("Dibanding rata-rata populasi", f"{prob / BASE_RATE:.1f}×",
                      help=f"Rata-rata kasus stroke pada dataset sekitar {BASE_RATE:.1%}.")

        if flagged:
            st.warning("**Di atas ambang skrining.** Pasien dikategorikan perlu pemeriksaan lanjut oleh tenaga kesehatan.")
        else:
            st.success("**Di bawah ambang skrining.** Hasil ini tidak menyingkirkan kemungkinan stroke, "
                       "terutama pada pasien muda tanpa faktor risiko yang tercatat.")

        with st.expander("Hasil semua model"):
            table = pd.DataFrame({
                "Model": list(probs),
                "Probabilitas": [f"{probs[n]:.1%}" for n in probs],
                "Ambang": [f"{thr_map[n]:.1%}" for n in probs],
                "Keputusan": ["Di atas ambang" if probs[n] >= thr_map[n] else "Di bawah ambang" for n in probs],
            })
            st.dataframe(table, hide_index=True)
            st.caption("Keputusan antar model bisa berbeda. Gunakan Ensemble sebagai acuan utama.")

with tab_info:
    st.subheader("Cara kerja")
    st.markdown(
        "Model dilatih pada **Stroke Prediction Dataset** (Kaggle, 5.109 pasien, sekitar 4,9% kasus stroke). "
        f"Fitur yang dipakai: **{', '.join(features)}**. Skor akhir adalah rata-rata probabilitas "
        f"**{' dan '.join(art.get('ensemble_members', []))}**."
    )
    st.subheader("Mengapa ambang rendah")
    st.markdown(
        "Tujuan model adalah **menekan false negative**, yaitu pasien stroke yang terlewat. "
        "Karena itu ambang dipilih agar sebagian besar kasus stroke tertangkap:"
    )
    st.latex(r"\mathrm{Recall}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}},\qquad "
             r"\mathrm{FPR}=\frac{\mathrm{FP}}{\mathrm{FP}+\mathrm{TN}}")
    st.markdown(
        "Konsekuensinya, **sekitar sepertiga pasien tanpa stroke ikut ditandai** (false positive) pada target recall 90%. "
        "Ini wajar untuk alat skrining awal, bukan untuk diagnosis."
    )
    st.subheader("Keterbatasan")
    st.markdown(
        "- Kasus stroke yang tetap terlewat umumnya **pasien muda, glukosa normal, tanpa hipertensi atau penyakit jantung**. "
        "Data yang tersedia tidak cukup membedakan mereka.\n"
        "- Data hanya memuat 249 kasus stroke, sehingga estimasi performa memiliki ketidakpastian besar.\n"
        "- Dataset bersifat publik untuk keperluan edukasi dan tidak divalidasi secara klinis."
    )
