"""
Dashboard Streamlit - Prediksi Risiko Stroke / Stroke Risk Prediction
Final Project Data Mining dan Visualisasi

Dua bahasa (Indonesia / English), lima halaman: Informasi Dataset, Hasil Analisis, Prediksi Stroke,
Penelitian Serupa, Berita & Informasi.
Membaca `stroke_model.pkl` (dibuat oleh notebook, sel 5.10) dan `healthcare-dataset-stroke-data.csv`.
"""
import random
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Risiko Stroke / Stroke Risk Prediction", page_icon="🧠", layout="wide",
                   initial_sidebar_state="collapsed")

APP_DIR = Path(__file__).parent
MODEL_FILES = [d / n for d in (APP_DIR, APP_DIR / "output") for n in ("stroke_model.pkl", "stroke_model.joblib")]
CSV_FILES = [APP_DIR / "healthcare-dataset-stroke-data.csv", APP_DIR / "data" / "healthcare-dataset-stroke-data.csv"]
KAGGLE_URL = "https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset"
BASE_RATE = 249 / 5109   # proporsi kasus stroke pada dataset (sekitar 4,9%)

BLUE, RED, GREEN, ORANGE, GRAY = "#4C78A8", "#E45756", "#54A24B", "#F58518", "#9AA5B1"


# ---------------------------------------------------------------- bahasa / language
def lang():
    return st.session_state.get("lang", "id")


def L(id_text, en_text):
    """Return the text in the language chosen in the sidebar."""
    return en_text if lang() == "en" else id_text


def num(x, d=0):
    s = f"{x:,.{d}f}"
    return s if lang() == "en" else s.replace(",", "_").replace(".", ",").replace("_", ".")


def pct(x, d=0):
    return num(x * 100, d) + "%"


# ---------------------------------------------------------------- label dan istilah
def feature_label(f):
    return {"age": L("Usia", "Age"), "avg_glucose_level": L("Kadar gula darah rata-rata", "Average glucose level"),
            "bmi": L("Indeks massa tubuh (BMI)", "Body mass index (BMI)"),
            "hypertension": L("Hipertensi (tekanan darah tinggi)", "Hypertension (high blood pressure)"),
            "heart_disease": L("Penyakit jantung", "Heart disease"), "gender": L("Jenis kelamin", "Gender"),
            "ever_married": L("Pernah menikah", "Ever married"), "work_type": L("Jenis pekerjaan", "Work type"),
            "Residence_type": L("Tempat tinggal", "Residence type"),
            "smoking_status": L("Status merokok", "Smoking status")}.get(f, f)


def feature_meaning():
    if lang() == "en":
        return {
            "id": "Unique patient number (not used by the model)", "gender": "Patient's gender (Male, Female)",
            "age": "Patient's age in years", "hypertension": "1 if the patient has hypertension (high blood pressure), 0 otherwise",
            "heart_disease": "1 if the patient has heart disease, 0 otherwise", "ever_married": "Ever married (Yes) or not (No)",
            "work_type": "Work type: Private, Self-employed, Govt_job (government), children, Never_worked",
            "Residence_type": "Residence: Urban or Rural", "avg_glucose_level": "Average blood glucose level (mg/dL)",
            "bmi": "Body mass index (weight relative to height)",
            "smoking_status": "Smoking status: never smoked, formerly smoked, smokes, Unknown",
            "stroke": "Prediction target: 1 = has had a stroke, 0 = no"}
    return {
        "id": "Nomor unik pasien (tidak dipakai model)",
        "gender": "Jenis kelamin pasien (Male = laki-laki, Female = perempuan)",
        "age": "Usia pasien dalam tahun",
        "hypertension": "1 jika pasien punya hipertensi (tekanan darah tinggi), 0 jika tidak",
        "heart_disease": "1 jika pasien punya penyakit jantung, 0 jika tidak",
        "ever_married": "Pernah menikah (Yes) atau belum (No)",
        "work_type": "Jenis pekerjaan: Private (swasta), Self-employed (wiraswasta), Govt_job (pegawai pemerintah), "
                     "children (anak-anak), Never_worked (tidak pernah bekerja)",
        "Residence_type": "Tempat tinggal: Urban (perkotaan) atau Rural (pedesaan)",
        "avg_glucose_level": "Rata-rata kadar gula darah (mg/dL)",
        "bmi": "Indeks massa tubuh (berat badan dibanding tinggi badan)",
        "smoking_status": "Status merokok: never smoked (tidak pernah), formerly smoked (mantan perokok), "
                          "smokes (perokok aktif), Unknown (tidak diketahui)",
        "stroke": "Target yang diprediksi: 1 = pernah stroke, 0 = tidak"}


def model_short(m):
    return {"Ensemble": L("Gabungan LR+XGBoost", "Ensemble LR+XGBoost"), "LR": L("Regresi Logistik", "Logistic regression"),
            "DT": "Decision Tree", "RF": "Random Forest", "XGB": "XGBoost",
            "Ensemble+RF": L("Gabungan LR+RF+XGBoost", "Ensemble LR+RF+XGBoost"),
            "LR+SMOTE": L("Regresi Logistik + SMOTE", "Logistic regression + SMOTE"), "RF+SMOTE": "Random Forest + SMOTE"}.get(m, m)


def model_label(m):
    return {"Ensemble": L("Gabungan Regresi Logistik + XGBoost (disarankan)", "Ensemble of logistic regression + XGBoost (recommended)"),
            "LR": L("Regresi Logistik", "Logistic regression"), "DT": L("Decision Tree (pembanding)", "Decision tree (comparator)"),
            "RF": "Random Forest", "XGB": "XGBoost"}.get(m, m)


# Tingkat kewaspadaan: kunci internal tetap "hemat", "waspada", "sangat_waspada" (sama dengan stroke_model.pkl)
OP_ORDER = ["hemat", "waspada", "sangat_waspada"]
OP_NAME = {"hemat": "Low alert", "waspada": "Alert", "sangat_waspada": "High alert"}
OP_ICON = {"hemat": "🟢", "waspada": "🟡", "sangat_waspada": "🔴"}


def op_name(k, recommended=True, icon=True):
    s = (OP_ICON[k] + " " if icon else "") + OP_NAME[k]
    return s + (L(" (disarankan)", " (recommended)") if recommended and k == "waspada" else "")


def op_info(k):
    return {
        "hemat": (L("Hanya orang dengan risiko yang cukup tinggi yang diminta memeriksakan diri.",
                    "Only people with a fairly high risk are asked to get checked."),
                  L("Cocok bila fasilitas pemeriksaan terbatas. Konsekuensinya, lebih banyak pasien stroke yang bisa terlewat.",
                    "Suits settings with limited examination capacity. The trade-off is that more stroke patients can be missed.")),
        "waspada": (L("Batas risiko diturunkan sampai sekitar 9 dari 10 pasien stroke tertangkap pada data latih.",
                      "The threshold is lowered until about 9 in 10 stroke patients in the training data are caught."),
                    L("Pilihan seimbang untuk skrining awal. Tujuan proyek ini adalah mengurangi pasien stroke yang terlewat.",
                      "A balanced choice for early screening. The aim of this project is to reduce missed stroke patients.")),
        "sangat_waspada": (L("Batas risiko diturunkan lagi sampai sekitar 95 dari 100 pasien stroke tertangkap pada data latih.",
                             "The threshold is lowered further until about 95 in 100 stroke patients in the training data are caught."),
                           L("Menangkap paling banyak, tetapi paling banyak pula orang sehat yang ikut diminta periksa.",
                             "Catches the most, but also asks the most healthy people to get checked.")),
    }[k]


def baseline_rule():
    """Garis putus-putus pada rata-rata stroke seluruh pasien (sekitar 4,9%)."""
    return alt.Chart(pd.DataFrame({"y": [BASE_RATE * 100]})).mark_rule(color=GRAY, strokeDash=[5, 4]).encode(y="y:Q")


def show_chart(chart, stretch=True):
    """Tampilkan grafik Altair; kompatibel dengan versi Streamlit lama maupun baru."""
    if not stretch:
        st.altair_chart(chart)
        return
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


# ---------------------------------------------------------------- pemuatan data dan model
@st.cache_resource(show_spinner="Memuat model / Loading model...")
def load_artifacts():
    for path in MODEL_FILES:
        if path.exists():
            try:
                return joblib.load(path), None
            except Exception as exc:  # versi library tidak cocok, file rusak, dst.
                return None, f"Model gagal dimuat / Model could not be loaded: {exc}"
    return None, None


@st.cache_data(show_spinner="Memuat data / Loading data...")
def load_data():
    for path in CSV_FILES:
        if path.exists():
            return pd.read_csv(path), path.read_bytes()
    return None, None


def version_mismatches(art):
    out = []
    for pkg, saved in art.get("versions", {}).items():
        try:
            current = version(pkg)
        except PackageNotFoundError:
            current = L("tidak terpasang", "not installed")
        if current != saved:
            out.append(L(f"{pkg}: model dibuat dengan {saved}, aplikasi memakai {current}",
                         f"{pkg}: model built with {saved}, app uses {current}"))
    return out


def need_model():
    art, error = load_artifacts()
    if art is None:
        st.error(error or L("File `stroke_model.pkl` tidak ditemukan. Jalankan notebook sampai sel 5.10, lalu letakkan "
                            "`stroke_model.pkl` di folder yang sama dengan `app.py`.",
                            "`stroke_model.pkl` was not found. Run the notebook up to cell 5.10, then put "
                            "`stroke_model.pkl` in the same folder as `app.py`."))
        st.stop()
    if "operating_points" not in art or "report" not in art:
        st.error(L("File model dibuat dengan versi notebook lama. Jalankan ulang notebook terbaru, lalu ganti `stroke_model.pkl`.",
                   "The model file comes from an old notebook version. Re-run the latest notebook and replace `stroke_model.pkl`."))
        st.stop()
    return art


# ================================================================ HALAMAN 1: INFORMASI DATASET
def page_dataset():
    st.title(L("📘 Informasi Dataset", "📘 Dataset"))
    st.write(L(
        "Dataset yang digunakan adalah **Stroke Prediction Dataset** dari Kaggle, yang mencatat 5.110 pasien. Tiap catatan "
        "memuat usia, riwayat penyakit, kebiasaan, gula darah, dan apakah pasien pernah stroke. Dari catatan ini, model "
        "belajar menaksir risiko stroke.",
        "The dataset used is the **Stroke Prediction Dataset** from Kaggle, which covers 5,110 patients. Each record gives "
        "age, medical history, habits, blood glucose, and whether the patient has had a stroke. The model learns from these "
        "records to estimate stroke risk."))
    df, raw = load_data()
    c1, c2 = st.columns([1, 3])
    if raw is not None:
        c1.download_button(L("⬇️ Unduh CSV", "⬇️ Download CSV"), raw, "healthcare-dataset-stroke-data.csv", "text/csv")
    c2.link_button(L("🌐 Lihat di Kaggle", "🌐 View on Kaggle"), KAGGLE_URL, type="primary")
    if df is None:
        st.warning(L("File `healthcare-dataset-stroke-data.csv` tidak ditemukan di folder aplikasi, sehingga tabel dan "
                     "grafik data tidak bisa ditampilkan. Letakkan file tersebut di folder yang sama dengan `app.py`.",
                     "`healthcare-dataset-stroke-data.csv` was not found in the app folder, so the data table and charts "
                     "cannot be shown. Put the file in the same folder as `app.py`."))
        return

    n, n_stroke = len(df), int(df["stroke"].sum())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(L("Jumlah pasien", "Patients"), num(n))
    m2.metric(L("Pasien yang pernah stroke", "Patients who had a stroke"), f"{n_stroke}",
              pct(n_stroke / n, 1) + L(" dari seluruh pasien", " of all patients"), delta_color="off")
    m3.metric(L("Jumlah kolom", "Columns"), df.shape[1])
    m4.metric(L("Data BMI kosong", "Missing BMI values"), int(df["bmi"].isna().sum()))

    st.subheader(L("📄 Tabel Data", "📄 Data Table"))
    st.dataframe(df.head(200), height=300)
    st.caption(L("Menampilkan 200 baris pertama.", "Showing the first 200 rows."))

    with st.expander(L("📖 Arti setiap kolom", "📖 What each column means")):
        fm = feature_meaning()
        st.table(pd.DataFrame({L("Kolom", "Column"): list(fm), L("Arti", "Meaning"): list(fm.values())}).set_index(L("Kolom", "Column")))
    with st.expander(L("🧹 Pembersihan data yang dilakukan", "🧹 Data cleaning steps")):
        st.markdown(L(
            "- Kolom `id` dibuang karena hanya nomor pasien.\n"
            "- 1 baris dengan jenis kelamin `Other` dibuang karena terlalu sedikit untuk dipelajari model.\n"
            "- Data BMI yang kosong diisi dengan nilai tengah (median) dari data latih.\n"
            "- Status merokok `Unknown` dipertahankan sebagai kategori sendiri.\n"
            "- Nilai ekstrem pada gula darah dan BMI tidak dibuang karena bisa bermakna secara medis.",
            "- The `id` column was removed because it is only a patient number.\n"
            "- One row with gender `Other` was removed because a single case is too few to learn from.\n"
            "- Missing BMI values were filled with the median of the training data.\n"
            "- The smoking status `Unknown` was kept as its own category.\n"
            "- Extreme glucose and BMI values were kept because they can be medically meaningful."))

    st.subheader(L("🎯 Perbandingan pasien stroke dan tidak", "🎯 Stroke versus no stroke"))
    g_no, g_yes = L("Tidak stroke", "No stroke"), "Stroke"
    grp, cnt = L("Kelompok", "Group"), L("Jumlah", "Count")
    src = pd.DataFrame({grp: [g_no, g_yes], cnt: [n - n_stroke, n_stroke]})
    donut = alt.Chart(src).mark_arc(innerRadius=70).encode(
        theta=f"{cnt}:Q",
        color=alt.Color(f"{grp}:N", scale=alt.Scale(domain=[g_no, g_yes], range=[BLUE, RED]), title=None),
        tooltip=[grp, cnt]).properties(height=260)
    cc1, cc2 = st.columns([1, 1])
    with cc1:
        show_chart(donut)
    cc2.info(L(
        f"Hanya sekitar **{pct(n_stroke / n, 1)}** pasien yang pernah stroke. Data yang sangat tidak seimbang ini "
        "membuat model cenderung menebak \"tidak stroke\" untuk semua orang. Karena itu proyek ini fokus "
        "pada **menangkap pasien stroke yang sering terlewat**, bukan sekadar akurasi.",
        f"Only about **{pct(n_stroke / n, 1)}** of the patients have had a stroke. Data this imbalanced push a model "
        "toward predicting \"no stroke\" for everyone. This project therefore focuses on **catching the stroke patients "
        "who are easily missed** rather than on accuracy alone."))

    st.subheader(L("🔎 Hubungan setiap faktor dengan stroke", "🔎 How each factor relates to stroke"))
    feats = [c for c in df.columns if c not in ("id", "stroke")]
    feat = st.selectbox(L("Pilih faktor yang ingin dilihat:", "Choose a factor:"), feats, format_func=feature_label)
    d = df.copy()
    if feat in ("hypertension", "heart_disease"):
        d[feat] = d[feat].map({0: L("Tidak", "No"), 1: L("Ya", "Yes")})
    left, right = st.columns(2)
    rng, rate, n_pat = L("Rentang", "Range"), L("Pasien stroke (%)", "Stroke patients (%)"), L("Jumlah pasien", "Patients")
    if pd.api.types.is_numeric_dtype(d[feat]):
        bins = pd.qcut(d[feat], q=8, duplicates="drop")
        d[rng] = bins.astype(str)
        order = list(bins.cat.categories.astype(str))
        g = d.groupby(rng).agg(n=("stroke", "size"), p=("stroke", "mean")).reset_index()
        g[rate] = g["p"] * 100
        g[n_pat] = g["n"]
        left.markdown(L("**Sebaran pasien**", "**Distribution of patients**"))
        with left:
            show_chart(alt.Chart(d).mark_bar(color=BLUE).encode(
                x=alt.X(f"{feat}:Q", bin=alt.Bin(maxbins=25), title=feature_label(feat)),
                y=alt.Y("count():Q", title=n_pat)).properties(height=300))
        right.markdown(L("**Persentase pasien yang stroke per rentang**", "**Share of stroke patients per range**"))
        with right:
            show_chart((alt.Chart(g).mark_bar(color=RED).encode(
                x=alt.X(f"{rng}:N", sort=order, title=feature_label(feat)),
                y=alt.Y(f"{rate}:Q", title=rate),
                tooltip=[rng, n_pat, alt.Tooltip(f"{rate}:Q", format=".1f")]) + baseline_rule()).properties(height=300))
    else:
        g = d.groupby(feat).agg(n=("stroke", "size"), s=("stroke", "sum"), p=("stroke", "mean")).reset_index()
        g[rate] = g["p"] * 100
        g[n_pat] = g["n"]
        g["Stroke"] = g["s"]
        left.markdown(L("**Jumlah pasien per kategori**", "**Patients per category**"))
        with left:
            show_chart(alt.Chart(g).mark_bar(color=BLUE).encode(
                x=alt.X(f"{feat}:N", title=feature_label(feat)), y=alt.Y(f"{n_pat}:Q", title=n_pat),
                tooltip=[feat, n_pat]).properties(height=300))
        right.markdown(L("**Persentase pasien yang stroke per kategori**", "**Share of stroke patients per category**"))
        with right:
            show_chart((alt.Chart(g).mark_bar(color=RED).encode(
                x=alt.X(f"{feat}:N", title=feature_label(feat)), y=alt.Y(f"{rate}:Q", title=rate),
                tooltip=[feat, n_pat, "Stroke", alt.Tooltip(f"{rate}:Q", format=".1f")]) + baseline_rule()).properties(height=300))
    st.caption(L(f"Garis putus-putus: rata-rata seluruh pasien ({pct(n_stroke / n, 1)} stroke). Rentang atau kategori di atas garis lebih berisiko.",
                 f"Dashed line: average of all patients ({pct(n_stroke / n, 1)} stroke). Ranges or categories above the line carry more risk."))


# ================================================================ HALAMAN 2: HASIL ANALISIS
def page_results():
    art = need_model()
    rep, ops = art["report"], art["operating_points"]
    st.title(L("🎯 Evaluasi Kinerja Model", "🎯 Model Performance"))
    st.write(L(
        "Tujuan analisis: **menemukan sebanyak mungkin pasien stroke** (mengurangi pasien yang terlewat), "
        "dengan jumlah orang sehat yang ikut ditandai (alarm palsu) yang masih wajar. "
        "Lima model dibandingkan: Regresi Logistik, Decision Tree (pembanding), Random Forest, XGBoost, dan gabungan "
        "Regresi Logistik + XGBoost.",
        "Goal of the analysis: **find as many stroke patients as possible** (fewer missed patients) while keeping the "
        "number of healthy people flagged (false alarms) reasonable. Five models are compared: logistic regression, "
        "decision tree (comparator), random forest, XGBoost, and an ensemble of logistic regression and XGBoost."))
    with st.expander(L("ℹ️ Istilah yang dipakai di halaman ini", "ℹ️ Terms used on this page")):
        st.markdown(L(
            "- **Terdeteksi**: pasien yang benar-benar stroke dan ditandai berisiko oleh model.\n"
            "- **Terlewat**: pasien yang benar-benar stroke tetapi tidak ditandai model. Ini yang ingin diperkecil.\n"
            "- **Alarm palsu**: orang sehat yang ikut ditandai berisiko. Akibatnya hanya pemeriksaan tambahan.\n"
            "- **Data latih**: data yang dipakai model untuk belajar. **Data uji**: data yang disimpan terpisah "
            "untuk menguji model secara jujur (hanya memuat sedikit kasus stroke).\n"
            "- **AUC**: seberapa baik model mengurutkan pasien dari yang paling ke paling kurang berisiko "
            "(0,5 = menebak acak, 1 = sempurna).",
            "- **Detected**: a patient who had a stroke and was flagged by the model.\n"
            "- **Missed**: a patient who had a stroke but was not flagged. This is what we want to reduce.\n"
            "- **False alarm**: a healthy person who was flagged. The consequence is only an extra check-up.\n"
            "- **Training data**: the data the model learns from. **Test data**: data kept aside to test the model "
            "fairly (it contains only a few stroke cases).\n"
            "- **AUC**: how well the model ranks patients from most to least at risk (0.5 = random guessing, 1 = perfect)."))

    op = ops.get("waspada") or next(iter(ops.values()))
    e = op["test"]["Ensemble"]
    of = L("dari", "of")
    st.subheader(L("🏆 Ringkasan Hasil Utama", "🏆 Key Results"))
    st.caption(L(f"Model gabungan, tingkat kewaspadaan \"Alert\", diuji pada data uji "
                 f"({rep['n_test_pos']} pasien stroke dan {rep['n_test_neg']} pasien tanpa stroke).",
                 f"Ensemble model at the \"Alert\" level, evaluated on the test data "
                 f"({rep['n_test_pos']} stroke patients and {rep['n_test_neg']} patients without stroke)."))
    k1, k2, k3, k4 = st.columns(4)
    with k1.container(border=True):
        st.metric(L("Pasien stroke terdeteksi", "Stroke patients detected"), f"{int(e['TP'])} {of} {rep['n_test_pos']}", pct(e["Recall"]), delta_color="off")
    with k2.container(border=True):
        st.metric(L("Pasien stroke terlewat", "Stroke patients missed"), f"{int(e['FN'])}")
    with k3.container(border=True):
        st.metric(L("Orang sehat ikut ditandai", "Healthy people flagged"), f"{int(e['FP'])} {of} {rep['n_test_neg']}", pct(e["FPR"]), delta_color="off")
    with k4.container(border=True):
        st.metric(L("Kemampuan membedakan (AUC)", "Discrimination (AUC)"), num(rep["test_scores"].loc["Ensemble", "ROC_AUC"], 2))
    if st.button(L("⭐ Tampilkan model yang direkomendasikan", "⭐ Show the recommended model")):
        st.success(L(
            "**Model gabungan Regresi Logistik + XGBoost** dengan tingkat kewaspadaan **Alert**. "
            "Alasan: kemampuan membedakannya setara model terbaik, mudah dijelaskan, dan tidak lebih buruk dari "
            "model lain pada pengujian. Perbedaan antar model sebenarnya kecil (lihat tabel di bawah), jadi "
            "pemilihan **tingkat kewaspadaan** jauh lebih menentukan hasil daripada pemilihan model.",
            "**The ensemble of logistic regression and XGBoost** at the **Alert** level. It discriminates as well as "
            "the best single model, is easy to explain, and was no worse than the other models in testing. The "
            "differences between models are small (see the table below), so the choice of **alert level** matters far "
            "more than the choice of model."))

    st.subheader(L("📋 Perbandingan Model", "📋 Model Comparison"))
    cv = rep["cv_summary"].copy()
    c_auc = L("Kemampuan membedakan (AUC)", "Discrimination (AUC)")
    c_fpr = L("Orang sehat yang ikut ditandai agar 90% pasien stroke terdeteksi", "Healthy people flagged to detect 90% of stroke patients")
    c_rec = L("Pasien stroke terdeteksi bila alarm palsu dibatasi 30%", "Stroke patients detected when false alarms are capped at 30%")
    tab = pd.DataFrame({
        "Model": [model_short(i) for i in cv.index],
        c_auc: cv["ROC_AUC (mean)"].round(3).values,
        c_fpr: cv["FPR@R90 (mean)"].values,
        c_rec: cv["Recall@FPR30 (mean)"].values,
    }).sort_values(c_fpr)
    show = tab.copy()
    show[c_auc] = show[c_auc].map(lambda v: num(v, 3))
    for col in (c_fpr, c_rec):
        show[col] = show[col].map(lambda v: pct(v, 1))
    st.dataframe(show, hide_index=True)
    st.caption(L("Hasil rata-rata dari validasi silang berulang pada data latih. Pada kolom ke-3, **makin kecil makin baik**. "
                 "Pada kolom ke-4, **makin besar makin baik**. Selisih antar model kecil, kecuali Decision Tree yang jelas lebih lemah. "
                 "Model dengan SMOTE (menambah data stroke buatan) tidak lebih baik.",
                 "Averages from repeated cross-validation on the training data. In column 3, **lower is better**. In column 4, "
                 "**higher is better**. The models differ only slightly, except the decision tree, which is clearly weaker. "
                 "SMOTE (adding synthetic stroke cases) did not help."))
    pc = L("Persen", "Percent")
    chart_df = tab[["Model", c_fpr]].rename(columns={c_fpr: pc})
    chart_df[pc] = chart_df[pc] * 100
    show_chart(alt.Chart(chart_df).mark_bar(color=ORANGE).encode(
        y=alt.Y("Model:N", sort=None, title=None),
        x=alt.X(f"{pc}:Q", title=L("Orang sehat ikut ditandai agar 90% pasien stroke terdeteksi (%), makin kecil makin baik",
                                   "Healthy people flagged to detect 90% of stroke patients (%), lower is better")),
        tooltip=["Model", alt.Tooltip(f"{pc}:Q", format=".1f")]).properties(height=260))

    st.subheader(L("📈 Seberapa baik model membedakan pasien", "📈 How well the models separate patients"))
    fa, de, ch = L("Alarm palsu (%)", "False alarms (%)"), L("Terdeteksi (%)", "Detected (%)"), L("Pilihan", "Level")
    rows = []
    for n, (fpr, tpr) in rep["roc_curves"].items():
        rows += [{"Model": model_short(n), fa: f * 100, de: t * 100} for f, t in zip(fpr, tpr)]
    roc = pd.DataFrame(rows)
    lines = alt.Chart(roc).mark_line(interpolate="step-after").encode(
        x=alt.X(f"{fa}:Q", title=L("Orang sehat yang ikut ditandai (%)", "Healthy people flagged (%)")),
        y=alt.Y(f"{de}:Q", title=L("Pasien stroke yang terdeteksi (%)", "Stroke patients detected (%)")),
        color=alt.Color("Model:N", title=None))
    diag = alt.Chart(pd.DataFrame({"x": [0, 100], "y": [0, 100]})).mark_line(strokeDash=[4, 4], color=GRAY).encode(x="x:Q", y="y:Q")
    pts = pd.DataFrame([{ch: op_name(k), fa: ops[k]["test"]["Ensemble"]["FPR"] * 100,
                         de: ops[k]["test"]["Ensemble"]["Recall"] * 100} for k in OP_ORDER if k in ops])
    dots = alt.Chart(pts).mark_point(size=110, filled=True, color="black").encode(
        x=f"{fa}:Q", y=f"{de}:Q", tooltip=[ch, alt.Tooltip(f"{fa}:Q", format=".0f"), alt.Tooltip(f"{de}:Q", format=".0f")])
    show_chart((diag + lines + dots).properties(height=380))
    st.caption(L("Makin ke kiri-atas makin baik. Garis putus-putus = menebak acak. Titik hitam = tiga tingkat kewaspadaan pada model gabungan (data uji).",
                 "Closer to the top left is better. Dashed line = random guessing. Black dots = the three alert levels of the ensemble (test data)."))

    st.subheader(L("⚖️ Membandingkan tingkat kewaspadaan", "⚖️ Comparing alert levels"))
    st.write(L("Makin waspada, makin banyak orang sehat yang ikut ditandai. Perhatikan apakah pasien stroke yang terlewat ikut berkurang.",
               "A higher alert level flags more healthy people. Check whether the number of missed stroke patients goes down as well."))
    lv, f_fn, f_fp = L("Tingkat", "Level"), L("Pasien stroke terlewat", "Stroke patients missed"), L("Orang sehat ikut ditandai", "Healthy people flagged")
    tl = []
    for k in OP_ORDER:
        if k not in ops:
            continue
        for n in [m for m in ["LR", "DT", "RF", "XGB", "Ensemble"] if m in ops[k]["test"]]:
            t = ops[k]["test"][n]
            tl.append({lv: op_name(k), "Model": model_short(n), f_fn: t["FN"], f_fp: t["FP"]})
    tl = pd.DataFrame(tl)
    order = [op_name(k) for k in OP_ORDER if k in ops]
    g1, g2 = st.columns(2)
    for col, field in zip((g1, g2), (f_fn, f_fp)):
        col.markdown(f"**{field}** {L('(data uji)', '(test data)')}")
        with col:
            show_chart(alt.Chart(tl).mark_bar().encode(
                x=alt.X(f"{lv}:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
                xOffset="Model:N", y=alt.Y(f"{field}:Q", title=L("Jumlah orang", "People")),
                color=alt.Color("Model:N", title=None), tooltip=[lv, "Model", field]).properties(height=300))
    st.info(L(
        "💡 **Temuan penting:** pada data uji, menaikkan kewaspadaan tidak menambah jumlah pasien stroke yang terdeteksi "
        "(sisanya hampir tanpa tanda risiko), tetapi menambah alarm palsu. Pada data latih yang lebih besar, tingkat "
        "kewaspadaan lebih tinggi memang menangkap lebih banyak. Data uji hanya memuat "
        f"{rep['n_test_pos']} pasien stroke, jadi angkanya mudah bergeser.",
        "💡 **Key finding:** on the test data, raising the alert level did not detect more stroke patients (the remaining "
        "ones show almost no risk signs), but it did add false alarms. On the larger training data, higher alert levels "
        f"do catch more. The test data contain only {rep['n_test_pos']} stroke patients, so these numbers can shift easily."))

    st.subheader(L("🔍 Tabel Hasil Per Pasien (Confusion Matrix)", "🔍 Results per Patient (Confusion Matrix)"))
    sel1, sel2 = st.columns(2)
    cm_model = sel1.selectbox("Model", [m for m in ["Ensemble", "LR", "XGB", "RF", "DT"] if m in ops[OP_ORDER[1]]["test"]],
                              format_func=model_short, key="cm_model")
    cm_ops = [k for k in OP_ORDER if k in ops]
    cm_op = sel2.selectbox(L("Tingkat kewaspadaan", "Alert level"), cm_ops, index=min(1, len(cm_ops) - 1),
                           format_func=op_name, key="cm_op")
    t = ops[cm_op]["test"][cm_model]
    real, judged, cnt, mean_c = L("Kenyataan", "Actual"), L("Penilaian model", "Model decision"), L("Jumlah", "Count"), L("Arti", "Meaning")
    pos, neg, flag, noflag = L("Pasien stroke", "Stroke patients"), L("Tidak stroke", "No stroke"), L("Ditandai berisiko", "Flagged"), L("Tidak ditandai", "Not flagged")
    cm = pd.DataFrame([
        {real: pos, judged: flag, cnt: t["TP"], mean_c: L("Terdeteksi", "Detected")},
        {real: pos, judged: noflag, cnt: t["FN"], mean_c: L("Terlewat", "Missed")},
        {real: neg, judged: flag, cnt: t["FP"], mean_c: L("Alarm palsu", "False alarm")},
        {real: neg, judged: noflag, cnt: t["TN"], mean_c: L("Benar tidak ditandai", "Correctly not flagged")},
    ])
    base = alt.Chart(cm).encode(x=alt.X(f"{judged}:N", sort=[flag, noflag], title=None, axis=alt.Axis(labelAngle=0)),
                                y=alt.Y(f"{real}:N", sort=[pos, neg], title=None))
    heat = base.mark_rect().encode(color=alt.Color(f"{cnt}:Q", scale=alt.Scale(scheme="blues"), legend=None),
                                   tooltip=[real, judged, cnt, mean_c])
    txt = base.mark_text(fontSize=16, fontWeight="bold").encode(
        text=alt.Text(f"{cnt}:Q", format=".0f"),
        color=alt.condition(alt.datum[cnt] > float(cm[cnt].max()) / 2, alt.value("white"), alt.value("black")))
    show_chart((heat + txt).properties(height=260, width=520), stretch=False)
    st.caption(L(f"Terdeteksi {int(t['TP'])}, terlewat {int(t['FN'])}, alarm palsu {int(t['FP'])}, benar tidak ditandai {int(t['TN'])}.",
                 f"Detected {int(t['TP'])}, missed {int(t['FN'])}, false alarms {int(t['FP'])}, correctly not flagged {int(t['TN'])}."))

    st.subheader(L("🌿 Faktor yang Paling Berpengaruh", "🌿 Most Influential Factors"))
    fr = rep["feature_rank"]["mean_rank"].sort_values()
    fc, sc = L("Faktor", "Factor"), L("Skor", "Score")
    fdf = pd.DataFrame({fc: [feature_label(i) for i in fr.index], sc: (len(fr) + 1 - fr.values)})
    show_chart(alt.Chart(fdf).mark_bar(color=GREEN).encode(
        y=alt.Y(f"{fc}:N", sort="-x", title=None),
        x=alt.X(f"{sc}:Q", title=L("Skor pengaruh (makin panjang makin berpengaruh)", "Influence score (longer means more influence)")),
        tooltip=[fc, sc]).properties(height=320))
    st.caption(L("Peringkat gabungan dari beberapa metode seleksi fitur (filter, wrapper, embedded, dan permutation importance).",
                 "Combined ranking from several feature selection methods (filter, wrapper, embedded, and permutation importance)."))

    st.subheader(L("🧩 Siapa yang masih terlewat?", "🧩 Who is still missed?"))
    prof = rep.get("fn_profile")
    if prof is not None and "status" in prof:
        miss, hit = prof[prof["status"].str.startswith("FN")], prof[prof["status"].str.startswith("TP")]
        if len(miss) and len(hit):
            a1, a2 = num(miss["age"].mean()), num(hit["age"].mean())
            g1_, g2_ = num(miss["avg_glucose_level"].mean()), num(hit["avg_glucose_level"].mean())
            h = int(miss["hypertension"].sum())
            st.write(L(
                f"Dari {len(prof)} pasien stroke di data uji, **{len(miss)} tetap terlewat** pada tingkat Alert. "
                f"Rata-rata usia mereka **{a1} tahun**, sedangkan yang terdeteksi {a2} tahun. Rata-rata gula darah mereka "
                f"**{g1_} mg/dL**, sedangkan yang terdeteksi {g2_} mg/dL. Sebanyak **{h} dari {len(miss)}** punya hipertensi.",
                f"Of the {len(prof)} stroke patients in the test data, **{len(miss)} are still missed** at the Alert level. "
                f"Their average age is **{a1} years**, against {a2} years for the detected patients. Their average glucose "
                f"level is **{g1_} mg/dL**, against {g2_} mg/dL for the detected patients. **{h} of {len(miss)}** have hypertension."))
            comp = pd.DataFrame({L("Kelompok", "Group"): [L("Terlewat", "Missed"), L("Terdeteksi", "Detected")],
                                 L("Usia rata-rata (tahun)", "Average age (years)"): [miss["age"].mean(), hit["age"].mean()],
                                 L("Gula darah rata-rata (mg/dL)", "Average glucose (mg/dL)"):
                                     [miss["avg_glucose_level"].mean(), hit["avg_glucose_level"].mean()]})
            st.dataframe(comp.round(1), hide_index=True)
    st.subheader(L("📝 Insight Tambahan", "📝 Further Insight"))
    st.info(L(
        "Pasien stroke yang terlewat umumnya **masih muda dan tanpa faktor risiko yang tercatat** (tidak ada hipertensi atau "
        "penyakit jantung, gula darah normal). Data yang tersedia tidak cukup untuk membedakan mereka dari orang sehat, "
        "sehingga ini adalah **batas kemampuan data**, bukan kesalahan pemilihan model. Karena itu hasil model hanya boleh "
        "dipakai sebagai **skrining awal**.",
        "The missed stroke patients are mostly **young and have no recorded risk factors** (no hypertension or heart "
        "disease, normal glucose). The available data cannot tell them apart from healthy people, which is a **limit of "
        "the data** rather than a wrong choice of model. The model should therefore be used only for **early screening**."))


# ================================================================ HALAMAN 3: PREDIKSI STROKE
def ui_spec(f):
    return {
        "age": dict(kind="number", label=L("Usia (tahun)", "Age (years)"), min=0.0, max=100.0, value=60.0, step=1.0),
        "avg_glucose_level": dict(kind="number", label=L("Kadar gula darah rata-rata (mg/dL)", "Average glucose level (mg/dL)"),
                                  min=40.0, max=300.0, value=100.0, step=1.0),
        "bmi": dict(kind="number", label="BMI (kg/m²)", min=10.0, max=70.0, value=27.0, step=0.1, optional=True),
        "hypertension": dict(kind="binary", label=L("Punya hipertensi (tekanan darah tinggi)?", "Has hypertension (high blood pressure)?")),
        "heart_disease": dict(kind="binary", label=L("Punya penyakit jantung?", "Has heart disease?")),
        "gender": dict(kind="choice", label=L("Jenis kelamin", "Gender"),
                       options={"Female": L("Perempuan", "Female"), "Male": L("Laki-laki", "Male")}),
        "ever_married": dict(kind="choice", label=L("Pernah menikah?", "Ever married?"), options={"Yes": L("Ya", "Yes"), "No": L("Tidak", "No")}),
        "work_type": dict(kind="choice", label=L("Jenis pekerjaan", "Work type"),
                          options={"Private": L("Swasta", "Private sector"), "Self-employed": L("Wiraswasta", "Self-employed"),
                                   "Govt_job": L("Pegawai pemerintah", "Government job"), "children": L("Anak-anak", "Child"),
                                   "Never_worked": L("Tidak pernah bekerja", "Never worked")}),
        "Residence_type": dict(kind="choice", label=L("Tempat tinggal", "Residence type"),
                               options={"Urban": L("Perkotaan", "Urban"), "Rural": L("Pedesaan", "Rural")}),
        "smoking_status": dict(kind="choice", label=L("Status merokok", "Smoking status"),
                               options={"never smoked": L("Tidak pernah merokok", "Never smoked"),
                                        "formerly smoked": L("Mantan perokok", "Former smoker"),
                                        "smokes": L("Perokok aktif", "Current smoker"), "Unknown": L("Tidak diketahui", "Unknown")}),
    }.get(f)


def render_inputs(features):
    values, cols = {}, st.columns(2)
    for i, f in enumerate(features):
        spec = ui_spec(f)
        with cols[i % 2]:
            if spec["kind"] == "number":
                # Widget di dalam st.form tidak memicu rerun, jadi kolom isian tidak boleh di-disable oleh checkbox.
                unknown = spec.get("optional") and st.checkbox(
                    L(f"{spec['label']} tidak diketahui (isian di bawah diabaikan)", f"{spec['label']} unknown (the input below is ignored)"),
                    key=f"unk_{f}")
                val = st.number_input(spec["label"], min_value=spec["min"], max_value=spec["max"], value=spec["value"],
                                      step=spec["step"], key=f)
                values[f] = np.nan if unknown else float(val)
            elif spec["kind"] == "binary":
                # nilai widget disimpan sebagai 0/1 agar tidak berubah saat bahasa diganti
                values[f] = st.selectbox(spec["label"], [0, 1], format_func=lambda v: L("Ya", "Yes") if v else L("Tidak", "No"), key=f)
            else:
                opts = spec["options"]
                values[f] = st.selectbox(spec["label"], list(opts), format_func=lambda k, o=opts: o[k], key=f)
    return values


def predict_all(art, row):
    probs = {n: float(m.predict_proba(row)[0, 1]) for n, m in art["models"].items()}
    members = art.get("ensemble_members", list(art["models"]))
    probs["Ensemble"] = float(np.mean([probs[n] for n in members]))
    return probs


def page_predict():
    art = need_model()
    ops, features = art["operating_points"], art["features"]
    avail = [k for k in OP_ORDER if k in ops]
    unsupported = [f for f in features if ui_spec(f) is None]
    if unsupported:
        st.error(L(f"Faktor belum didukung oleh form: {unsupported}", f"Factors not supported by the form: {unsupported}"))
        st.stop()
    mismatch = version_mismatches(art)
    if mismatch:
        st.warning(L("Versi library berbeda dari saat model dibuat, jadi hasil bisa tidak akurat. Gunakan `requirements.txt` dari notebook.",
                     "Library versions differ from those used to build the model, so results may be inaccurate. Use the notebook's `requirements.txt`.")
                   + "\n\n- " + "\n- ".join(mismatch))

    st.title(L("🔮 Prediksi Risiko Stroke", "🔮 Stroke Risk Prediction"))
    st.caption(L("Alat bantu skrining awal berbasis data. **Bukan alat diagnosis** dan tidak menggantikan dokter.",
                 "A data-based early screening aid. **Not a diagnostic tool** and no substitute for a doctor."))

    # ---- Langkah 1: tingkat kewaspadaan (dijelaskan SEBELUM form)
    st.subheader(L("Langkah 1. Pilih tingkat kewaspadaan", "Step 1. Choose an alert level"))
    st.write(L(
        "Model menghitung persentase risiko stroke. Tingkat kewaspadaan menentukan batas persentase yang dianggap perlu diperiksa, di mana pada tingkat yang lebih tinggi batasnya lebih rendah, sehingga lebih banyak pasien stroke tertangkap, namun lebih banyak orang sehat ikut diminta periksa.",
        "The model calculates a stroke risk percentage. The alert level sets the percentage at which a check-up is advised: a higher level means a lower threshold, so more stroke patients are caught, but more healthy people are also asked to get checked."))
    rows = []
    for k in avail:
        t, c = ops[k]["test"]["Ensemble"], ops[k]["cv"]["Ensemble"]
        rows.append({L("Pilihan", "Level"): op_name(k),
                     L("Diminta periksa bila risiko ≥", "Check-up advised when risk ≥"): pct(ops[k]["thresholds"]["Ensemble"], 1),
                     L("Dari 100 pasien stroke, terdeteksi (data latih)", "Out of 100 stroke patients, detected (training data)"): f"± {c['Recall'] * 100:.0f}",
                     L("Dari 100 pasien stroke, terdeteksi (data uji)", "Out of 100 stroke patients, detected (test data)"): f"± {t['Recall'] * 100:.0f}",
                     L("Dari 100 orang sehat, ikut ditandai", "Out of 100 healthy people, flagged"): f"± {t['FPR'] * 100:.0f}"})
    st.table(pd.DataFrame(rows).set_index(L("Pilihan", "Level")))
    st.caption(L("Angka \"data latih\" berasal dari lebih banyak pasien stroke tetapi batasnya dipilih dari data itu sendiri. "
                 "Angka \"data uji\" lebih jujur tetapi hanya memuat 50 pasien stroke. Keduanya perkiraan.",
                 "The training figures come from more stroke patients, but the thresholds were chosen on those same data. "
                 "The test figures are fairer but cover only 50 stroke patients. Both are estimates."))
    default_idx = avail.index("waspada") if "waspada" in avail else 0
    choice = st.radio(L("Tingkat kewaspadaan:", "Alert level:"), avail, index=default_idx, horizontal=True,
                      format_func=op_name, key="op_choice")
    with st.container(border=True):
        arti, cocok = op_info(choice)
        st.markdown(f"**{op_name(choice)}**")
        st.write(arti)
        st.write(cocok)

    with st.expander(L("⚙️ Pengaturan lanjutan (opsional)", "⚙️ Advanced settings (optional)")):
        model_choice = st.selectbox(L("Model yang dipakai", "Model"), ["Ensemble"] + list(art["models"]),
                                    format_func=model_label, help=L("Biarkan pada pilihan pertama jika ragu.", "Keep the first option if unsure."))
        if model_choice in ("RF", "DT"):
            st.caption(L("Persentase model ini tidak sebanding dengan model lain karena dilatih dengan pembobotan kelas.",
                         "This model's percentages are not comparable with the other models because it was trained with class weighting."))
    with st.expander(L("📖 Penjelasan istilah", "📖 Terms")):
        st.markdown(L(
            "- **Perkiraan risiko**: persentase peluang stroke menurut model, dari data pasien yang mirip.\n"
            "- **Batas risiko**: persentase yang, bila dilewati, membuat seseorang disarankan periksa. Ditentukan oleh tingkat kewaspadaan.\n"
            "- **Alarm palsu**: orang sehat yang ikut ditandai. Dampaknya hanya pemeriksaan tambahan.\n"
            "- **Terlewat**: pasien stroke yang tidak ditandai model. Ini yang ingin diperkecil.",
            "- **Estimated risk**: the model's percentage chance of stroke, based on similar patients.\n"
            "- **Risk threshold**: the percentage above which a check-up is advised. It is set by the alert level.\n"
            "- **False alarm**: a healthy person who is flagged. The consequence is only an extra check-up.\n"
            "- **Missed**: a stroke patient the model does not flag. This is what we want to reduce."))

    # ---- Langkah 2: data pasien
    st.subheader(L("Langkah 2. Isi data", "Step 2. Enter the data"))
    with st.form("input_form"):
        values = render_inputs(features)
        submitted = st.form_submit_button(L("Hitung risiko", "Calculate risk"), type="primary")
    if submitted:
        st.session_state["row"] = pd.DataFrame([values])[features]

    # ---- Langkah 3: hasil
    if "row" in st.session_state:
        st.subheader(L("Langkah 3. Hasil", "Step 3. Result"))
        probs = predict_all(art, st.session_state["row"])
        thr_map = ops[choice]["thresholds"]
        prob, thr = probs[model_choice], thr_map[model_choice]
        flagged = prob >= thr
        c1, c2, c3 = st.columns(3)
        c1.metric(L("Perkiraan risiko stroke", "Estimated stroke risk"), pct(prob, 1))
        c2.metric(L(f"Batas risiko ({OP_NAME[choice]})", f"Risk threshold ({OP_NAME[choice]})"), pct(thr, 1))
        if model_choice in ("RF", "DT"):
            c3.metric(L("Posisi terhadap batas", "Position relative to threshold"),
                      L("Di atas batas", "Above threshold") if flagged else L("Di bawah batas", "Below threshold"))
        else:
            c3.metric(L("Dibanding rata-rata pasien", "Compared with the average patient"), num(prob / BASE_RATE, 1) + L(" kali", "×"),
                      help=L(f"Rata-rata pasien di data memiliki risiko sekitar {pct(BASE_RATE, 1)}.",
                             f"The average patient in the data has a risk of about {pct(BASE_RATE, 1)}."))
        ket, pc = L("Keterangan", "Item"), L("Persen", "Percent")
        labels = [L("Perkiraan risiko Anda", "Your estimated risk"), L("Batas risiko", "Risk threshold"), L("Rata-rata semua pasien", "Average of all patients")]
        bars = pd.DataFrame({ket: labels, pc: [prob * 100, thr * 100, BASE_RATE * 100]})
        show_chart(alt.Chart(bars).mark_bar().encode(
            y=alt.Y(f"{ket}:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            x=alt.X(f"{pc}:Q", title=f"{pc} (%)"),
            color=alt.Color(f"{ket}:N", legend=None, scale=alt.Scale(domain=labels, range=[RED if flagged else GREEN, ORANGE, GRAY])),
            tooltip=[ket, alt.Tooltip(f"{pc}:Q", format=".1f")]).properties(height=170))
        if flagged:
            st.warning(L("**Risiko melewati batas** pada tingkat kewaspadaan ini. Sebaiknya konsultasikan kondisi ini dengan tenaga kesehatan.",
                         "**The risk is above the threshold** at this alert level. Consider discussing this with a health professional."))
        else:
            st.success(L("**Risiko di bawah batas.** Ini bukan jaminan bebas stroke, terutama bila ada gejala. "
                         "Segera ke fasilitas kesehatan bila muncul tanda stroke (lihat halaman Berita & Informasi).",
                         "**The risk is below the threshold.** This does not guarantee freedom from stroke, especially if symptoms "
                         "are present. Seek care immediately if stroke signs appear (see the News & Information page)."))
        with st.expander(L("Hasil semua model", "Results of all models")):
            st.dataframe(pd.DataFrame({
                "Model": [model_short(n) for n in probs],
                L("Perkiraan risiko", "Estimated risk"): [pct(probs[n], 1) for n in probs],
                L("Batas risiko", "Risk threshold"): [pct(thr_map[n], 1) for n in probs],
                L("Posisi", "Position"): [L("Di atas batas", "Above threshold") if probs[n] >= thr_map[n] else L("Di bawah batas", "Below threshold")
                                          for n in probs]}), hide_index=True)
            st.caption(L("Hasil antar model bisa berbeda. Gunakan model gabungan sebagai acuan.",
                         "Models can disagree. Use the ensemble as the reference."))


# ================================================================ HALAMAN 4: PENELITIAN SERUPA
# Data bibliografi di bawah diverifikasi dari halaman penerbit/arsip (judul, penulis, tahun, jurnal, DOI).
# Kolom "temuan" hanya memuat hal yang tertulis pada abstrak/isi artikel. Daftar lengkap ada di artikel.
REFERENSI = [
    dict(judul="Evaluating machine learning models for stroke prediction based on clinical variables",
         penulis=["Patrick O. Akinwumi", "Stephen Ojo", "Thomas I. Nathaniel", "dkk."],
         tahun=2025, sumber="Frontiers in Neurology, 16:1668420", metode="LR, RF, Gradient Boosting, SVM, KNN",
         temuan="Membandingkan lima algoritma pada dataset Kaggle setelah koreksi ketidakseimbangan kelas, dengan metrik "
                "akurasi, ROC-AUC, dan confusion matrix.",
         url="https://doi.org/10.3389/fneur.2025.1668420"),
    dict(judul="Predicting Stroke Risk Using Machine Learning: A Data-Driven Approach to Early Detection and Prevention",
         penulis=["Muhammed Sutcu", "Dana Jouda", "Baris Yildiz", "Juliano Katrib", "Khaled Mohamad Almustafa"],
         tahun=2025, sumber="Stroke Research and Treatment, 2025:2892726",
         metode="Decision tree, boosting (Gradient Boosting, XGBoost, AdaBoost, CatBoost), KNN, Naive Bayes, klasterisasi, analisis survival",
         temuan="Memakai 5.110 data yang sama dengan proyek ini. Recall ketujuh model hanya 0,011 sampai 0,404 (tertinggi Naive Bayes, "
                "0,404), sedangkan XGBoost memberi keseimbangan precision dan recall terbaik. Penulis menyarankan penyesuaian "
                "ambang probabilitas untuk menaikkan sensitivitas.",
         url="https://doi.org/10.1155/srat/2892726"),
    dict(judul="Predicting stroke risk: An effective stroke prediction model based on neural networks",
         penulis=["A. Gupta", "N. Mishra", "N. Jatana", "dkk."], tahun=2025,
         sumber="Journal of Neurorestoratology, 13(1)", metode="Delapan algoritma pembelajaran mesin, termasuk jaringan saraf tiruan",
         temuan="Menerapkan delapan algoritma pembelajaran mesin untuk memprediksi risiko stroke pada dataset klinis publik.",
         url="https://doi.org/10.1016/j.jnrt.2024.100156"),
    dict(judul="Stroke risk prediction with machine learning techniques",
         penulis=["Elias Dritsas", "Maria Trigka"], tahun=2022, sumber="Sensors, 22(13):4670",
         metode="Teknik pembelajaran mesin untuk prediksi risiko stroke",
         temuan="Penelitian rujukan yang banyak dikutip dalam prediksi stroke berbasis data klinis.",
         url="https://doi.org/10.3390/s22134670"),
    dict(judul="A predictive analytics approach for stroke prediction using machine learning and neural networks",
         penulis=["S. Dev", "H. W. Wang", "C. S. Nwosu", "dkk."], tahun=2022, sumber="Healthcare Analytics, 2:100032",
         metode="Pembelajaran mesin dan jaringan saraf tiruan",
         temuan="Pendekatan analitik prediktif untuk stroke dengan pembelajaran mesin dan jaringan saraf tiruan.",
         url="https://doi.org/10.1016/j.health.2022.100032"),
    dict(judul="A hybrid machine learning approach to cerebral stroke prediction based on imbalanced medical dataset",
         penulis=["Tianyu Liu", "Wenhui Fan", "Cheng Wu"], tahun=2019, sumber="Artificial Intelligence in Medicine, 101:101723",
         metode="Pendekatan hibrida pembelajaran mesin untuk data tidak seimbang",
         temuan="Mengusulkan pendekatan hibrida untuk memprediksi stroke serebral pada data medis yang sangat tidak seimbang.",
         url="https://doi.org/10.1016/j.artmed.2019.101723"),
    dict(judul="Stroke Prediction with Machine Learning Methods among Older Chinese",
         penulis=["Yafei Wu", "Ya Fang"], tahun=2020, sumber="Int. J. Environ. Res. Public Health, 17(6):1828",
         metode="Regresi logistik teregularisasi, SVM, Random Forest, dengan teknik penyeimbangan data",
         temuan="Pada data tidak seimbang ketiga model hampir tidak menangkap kasus stroke (sensitivitas mendekati 0, AUC sekitar 0,5); "
                "penyeimbangan data menaikkan AUC secara signifikan.",
         url="https://doi.org/10.3390/ijerph17061828"),
    dict(judul="Stroke Disease Detection and Prediction Using Robust Learning Approaches",
         penulis=["Tahia Tazin", "Md Nur Alam", "Nahian Nakiba Dola", "dkk."], tahun=2021,
         sumber="Journal of Healthcare Engineering, 2021:7633381", metode="LR, Decision Tree, Random Forest, voting classifier",
         temuan="Pada Stroke Prediction Dataset yang sama, Random Forest memberi akurasi tertinggi (sekitar 96%).",
         url="https://doi.org/10.1155/2021/7633381"),
    dict(judul="An Explainable Machine Learning Pipeline for Stroke Prediction on Imbalanced Data",
         penulis=["Christos Kokkotis", "Georgios Giarmatzis", "Erasmia Giannakou", "dkk."], tahun=2022,
         sumber="Diagnostics, 12(10):2392", metode="Pipeline pembelajaran mesin yang dapat dijelaskan (explainable ML)",
         temuan="Membangun model prediksi stroke yang dapat dijelaskan pada data 43.400 subjek dengan ketidakseimbangan kelas yang ekstrem.",
         url="https://doi.org/10.3390/diagnostics12102392"),
    dict(judul="Predicting stroke occurrences: a stacked machine learning approach with feature selection and data preprocessing",
         penulis=["Pritam Chakraborty", "Anjan Bandyopadhyay", "Preeti Padma Sahu", "dkk."], tahun=2024,
         sumber="BMC Bioinformatics, 25:329", metode="PCA dan stacking ensemble",
         temuan="Menggabungkan PCA dan stacking ensemble untuk prediksi stroke dan melaporkan akurasi 98,6%.",
         url="https://doi.org/10.1186/s12859-024-05866-8"),
    dict(judul="Analisis Performa Algoritma Machine Learning pada Prediksi Penyakit Cerebrovascular Accidents",
         penulis=["Robi Aziz Zuama", "Syaifur Rahmatullah", "Yuri Yuliani"], tahun=2022,
         sumber="Jurnal Media Informatika Budidarma, 6(1):531-534", metode="MLP, KNN, Decision Tree, Random Forest",
         temuan="Penelitian nasional yang membandingkan empat algoritma dan melaporkan akurasi hingga 99,99% pada 10-fold cross validation.",
         url="https://doi.org/10.30865/mib.v6i1.3488"),
    dict(judul="A systematic review of machine learning models for predicting outcomes of stroke with structured data",
         penulis=["Wenjuan Wang", "Martin Kiik", "Niels Peek", "dkk."], tahun=2020, sumber="PLoS ONE, 15(6):e0234722",
         metode="Tinjauan sistematis",
         temuan="Penggunaan ML untuk prediksi luaran stroke meningkat, tetapi validasi eksternal jarang dan model jarang dilaporkan "
                "cukup rinci untuk direproduksi.",
         url="https://doi.org/10.1371/journal.pone.0234722"),
]

# Terjemahan bahasa Inggris untuk kolom metode dan temuan (urutan sama dengan REFERENSI)
REF_EN = [
    [
        "LR, RF, Gradient Boosting, SVM, KNN",
        "Compares five algorithms on the Kaggle dataset after correcting the class imbalance, using accuracy, ROC-AUC, and the confusion matrix."
    ],
    [
        "Decision tree, boosting (Gradient Boosting, XGBoost, AdaBoost, CatBoost), KNN, Naive Bayes, clustering, survival analysis",
        "Uses the same 5,110 records as this project. Recall of the seven models was only 0.011 to 0.404, highest for Naive Bayes, while XGBoost gave the best balance of precision and recall. The authors suggest adjusting the probability threshold to raise sensitivity."
    ],
    [
        "Eight machine learning algorithms, including a neural network",
        "Applies eight machine learning algorithms to predict stroke risk on a public clinical dataset."
    ],
    [
        "Machine learning techniques for stroke risk prediction",
        "A widely cited reference study on stroke prediction from clinical data."
    ],
    [
        "Machine learning and neural networks",
        "A predictive analytics approach to stroke using machine learning and neural networks."
    ],
    [
        "Hybrid machine learning approach for imbalanced data",
        "Proposes a hybrid approach to predict cerebral stroke on highly imbalanced medical data."
    ],
    [
        "Regularized logistic regression, SVM, random forest, with data balancing",
        "On imbalanced data the three models caught almost no stroke cases, with sensitivity near 0 and AUC around 0.5. Balancing the data raised AUC significantly."
    ],
    [
        "LR, decision tree, random forest, voting classifier",
        "On the same Stroke Prediction Dataset, random forest gave the highest accuracy, about 96%."
    ],
    [
        "Explainable machine learning pipeline",
        "Builds an explainable stroke prediction model on 43,400 subjects with extreme class imbalance."
    ],
    [
        "PCA and a stacking ensemble",
        "Combines PCA and a stacking ensemble for stroke prediction and reports 98.6% accuracy."
    ],
    [
        "MLP, KNN, decision tree, random forest",
        "An Indonesian study comparing four algorithms that reports accuracy up to 99.99% under 10-fold cross-validation."
    ],
    [
        "Systematic review",
        "Use of ML for predicting stroke outcomes is growing, but external validation is rare and models are seldom reported in enough detail to be reproduced."
    ]
]


def ref_view(i):
    r = dict(REFERENSI[i])
    if lang() == "en":
        r["metode"], r["temuan"] = REF_EN[i]
        r["penulis"] = [p.replace("dkk.", "et al.") for p in r["penulis"]]
    return r


def _ref_label(i):
    r = ref_view(i)
    penulis = r["penulis"][0] + (L(" dkk.", " et al.") if len(r["penulis"]) > 1 else "")
    return f"{r['judul']} ({penulis}, {r['tahun']})"


def page_related():
    st.title(L("📚 Penelitian Serupa", "📚 Related Studies"))
    st.write(L("Beberapa penelitian lain tentang prediksi stroke dengan pembelajaran mesin, sebagai pembanding proyek ini.",
               "Other studies on stroke prediction with machine learning, for comparison with this project."))
    pilih = st.selectbox(L("Pilih penelitian:", "Choose a study:"), range(len(REFERENSI)), format_func=_ref_label)
    r = ref_view(pilih)
    st.divider()
    left, right = st.columns([1, 2])
    with left:
        st.subheader(L("Penulis", "Authors"))
        for p in r["penulis"]:
            st.markdown(f"- {p}")
    with right:
        a, b = st.columns(2)
        with a.container(border=True):
            st.markdown(f"**{L('Tahun', 'Year')}**\n\n{r['tahun']}")
        with b.container(border=True):
            st.markdown(f"**{L('Terbit di', 'Published in')}**\n\n{r['sumber']}")
        with st.container(border=True):
            st.markdown(f"**{L('Metode', 'Methods')}**\n\n{r['metode']}")
    st.subheader(L("Ringkasan", "Summary"))
    st.write(r["temuan"])
    st.link_button(L("🔗 Buka artikel", "🔗 Open article"), r["url"])

    st.subheader(L("Daftar semua penelitian", "All studies"))
    rows = sorted((ref_view(i) for i in range(len(REFERENSI))), key=lambda x: -x["tahun"])
    st.dataframe(pd.DataFrame([{L("Tahun", "Year"): x["tahun"], L("Judul", "Title"): x["judul"],
                                L("Terbit di", "Published in"): x["sumber"], L("Metode", "Methods"): x["metode"]} for x in rows]),
                 hide_index=True)
    st.subheader(L("Posisi penelitian ini", "Where this project stands"))
    st.info(L(
        "Penelitian Sutcu dkk. (2025) pada dataset yang sama melaporkan recall yang rendah, antara 0,011 dan 0,404. "
        "Proyek ini menurunkan **batas risiko** yang dipilih dari data latih sehingga sekitar **84%** pasien stroke di data uji "
        "terdeteksi, dengan konsekuensi sekitar sepertiga orang sehat ikut ditandai. Kedua angka itu **tidak setara langsung** "
        "karena titik operasinya berbeda: yang satu mengejar akurasi, yang satu mengejar recall.",
        "Sutcu et al. (2025) reported low recall on the same dataset, between 0.011 and 0.404. This project lowers the "
        "**risk threshold**, chosen on the training data, so that about **84%** of the stroke patients in the test data are "
        "detected, at the cost of flagging about one third of healthy people. The two figures are **not directly comparable** "
        "because the operating points differ: one targets accuracy, the other targets recall."))
    st.caption(L("Halaman ini memuat penelitian prediksi stroke yang paling relevan. Daftar pustaka lengkap ada di artikel proyek.",
                 "This page lists the most relevant stroke prediction studies. The full reference list is in the project article."))


# ================================================================ HALAMAN 5: BERITA & INFORMASI
# Fakta di bawah bersumber dari WHO dan fact sheet stroke global (GBD 2023 / World Stroke Organization).
FAKTA_TETAP = [
    "Stroke terjadi ketika aliran darah ke otak terganggu, bisa karena **sumbatan** (stroke iskemik) atau **pembuluh darah pecah** (stroke hemoragik). (WHO)",
    "**Hipertensi** adalah penyumbang terbesar stroke. Penderita hipertensi berisiko hampir **tiga kali lipat** dibanding yang tidak. (WHO)",
    "Pada tahun 2023 stroke adalah **penyebab kematian nomor dua di dunia** setelah penyakit jantung iskemik, dan nomor tiga untuk kematian dan kecacatan gabungan. (GBD 2023)",
    "Sekitar **83%** beban stroke di dunia berkaitan dengan faktor risiko yang **bisa diubah**, terutama tekanan darah sistolik yang tinggi. (GBD 2023)",
    "Pada tahun 2021 diperkirakan ada **11,9 juta** kasus stroke baru di dunia. (WHO)",
    "**TIA** (transient ischaemic attack) adalah gejala mirip stroke yang hanya berlangsung beberapa menit dan tidak menimbulkan kerusakan jangka panjang, tetapi tetap perlu diperiksa. (WHO)",
    "Faktor risiko yang **tidak bisa diubah** adalah usia dan riwayat stroke sebelumnya. (WHO)",
]
FAKTA_EN = [
    "A stroke happens when blood flow to the brain is disrupted, either by a **blockage** (ischaemic stroke) or a **burst blood vessel** (haemorrhagic stroke). (WHO)",
    "**Hypertension** is the largest contributor to stroke. People with hypertension have almost **three times** the risk of those without it. (WHO)",
    "In 2023 stroke was the **second leading cause of death worldwide** after ischaemic heart disease, and the third leading cause of death and disability combined. (GBD 2023)",
    "About **83%** of the global stroke burden is linked to **modifiable** risk factors, above all high systolic blood pressure. (GBD 2023)",
    "An estimated **11.9 million** new strokes occurred worldwide in 2021. (WHO)",
    "A **TIA** (transient ischaemic attack) causes stroke-like symptoms that last only minutes and leave no lasting damage, but it still needs to be checked. (WHO)",
    "The risk factors that **cannot be changed** are age and a previous stroke. (WHO)"
]
SUMBER = [
    ("WHO: Stroke (lembar fakta)", "https://www.who.int/news-room/fact-sheets/detail/Stroke"),
    ("WHO: Penyakit kardiovaskular (gejala dan pencegahan)", "https://www.who.int/News-Room/Fact-Sheets/Detail/Cardiovascular-Diseases-(Cvds)"),
    ("Lembar Fakta Stroke Global 1990-2023 (Global Burden of Disease)", "https://pmc.ncbi.nlm.nih.gov/articles/PMC13327665/"),
    ("World Stroke Organization: Global Stroke Fact Sheet 2025", "https://pmc.ncbi.nlm.nih.gov/articles/PMC11786524/"),
]
SUMBER_EN = ["WHO: Stroke (fact sheet)", "WHO: Cardiovascular diseases (symptoms and prevention)", "Global Stroke Fact Sheet 1990-2023 (Global Burden of Disease)", "World Stroke Organization: Global Stroke Fact Sheet 2025"]


def page_news():
    st.title(L("📰 Berita & Informasi", "📰 News & Information"))
    st.subheader(L("🧠 Fakta Menarik Tentang Stroke", "🧠 Facts About Stroke"))
    fakta = list(FAKTA_EN if lang() == "en" else FAKTA_TETAP)
    df, _ = load_data()
    if df is not None:
        a = df.groupby("stroke")["age"].mean()
        h = df.groupby("hypertension")["stroke"].mean()
        fakta += [
            L(f"Di dataset proyek ini, rata-rata usia pasien stroke **{num(a[1], 1)} tahun**, sedangkan yang tidak stroke **{num(a[0], 1)} tahun**.",
              f"In this project's dataset, stroke patients are on average **{num(a[1], 1)} years** old, against **{num(a[0], 1)} years** for patients without stroke."),
            L(f"Di dataset proyek ini, **{pct(h[1], 1)}** pasien dengan hipertensi pernah stroke, dibanding **{pct(h[0], 1)}** pada yang tidak hipertensi.",
              f"In this project's dataset, **{pct(h[1], 1)}** of patients with hypertension have had a stroke, against **{pct(h[0], 1)}** of those without hypertension."),
        ]
    # simpan nomor fakta (bukan teksnya) agar ikut berganti bahasa
    if st.button(L("🎲 Dapatkan Fakta Acak", "🎲 Show a Random Fact")):
        st.session_state["fakta_idx"] = random.randrange(len(fakta))
    idx = st.session_state.get("fakta_idx")
    st.success(fakta[idx] if idx is not None and idx < len(fakta) else
               L("Tekan tombol di atas untuk menampilkan satu fakta tentang stroke.", "Press the button above to show a fact about stroke."))

    st.subheader(L("🚨 Kenali Tanda Stroke", "🚨 Recognize the Signs of Stroke"))
    st.write(L("Tanda stroke muncul **tiba-tiba**. Tanda yang paling umum menurut WHO:",
               "Stroke signs appear **suddenly**. The most common signs according to WHO:"))
    c1, c2 = st.columns(2)
    c1.markdown(L(
        "- Lemah mendadak pada **wajah, lengan, atau tungkai**, biasanya di satu sisi tubuh\n"
        "- **Kebas** mendadak pada wajah, lengan, atau tungkai, terutama di satu sisi\n"
        "- **Bingung**, sulit bicara, atau sulit memahami pembicaraan",
        "- Sudden weakness of the **face, arm, or leg**, usually on one side of the body\n"
        "- Sudden **numbness** of the face, arm, or leg, especially on one side\n"
        "- **Confusion**, trouble speaking, or trouble understanding speech"))
    c2.markdown(L(
        "- **Gangguan penglihatan** pada satu atau kedua mata\n"
        "- Sulit berjalan, **pusing**, atau hilang keseimbangan dan koordinasi\n"
        "- **Sakit kepala hebat** tanpa sebab yang jelas",
        "- **Trouble seeing** in one or both eyes\n"
        "- Trouble walking, **dizziness**, or loss of balance and coordination\n"
        "- **Severe headache** with no known cause"))
    st.error(L("**Bila tanda-tanda ini muncul, segera hubungi layanan gawat darurat (119 di Indonesia) atau bawa ke IGD terdekat.** "
               "Pada stroke, setiap menit berarti. Jangan menunggu gejala hilang sendiri.",
               "**If these signs appear, call emergency services right away (119 in Indonesia) or go to the nearest emergency "
               "department.** With stroke, every minute counts. Do not wait for symptoms to go away."))

    st.subheader(L("🛡️ Cara Menurunkan Risiko", "🛡️ How to Lower Your Risk"))
    st.markdown(L(
        "- **Kendalikan tekanan darah tinggi** dengan gaya hidup sehat dan pengobatan yang tepat.\n"
        "- **Kurangi atau hentikan rokok** dan hindari asap rokok orang lain.\n"
        "- Jaga **kadar gula darah** dan **berat badan** tetap sehat.\n"
        "- Periksakan diri secara berkala, terutama bila berusia lanjut atau memiliki faktor risiko.",
        "- **Control high blood pressure** with a healthy lifestyle and the right treatment.\n"
        "- **Cut down or stop smoking** and avoid second-hand smoke.\n"
        "- Keep **blood glucose** and **body weight** at healthy levels.\n"
        "- Get regular check-ups, especially at an older age or with risk factors."))

    st.subheader(L("🔗 Sumber Informasi", "🔗 Information Sources"))
    for i, (nama, url) in enumerate(SUMBER):
        st.link_button(SUMBER_EN[i] if lang() == "en" else nama, url)
    st.caption(L("Halaman ini berisi informasi edukasi dari sumber yang dikutip, bukan berita langsung. Informasi ini tidak menggantikan saran dokter.",
                 "This page offers educational information from the cited sources, not live news. It does not replace medical advice."))


# ================================================================ NAVIGASI
PAGES = {"dataset": page_dataset, "hasil": page_results, "prediksi": page_predict, "penelitian": page_related, "berita": page_news}


def page_name(k):
    return {"dataset": L("Informasi Dataset", "Dataset"), "hasil": L("Hasil Analisis", "Analysis Results"),
            "prediksi": L("Prediksi Stroke", "Stroke Prediction"), "penelitian": L("Penelitian Serupa", "Related Studies"),
            "berita": L("Berita & Informasi", "News & Information")}[k]


# Navigasi di atas halaman (seperti versi web): pita merah berisi judul, pilihan halaman, dan bahasa.
st.markdown("""
<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {display: none;}
.st-key-topbar {background: #990f3d; border-radius: 12px; padding: 14px 18px 10px;}
.st-key-topbar p, .st-key-topbar h3 {color: #fff;}
.st-key-topbar button {background: transparent !important; border: 0 !important; min-height: 44px;}
.st-key-topbar button, .st-key-topbar button * {color: #fff !important; font-weight: 600;}
.st-key-topbar button:hover {background: rgba(255, 255, 255, .15) !important;}
.st-key-topbar button[aria-checked="true"], .st-key-topbar button[kind$="Active"] {background: #fff !important;}
.st-key-topbar button[aria-checked="true"] *, .st-key-topbar button[kind$="Active"] * {color: #990f3d !important;}
.st-key-lang_box [data-testid="stButtonGroup"] {border: 2px solid #fff; border-radius: 8px; overflow: hidden;}
</style>""", unsafe_allow_html=True)


def choice_bar(label, options, key, default, fmt):
    """Segmented control yang selalu punya satu pilihan (required=True bila versi Streamlit mendukung)."""
    if key not in st.session_state:
        st.session_state[key] = default
    kw = dict(options=options, format_func=fmt, key=key, label_visibility="collapsed")
    try:
        val = st.segmented_control(label, required=True, **kw)
    except TypeError:  # Streamlit lama tanpa parameter required
        val = st.segmented_control(label, **kw)
    return val or default


with st.container(key="topbar"):
    head, lang_col = st.columns([5, 1], vertical_alignment="center")
    with lang_col.container(key="lang_box"):
        choice_bar("Bahasa / Language", ["id", "en"], "lang", "id", lambda k: k.upper())
    head.markdown(f"### {L('🧠 Prediksi Risiko Stroke', '🧠 Stroke Risk Prediction')}")
    page = choice_bar(L("Halaman", "Page"), list(PAGES), "page", "dataset", page_name)

PAGES[page]()
st.divider()
st.caption(L("Proyek Data Mining dan Visualisasi. Alat bantu skrining, bukan alat diagnosis.",
             "Data Mining and Visualization project. A screening aid, not a diagnostic tool."))
