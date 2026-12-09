"""
Dashboard Streamlit - Prediksi Risiko Stroke
Final Project Data Mining dan Visualisasi

Lima halaman: Informasi Dataset, Hasil Analisis, Prediksi Stroke, Penelitian Serupa, Berita & Informasi.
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

st.set_page_config(page_title="Prediksi Risiko Stroke", page_icon="🧠", layout="wide")

APP_DIR = Path(__file__).parent
MODEL_FILES = [d / n for d in (APP_DIR, APP_DIR / "output") for n in ("stroke_model.pkl", "stroke_model.joblib")]
CSV_FILES = [APP_DIR / "healthcare-dataset-stroke-data.csv", APP_DIR / "data" / "healthcare-dataset-stroke-data.csv"]
KAGGLE_URL = "https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset"
BASE_RATE = 249 / 5109   # proporsi kasus stroke pada dataset (sekitar 4,9%)

BLUE, RED, GREEN, ORANGE, GRAY = "#4C78A8", "#E45756", "#54A24B", "#F58518", "#9AA5B1"

# ---------------------------------------------------------------- istilah dan label dalam bahasa sederhana
FEATURE_LABEL = {
    "age": "Usia", "avg_glucose_level": "Kadar gula darah rata-rata", "bmi": "Indeks massa tubuh (BMI)",
    "hypertension": "Hipertensi (tekanan darah tinggi)", "heart_disease": "Penyakit jantung",
    "gender": "Jenis kelamin", "ever_married": "Pernah menikah", "work_type": "Jenis pekerjaan",
    "Residence_type": "Tempat tinggal", "smoking_status": "Status merokok",
}
FEATURE_MEANING = {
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
    "stroke": "Target yang diprediksi: 1 = pernah stroke, 0 = tidak",
}
MODEL_LABEL = {"Ensemble": "Gabungan Regresi Logistik + XGBoost (disarankan)", "LR": "Regresi Logistik",
               "RF": "Random Forest", "XGB": "XGBoost"}
MODEL_SHORT = {"Ensemble": "Gabungan LR+XGBoost", "LR": "Regresi Logistik", "RF": "Random Forest", "XGB": "XGBoost",
               "Ensemble+RF": "Gabungan LR+RF+XGBoost", "LR+SMOTE": "Regresi Logistik + SMOTE",
               "RF+SMOTE": "Random Forest + SMOTE"}

OP_ORDER = ["hemat", "waspada", "sangat_waspada"]
OP_INFO = {
    "hemat": dict(
        nama="🟢 Hemat alarm",
        arti="Hanya orang dengan risiko yang cukup tinggi yang diminta memeriksakan diri.",
        cocok="Cocok bila fasilitas pemeriksaan terbatas. Konsekuensinya, lebih banyak pasien stroke yang bisa terlewat."),
    "waspada": dict(
        nama="🟡 Waspada (disarankan)",
        arti="Batas risiko diturunkan sampai sekitar 9 dari 10 pasien stroke tertangkap pada data latih.",
        cocok="Pilihan seimbang untuk skrining awal. Tujuan proyek ini adalah mengurangi pasien stroke yang terlewat."),
    "sangat_waspada": dict(
        nama="🔴 Sangat waspada",
        arti="Batas risiko diturunkan lagi sampai sekitar 95 dari 100 pasien stroke tertangkap pada data latih.",
        cocok="Menangkap paling banyak, tetapi paling banyak pula orang sehat yang ikut diminta periksa."),
}


def pct(x, d=0):
    return f"{x * 100:.{d}f}%".replace(".", ",")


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
@st.cache_resource(show_spinner="Memuat model...")
def load_artifacts():
    for path in MODEL_FILES:
        if path.exists():
            try:
                return joblib.load(path), None
            except Exception as exc:  # versi library tidak cocok, file rusak, dst.
                return None, f"Model gagal dimuat: {exc}"
    return None, ("File `stroke_model.pkl` tidak ditemukan. Jalankan notebook sampai sel 5.10, lalu letakkan "
                  "`stroke_model.pkl` di folder yang sama dengan `app.py`.")


@st.cache_data(show_spinner="Memuat data...")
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
            current = "tidak terpasang"
        if current != saved:
            out.append(f"{pkg}: model dibuat dengan {saved}, aplikasi memakai {current}")
    return out


def need_model():
    art, error = load_artifacts()
    if art is None:
        st.error(error)
        st.stop()
    if "operating_points" not in art or "report" not in art:
        st.error("File model dibuat dengan versi notebook lama. Jalankan ulang notebook terbaru, "
                 "lalu ganti `stroke_model.pkl`.")
        st.stop()
    return art


# ================================================================ HALAMAN 1: INFORMASI DATASET
def page_dataset():
    st.title("📘 Informasi Dataset")
    st.write(
        "Data yang dipakai adalah **Stroke Prediction Dataset** dari Kaggle: catatan 5.110 pasien berisi usia, "
        "riwayat penyakit, kebiasaan, dan kadar gula darah, beserta keterangan apakah pasien pernah terkena stroke. "
        "Model belajar dari data ini untuk menaksir risiko stroke seseorang."
    )
    df, raw = load_data()
    c1, c2 = st.columns([1, 3])
    if raw is not None:
        c1.download_button("⬇️ Download CSV", raw, "healthcare-dataset-stroke-data.csv", "text/csv")
    c2.link_button("🌐 Lihat di Kaggle", KAGGLE_URL, type="primary")
    if df is None:
        st.warning("File `healthcare-dataset-stroke-data.csv` tidak ditemukan di folder aplikasi, sehingga tabel dan "
                   "grafik data tidak bisa ditampilkan. Letakkan file tersebut di folder yang sama dengan `app.py`.")
        return

    n, n_stroke = len(df), int(df["stroke"].sum())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah pasien", f"{n:,}".replace(",", "."))
    m2.metric("Pasien yang pernah stroke", f"{n_stroke}", pct(n_stroke / n, 1) + " dari seluruh pasien", delta_color="off")
    m3.metric("Jumlah kolom", df.shape[1])
    m4.metric("Data BMI kosong", int(df["bmi"].isna().sum()))

    st.subheader("📄 Tabel Data")
    st.dataframe(df.head(200), height=300)
    st.caption("Menampilkan 200 baris pertama.")

    with st.expander("📖 Arti setiap kolom"):
        st.table(pd.DataFrame({"Kolom": list(FEATURE_MEANING), "Arti": list(FEATURE_MEANING.values())}).set_index("Kolom"))
    with st.expander("🧹 Pembersihan data yang dilakukan"):
        st.markdown(
            "- Kolom `id` dibuang karena hanya nomor pasien.\n"
            "- 1 baris dengan jenis kelamin `Other` dibuang karena terlalu sedikit untuk dipelajari model.\n"
            "- Data BMI yang kosong diisi dengan nilai tengah (median) dari data latih.\n"
            "- Status merokok `Unknown` dipertahankan sebagai kategori sendiri.\n"
            "- Nilai ekstrem pada gula darah dan BMI tidak dibuang karena bisa bermakna secara medis."
        )

    st.subheader("🎯 Perbandingan pasien stroke dan tidak")
    src = pd.DataFrame({"Kelompok": ["Tidak stroke", "Stroke"], "Jumlah": [n - n_stroke, n_stroke]})
    donut = alt.Chart(src).mark_arc(innerRadius=70).encode(
        theta="Jumlah:Q",
        color=alt.Color("Kelompok:N", scale=alt.Scale(domain=["Tidak stroke", "Stroke"], range=[BLUE, RED]), title=None),
        tooltip=["Kelompok", "Jumlah"]).properties(height=260)
    cc1, cc2 = st.columns([1, 1])
    with cc1:
        show_chart(donut)
    cc2.info(
        f"Hanya sekitar **{pct(n_stroke / n, 1)}** pasien yang pernah stroke. Data yang sangat tidak seimbang ini "
        "membuat model cenderung menebak \"tidak stroke\" untuk semua orang. Karena itu proyek ini fokus "
        "pada **menangkap pasien stroke yang sering terlewat**, bukan sekadar akurasi."
    )

    st.subheader("🔎 Hubungan setiap faktor dengan stroke")
    feats = [c for c in df.columns if c not in ("id", "stroke")]
    feat = st.selectbox("Pilih faktor yang ingin dilihat:", feats, format_func=lambda f: FEATURE_LABEL.get(f, f))
    d = df.copy()
    if feat in ("hypertension", "heart_disease"):
        d[feat] = d[feat].map({0: "Tidak", 1: "Ya"})
    left, right = st.columns(2)
    if pd.api.types.is_numeric_dtype(d[feat]):
        bins = pd.qcut(d[feat], q=8, duplicates="drop")
        d["Rentang"] = bins.astype(str)
        order = list(bins.cat.categories.astype(str))
        g = d.groupby("Rentang").agg(Jumlah=("stroke", "size"), Persen_stroke=("stroke", "mean")).reset_index()
        g["Persen_stroke"] *= 100
        left.markdown("**Sebaran pasien**")
        with left:
            show_chart(alt.Chart(d).mark_bar(color=BLUE).encode(
                x=alt.X(f"{feat}:Q", bin=alt.Bin(maxbins=25), title=FEATURE_LABEL.get(feat, feat)),
                y=alt.Y("count():Q", title="Jumlah pasien")).properties(height=300))
        right.markdown("**Persentase pasien yang stroke per rentang**")
        with right:
            show_chart(alt.Chart(g).mark_bar(color=RED).encode(
                x=alt.X("Rentang:N", sort=order, title=FEATURE_LABEL.get(feat, feat)),
                y=alt.Y("Persen_stroke:Q", title="Pasien stroke (%)"),
                tooltip=["Rentang", "Jumlah", alt.Tooltip("Persen_stroke:Q", format=".1f")]).properties(height=300))
    else:
        g = d.groupby(feat).agg(Jumlah=("stroke", "size"), Stroke=("stroke", "sum"), Persen_stroke=("stroke", "mean")).reset_index()
        g["Persen_stroke"] *= 100
        left.markdown("**Jumlah pasien per kategori**")
        with left:
            show_chart(alt.Chart(g).mark_bar(color=BLUE).encode(
                x=alt.X(f"{feat}:N", title=FEATURE_LABEL.get(feat, feat)), y=alt.Y("Jumlah:Q", title="Jumlah pasien"),
                tooltip=[feat, "Jumlah"]).properties(height=300))
        right.markdown("**Persentase pasien yang stroke per kategori**")
        with right:
            show_chart(alt.Chart(g).mark_bar(color=RED).encode(
                x=alt.X(f"{feat}:N", title=FEATURE_LABEL.get(feat, feat)), y=alt.Y("Persen_stroke:Q", title="Pasien stroke (%)"),
                tooltip=[feat, "Jumlah", "Stroke", alt.Tooltip("Persen_stroke:Q", format=".1f")]).properties(height=300))
    st.caption("Garis dasar: rata-rata seluruh pasien adalah sekitar 4,9% stroke. Kategori di atas angka itu lebih berisiko.")


# ================================================================ HALAMAN 2: HASIL ANALISIS
def page_results():
    art = need_model()
    rep, ops = art["report"], art["operating_points"]
    st.title("🎯 Evaluasi Kinerja Model")
    st.write(
        "Tujuan analisis: **menemukan sebanyak mungkin pasien stroke** (mengurangi pasien yang terlewat), "
        "dengan jumlah orang sehat yang ikut ditandai (alarm palsu) yang masih wajar. "
        "Empat model dibandingkan: Regresi Logistik, Random Forest, XGBoost, dan gabungan Regresi Logistik + XGBoost."
    )
    with st.expander("ℹ️ Istilah yang dipakai di halaman ini"):
        st.markdown(
            "- **Terdeteksi**: pasien yang benar-benar stroke dan ditandai berisiko oleh model.\n"
            "- **Terlewat**: pasien yang benar-benar stroke tetapi tidak ditandai model. Ini yang ingin diperkecil.\n"
            "- **Alarm palsu**: orang sehat yang ikut ditandai berisiko. Akibatnya hanya pemeriksaan tambahan.\n"
            "- **Data latih**: data yang dipakai model untuk belajar. **Data uji**: data yang disimpan terpisah "
            "untuk menguji model secara jujur (hanya memuat sedikit kasus stroke).\n"
            "- **AUC**: seberapa baik model mengurutkan pasien dari yang paling ke paling kurang berisiko "
            "(0,5 = menebak acak, 1 = sempurna)."
        )

    op = ops.get("waspada") or next(iter(ops.values()))
    e = op["test"]["Ensemble"]
    st.subheader("🏆 Ringkasan Hasil Utama")
    st.caption(f"Model gabungan, tingkat kewaspadaan \"Waspada\", diuji pada data uji "
               f"({rep['n_test_pos']} pasien stroke dan {rep['n_test_neg']} pasien tanpa stroke).")
    k1, k2, k3, k4 = st.columns(4)
    with k1.container(border=True):
        st.metric("Pasien stroke terdeteksi", f"{int(e['TP'])} dari {rep['n_test_pos']}", pct(e["Recall"]), delta_color="off")
    with k2.container(border=True):
        st.metric("Pasien stroke terlewat", f"{int(e['FN'])}")
    with k3.container(border=True):
        st.metric("Orang sehat ikut ditandai", f"{int(e['FP'])} dari {rep['n_test_neg']}", pct(e["FPR"]), delta_color="off")
    with k4.container(border=True):
        st.metric("Kemampuan membedakan (AUC)", f"{rep['test_scores'].loc['Ensemble', 'ROC_AUC']:.2f}")
    if st.button("⭐ Tampilkan model yang direkomendasikan"):
        st.success(
            "**Model gabungan Regresi Logistik + XGBoost** dengan tingkat kewaspadaan **Waspada**. "
            "Alasan: kemampuan membedakannya setara model terbaik, mudah dijelaskan, dan tidak lebih buruk dari "
            "model lain pada pengujian. Perbedaan antar model sebenarnya kecil (lihat tabel di bawah), jadi "
            "pemilihan **tingkat kewaspadaan** jauh lebih menentukan hasil daripada pemilihan model."
        )

    st.subheader("📋 Perbandingan Model")
    cv = rep["cv_summary"].copy()
    c_fpr = "Orang sehat yang ikut ditandai agar 90% pasien stroke terdeteksi"
    c_rec = "Pasien stroke terdeteksi bila alarm palsu dibatasi 30%"
    tab = pd.DataFrame({
        "Model": [MODEL_SHORT.get(i, i) for i in cv.index],
        "Kemampuan membedakan (AUC)": cv["ROC_AUC (mean)"].round(3).values,
        c_fpr: cv["FPR@R90 (mean)"].values,
        c_rec: cv["Recall@FPR30 (mean)"].values,
    }).sort_values(c_fpr)
    show = tab.copy()
    for col in (c_fpr, c_rec):
        show[col] = show[col].map(lambda v: pct(v, 1))
    st.dataframe(show, hide_index=True)
    st.caption("Hasil rata-rata dari validasi silang berulang pada data latih. Pada kolom ke-3, **makin kecil makin baik**. "
               "Pada kolom ke-4, **makin besar makin baik**. Selisih antar model kecil, sehingga bukan perbedaan yang tegas. "
               "Model dengan SMOTE (menambah data stroke buatan) tidak lebih baik.")
    chart_df = tab[["Model", c_fpr]].rename(columns={c_fpr: "Persen"})
    chart_df["Persen"] = chart_df["Persen"] * 100
    show_chart(alt.Chart(chart_df).mark_bar(color=ORANGE).encode(
        y=alt.Y("Model:N", sort=None, title=None),
        x=alt.X("Persen:Q", title="Orang sehat ikut ditandai agar 90% pasien stroke terdeteksi (%), makin kecil makin baik"),
        tooltip=["Model", alt.Tooltip("Persen:Q", format=".1f")]).properties(height=260))

    st.subheader("📈 Seberapa baik model membedakan pasien")
    rows = []
    for n, (fpr, tpr) in rep["roc_curves"].items():
        rows += [{"Model": MODEL_SHORT.get(n, n), "Alarm palsu (%)": f * 100, "Terdeteksi (%)": t * 100} for f, t in zip(fpr, tpr)]
    roc = pd.DataFrame(rows)
    lines = alt.Chart(roc).mark_line(interpolate="step-after").encode(
        x=alt.X("Alarm palsu (%):Q", title="Orang sehat yang ikut ditandai (%)"),
        y=alt.Y("Terdeteksi (%):Q", title="Pasien stroke yang terdeteksi (%)"),
        color=alt.Color("Model:N", title=None))
    diag = alt.Chart(pd.DataFrame({"x": [0, 100], "y": [0, 100]})).mark_line(strokeDash=[4, 4], color=GRAY).encode(x="x:Q", y="y:Q")
    pts = pd.DataFrame([{"Pilihan": OP_INFO[k]["nama"], "Alarm palsu (%)": ops[k]["test"]["Ensemble"]["FPR"] * 100,
                         "Terdeteksi (%)": ops[k]["test"]["Ensemble"]["Recall"] * 100} for k in OP_ORDER if k in ops])
    dots = alt.Chart(pts).mark_point(size=110, filled=True, color="black").encode(
        x="Alarm palsu (%):Q", y="Terdeteksi (%):Q",
        tooltip=["Pilihan", alt.Tooltip("Alarm palsu (%):Q", format=".0f"), alt.Tooltip("Terdeteksi (%):Q", format=".0f")])
    show_chart((diag + lines + dots).properties(height=380))
    st.caption("Makin ke kiri-atas makin baik. Garis putus-putus = menebak acak. Titik hitam = tiga tingkat kewaspadaan pada model gabungan (data uji).")

    st.subheader("⚖️ Membandingkan tingkat kewaspadaan")
    st.write("Makin waspada, makin banyak orang sehat yang ikut ditandai. Perhatikan apakah pasien stroke yang terlewat ikut berkurang.")
    tl = []
    for k in OP_ORDER:
        if k not in ops:
            continue
        for n in [m for m in ["LR", "RF", "XGB", "Ensemble"] if m in ops[k]["test"]]:
            t = ops[k]["test"][n]
            tl.append({"Tingkat": OP_INFO[k]["nama"], "Model": MODEL_SHORT[n], "Pasien stroke terlewat": t["FN"],
                       "Orang sehat ikut ditandai": t["FP"]})
    tl = pd.DataFrame(tl)
    order = [OP_INFO[k]["nama"] for k in OP_ORDER if k in ops]
    g1, g2 = st.columns(2)
    for col, field in zip((g1, g2), ("Pasien stroke terlewat", "Orang sehat ikut ditandai")):
        col.markdown(f"**{field}** (data uji)")
        with col:
            show_chart(alt.Chart(tl).mark_bar().encode(
                x=alt.X("Tingkat:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
                xOffset="Model:N", y=alt.Y(f"{field}:Q", title="Jumlah orang"),
                color=alt.Color("Model:N", title=None), tooltip=["Tingkat", "Model", field]).properties(height=300))
    st.info(
        "💡 **Temuan penting:** pada data uji, menaikkan kewaspadaan tidak menambah jumlah pasien stroke yang terdeteksi "
        "(sisanya hampir tanpa tanda risiko), tetapi menambah alarm palsu. Pada data latih yang lebih besar, tingkat "
        "kewaspadaan lebih tinggi memang menangkap lebih banyak. Data uji hanya memuat "
        f"{rep['n_test_pos']} pasien stroke, jadi angkanya mudah bergeser."
    )

    st.subheader("🔍 Tabel Hasil Per Pasien (Confusion Matrix)")
    sel1, sel2 = st.columns(2)
    cm_model = sel1.selectbox("Model", ["Ensemble", "LR", "XGB", "RF"], format_func=lambda m: MODEL_SHORT[m], key="cm_model")
    cm_ops = [k for k in OP_ORDER if k in ops]
    cm_op = sel2.selectbox("Tingkat kewaspadaan", cm_ops, index=min(1, len(cm_ops) - 1),
                           format_func=lambda k: OP_INFO[k]["nama"], key="cm_op")
    t = ops[cm_op]["test"][cm_model]
    cm = pd.DataFrame([
        {"Kenyataan": "Pasien stroke", "Penilaian model": "Ditandai berisiko", "Jumlah": t["TP"], "Arti": "Terdeteksi"},
        {"Kenyataan": "Pasien stroke", "Penilaian model": "Tidak ditandai", "Jumlah": t["FN"], "Arti": "Terlewat"},
        {"Kenyataan": "Tidak stroke", "Penilaian model": "Ditandai berisiko", "Jumlah": t["FP"], "Arti": "Alarm palsu"},
        {"Kenyataan": "Tidak stroke", "Penilaian model": "Tidak ditandai", "Jumlah": t["TN"], "Arti": "Benar tidak ditandai"},
    ])
    base = alt.Chart(cm).encode(x=alt.X("Penilaian model:N", sort=["Ditandai berisiko", "Tidak ditandai"], title=None,
                                        axis=alt.Axis(labelAngle=0)),
                                y=alt.Y("Kenyataan:N", sort=["Pasien stroke", "Tidak stroke"], title=None))
    heat = base.mark_rect().encode(color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="blues"), legend=None),
                                   tooltip=["Kenyataan", "Penilaian model", "Jumlah", "Arti"])
    txt = base.mark_text(fontSize=16, fontWeight="bold").encode(
        text=alt.Text("Jumlah:Q", format=".0f"),
        color=alt.condition(alt.datum.Jumlah > float(cm["Jumlah"].max()) / 2, alt.value("white"), alt.value("black")))
    show_chart((heat + txt).properties(height=260, width=520), stretch=False)
    st.caption(f"Terdeteksi {int(t['TP'])}, terlewat {int(t['FN'])}, alarm palsu {int(t['FP'])}, benar tidak ditandai {int(t['TN'])}.")

    st.subheader("🌿 Faktor yang Paling Berpengaruh")
    fr = rep["feature_rank"]["mean_rank"].sort_values()
    fdf = pd.DataFrame({"Faktor": [FEATURE_LABEL.get(i, i) for i in fr.index], "Skor": (len(fr) + 1 - fr.values)})
    show_chart(alt.Chart(fdf).mark_bar(color=GREEN).encode(
        y=alt.Y("Faktor:N", sort="-x", title=None), x=alt.X("Skor:Q", title="Skor pengaruh (makin panjang makin berpengaruh)"),
        tooltip=["Faktor", "Skor"]).properties(height=320))
    st.caption("Peringkat gabungan dari beberapa metode seleksi fitur (filter, wrapper, embedded, dan permutation importance).")

    st.subheader("🧩 Siapa yang masih terlewat?")
    prof = rep.get("fn_profile")
    if prof is not None and "status" in prof:
        miss, hit = prof[prof["status"].str.startswith("FN")], prof[prof["status"].str.startswith("TP")]
        if len(miss) and len(hit):
            st.write(
                f"Dari {len(prof)} pasien stroke di data uji, **{len(miss)} tetap terlewat** pada tingkat Waspada. "
                f"Rata-rata usia mereka **{miss['age'].mean():.0f} tahun** (yang terdeteksi: {hit['age'].mean():.0f} tahun), "
                f"rata-rata gula darah **{miss['avg_glucose_level'].mean():.0f} mg/dL** (yang terdeteksi: "
                f"{hit['avg_glucose_level'].mean():.0f}), dan **{int(miss['hypertension'].sum())} dari {len(miss)}** punya hipertensi."
            )
            comp = pd.DataFrame({"Kelompok": ["Terlewat", "Terdeteksi"],
                                 "Usia rata-rata (tahun)": [miss["age"].mean(), hit["age"].mean()],
                                 "Gula darah rata-rata (mg/dL)": [miss["avg_glucose_level"].mean(), hit["avg_glucose_level"].mean()]})
            st.dataframe(comp.round(1), hide_index=True)
    st.subheader("📝 Insight Tambahan")
    st.info(
        "Pasien stroke yang terlewat umumnya **masih muda dan tanpa faktor risiko yang tercatat** (tidak ada hipertensi atau "
        "penyakit jantung, gula darah normal). Data yang tersedia tidak cukup untuk membedakan mereka dari orang sehat, "
        "sehingga ini adalah **batas kemampuan data**, bukan kesalahan pemilihan model. Karena itu hasil model hanya boleh "
        "dipakai sebagai **skrining awal**."
    )


# ================================================================ HALAMAN 3: PREDIKSI STROKE
UI = {
    "age": dict(kind="number", label="Usia (tahun)", min=0.0, max=100.0, value=60.0, step=1.0),
    "avg_glucose_level": dict(kind="number", label="Kadar gula darah rata-rata (mg/dL)", min=40.0, max=300.0, value=100.0, step=1.0),
    "bmi": dict(kind="number", label="BMI (kg/m²)", min=10.0, max=70.0, value=27.0, step=0.1, optional=True),
    "hypertension": dict(kind="binary", label="Punya hipertensi (tekanan darah tinggi)?"),
    "heart_disease": dict(kind="binary", label="Punya penyakit jantung?"),
    "gender": dict(kind="choice", label="Jenis kelamin", options={"Perempuan": "Female", "Laki-laki": "Male"}),
    "ever_married": dict(kind="choice", label="Pernah menikah?", options={"Ya": "Yes", "Tidak": "No"}),
    "work_type": dict(kind="choice", label="Jenis pekerjaan",
                      options={"Swasta": "Private", "Wiraswasta": "Self-employed", "Pegawai pemerintah": "Govt_job",
                               "Anak-anak": "children", "Tidak pernah bekerja": "Never_worked"}),
    "Residence_type": dict(kind="choice", label="Tempat tinggal", options={"Perkotaan": "Urban", "Pedesaan": "Rural"}),
    "smoking_status": dict(kind="choice", label="Status merokok",
                           options={"Tidak pernah merokok": "never smoked", "Mantan perokok": "formerly smoked",
                                    "Perokok aktif": "smokes", "Tidak diketahui": "Unknown"}),
}


def render_inputs(features):
    values, cols = {}, st.columns(2)
    for i, f in enumerate(features):
        spec = UI[f]
        with cols[i % 2]:
            if spec["kind"] == "number":
                # Widget di dalam st.form tidak memicu rerun, jadi kolom isian tidak boleh di-disable oleh checkbox.
                unknown = spec.get("optional") and st.checkbox(f"{spec['label']} tidak diketahui (isian di bawah diabaikan)", key=f"unk_{f}")
                val = st.number_input(spec["label"], min_value=spec["min"], max_value=spec["max"], value=spec["value"],
                                      step=spec["step"], key=f)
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


def page_predict():
    art = need_model()
    ops, features = art["operating_points"], art["features"]
    avail = [k for k in OP_ORDER if k in ops]
    unsupported = [f for f in features if f not in UI]
    if unsupported:
        st.error(f"Faktor belum didukung oleh form: {unsupported}")
        st.stop()
    mismatch = version_mismatches(art)
    if mismatch:
        st.warning("Versi library berbeda dari saat model dibuat, jadi hasil bisa tidak akurat. Gunakan `requirements.txt` "
                   "dari notebook.\n\n- " + "\n- ".join(mismatch))

    st.title("🔮 Prediksi Risiko Stroke")
    st.caption("Alat bantu skrining awal berbasis data. **Bukan alat diagnosis** dan tidak menggantikan dokter.")

    # ---- Langkah 1: tingkat kewaspadaan (dijelaskan SEBELUM form)
    st.subheader("Langkah 1. Pilih tingkat kewaspadaan")
    st.write(
        "Model tidak menjawab \"ya\" atau \"tidak\". Ia hanya memberi **perkiraan risiko** dalam persen. "
        "**Tingkat kewaspadaan** menentukan seberapa rendah persen itu sudah dianggap \"perlu diperiksa\". "
        "Makin waspada, makin banyak pasien stroke yang tertangkap, tetapi makin banyak pula orang sehat yang ikut diminta periksa."
    )
    rows = []
    for k in avail:
        t, c = ops[k]["test"]["Ensemble"], ops[k]["cv"]["Ensemble"]
        rows.append({"Pilihan": OP_INFO[k]["nama"],
                     "Diminta periksa bila risiko ≥": pct(ops[k]["thresholds"]["Ensemble"], 1),
                     "Dari 100 pasien stroke, terdeteksi (data latih)": f"± {c['Recall'] * 100:.0f}",
                     "Dari 100 pasien stroke, terdeteksi (data uji)": f"± {t['Recall'] * 100:.0f}",
                     "Dari 100 orang sehat, ikut ditandai": f"± {t['FPR'] * 100:.0f}"})
    st.table(pd.DataFrame(rows).set_index("Pilihan"))
    st.caption("Angka \"data latih\" berasal dari lebih banyak pasien stroke tetapi batasnya dipilih dari data itu sendiri. "
               "Angka \"data uji\" lebih jujur tetapi hanya memuat 50 pasien stroke. Keduanya perkiraan.")
    default_idx = avail.index("waspada") if "waspada" in avail else 0
    choice = st.radio("Tingkat kewaspadaan:", avail, index=default_idx, horizontal=True,
                      format_func=lambda k: OP_INFO[k]["nama"], key="op_choice")
    with st.container(border=True):
        st.markdown(f"**{OP_INFO[choice]['nama']}**")
        st.write(OP_INFO[choice]["arti"])
        st.write(OP_INFO[choice]["cocok"])

    with st.expander("⚙️ Pengaturan lanjutan (opsional)"):
        model_choice = st.selectbox("Model yang dipakai", ["Ensemble"] + list(art["models"]),
                                    format_func=lambda m: MODEL_LABEL.get(m, m),
                                    help="Biarkan pada pilihan pertama jika ragu.")
        if model_choice == "RF":
            st.caption("Persentase Random Forest tidak sebanding dengan model lain karena dilatih dengan pembobotan kelas.")
    with st.expander("📖 Penjelasan istilah"):
        st.markdown(
            "- **Perkiraan risiko**: persentase peluang stroke menurut model, dari data pasien yang mirip.\n"
            "- **Batas risiko**: persentase yang, bila dilewati, membuat seseorang disarankan periksa. Ditentukan oleh tingkat kewaspadaan.\n"
            "- **Alarm palsu**: orang sehat yang ikut ditandai. Dampaknya hanya pemeriksaan tambahan.\n"
            "- **Terlewat**: pasien stroke yang tidak ditandai model. Ini yang ingin diperkecil."
        )

    # ---- Langkah 2: data pasien
    st.subheader("Langkah 2. Isi data")
    with st.form("input_form"):
        values = render_inputs(features)
        submitted = st.form_submit_button("Hitung risiko", type="primary")
    if submitted:
        st.session_state["row"] = pd.DataFrame([values])[features]

    # ---- Langkah 3: hasil
    if "row" in st.session_state:
        st.subheader("Langkah 3. Hasil")
        probs = predict_all(art, st.session_state["row"])
        thr_map = ops[choice]["thresholds"]
        prob, thr = probs[model_choice], thr_map[model_choice]
        flagged = prob >= thr
        c1, c2, c3 = st.columns(3)
        c1.metric("Perkiraan risiko stroke", pct(prob, 1))
        c2.metric(f"Batas risiko ({OP_INFO[choice]['nama'][2:].replace(' (disarankan)', '')})", pct(thr, 1))
        if model_choice == "RF":
            c3.metric("Posisi terhadap batas", "Di atas batas" if flagged else "Di bawah batas")
        else:
            c3.metric("Dibanding rata-rata pasien", f"{prob / BASE_RATE:.1f}".replace(".", ",") + " kali",
                      help=f"Rata-rata pasien di data memiliki risiko sekitar {pct(BASE_RATE, 1)}.")
        bars = pd.DataFrame({"Keterangan": ["Perkiraan risiko Anda", "Batas risiko", "Rata-rata semua pasien"],
                             "Persen": [prob * 100, thr * 100, BASE_RATE * 100]})
        show_chart(alt.Chart(bars).mark_bar().encode(
            y=alt.Y("Keterangan:N", sort=None, title=None),
            x=alt.X("Persen:Q", title="Persen (%)"),
            color=alt.Color("Keterangan:N", legend=None, scale=alt.Scale(
                domain=["Perkiraan risiko Anda", "Batas risiko", "Rata-rata semua pasien"],
                range=[RED if flagged else GREEN, ORANGE, GRAY])),
            tooltip=["Keterangan", alt.Tooltip("Persen:Q", format=".1f")]).properties(height=170))
        if flagged:
            st.warning("**Risiko melewati batas** pada tingkat kewaspadaan ini. Sebaiknya konsultasikan kondisi ini dengan tenaga kesehatan.")
        else:
            st.success("**Risiko di bawah batas.** Ini bukan jaminan bebas stroke, terutama bila ada gejala. "
                       "Segera ke fasilitas kesehatan bila muncul tanda stroke (lihat halaman Berita & Informasi).")
        with st.expander("Hasil semua model"):
            st.dataframe(pd.DataFrame({
                "Model": [MODEL_SHORT[n] for n in probs], "Perkiraan risiko": [pct(probs[n], 1) for n in probs],
                "Batas risiko": [pct(thr_map[n], 1) for n in probs],
                "Posisi": ["Di atas batas" if probs[n] >= thr_map[n] else "Di bawah batas" for n in probs]}), hide_index=True)
            st.caption("Hasil antar model bisa berbeda. Gunakan model gabungan sebagai acuan.")


# ================================================================ HALAMAN 4: PENELITIAN SERUPA
# Data bibliografi di bawah diverifikasi dari halaman penerbit/arsip (judul, penulis, tahun, jurnal, DOI).
# Kolom "temuan" hanya memuat hal yang tertulis pada abstrak/isi artikel. TAMBAHKAN referensi lain di sini hingga minimal 20.
REFERENSI = [
    dict(judul="Evaluating machine learning models for stroke prediction based on clinical variables",
         penulis=["Patrick O. Akinwumi", "Stephen Ojo", "Thomas I. Nathaniel", "J. Wanliss", "O. Karunwi", "dan Sulaiman"],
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
    dict(judul="From Conception to Deployment: Intelligent Stroke Prediction Framework using Machine Learning and Performance Evaluation",
         penulis=["Leila Ismail", "Huned Materwala"], tahun=2023, sumber="arXiv (pracetak) 2304.00249",
         metode="Kerangka prediksi stroke dengan algoritma klasifikasi",
         temuan="Mengusulkan kerangka prediksi stroke dan mengevaluasi pengaruh penyeimbangan data terhadap kinerja model.",
         url="https://arxiv.org/pdf/2304.00249v1.pdf"),
]


def _ref_label(i):
    r = REFERENSI[i]
    penulis = r["penulis"][0] + (" dkk." if len(r["penulis"]) > 1 else "")
    return f"{r['judul']} ({penulis}, {r['tahun']})"


def page_related():
    st.title("📚 Penelitian Serupa")
    st.write("Beberapa penelitian lain tentang prediksi stroke dengan pembelajaran mesin, sebagai pembanding proyek ini.")
    pilih = st.selectbox("Pilih penelitian:", range(len(REFERENSI)), format_func=_ref_label)
    r = REFERENSI[pilih]
    st.divider()
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Penulis")
        for p in r["penulis"]:
            st.markdown(f"- {p}")
    with right:
        a, b = st.columns(2)
        with a.container(border=True):
            st.markdown(f"**Tahun**\n\n{r['tahun']}")
        with b.container(border=True):
            st.markdown(f"**Terbit di**\n\n{r['sumber']}")
        with st.container(border=True):
            st.markdown(f"**Metode**\n\n{r['metode']}")
    st.subheader("Ringkasan")
    st.write(r["temuan"])
    st.link_button("🔗 Buka artikel", r["url"])

    st.subheader("Daftar semua penelitian")
    st.dataframe(pd.DataFrame([{"Tahun": x["tahun"], "Judul": x["judul"], "Terbit di": x["sumber"], "Metode": x["metode"]}
                               for x in sorted(REFERENSI, key=lambda x: -x["tahun"])]), hide_index=True)
    st.subheader("Posisi penelitian ini")
    st.info(
        "Penelitian Sutcu dkk. (2025) pada dataset yang sama melaporkan recall yang rendah (0,011 sampai 0,404). "
        "Proyek ini menurunkan **batas risiko** dari data latih sehingga sekitar **84%** pasien stroke di data uji terdeteksi, "
        "dengan konsekuensi sekitar sepertiga orang sehat ikut ditandai. Kedua angka itu **tidak setara langsung** karena "
        "titik operasinya berbeda: yang satu mengejar akurasi, yang satu mengejar recall."
    )
    st.caption("Daftar ini baru berisi sebagian referensi. Panduan tugas meminta minimal 20 referensi (70% jurnal internasional). "
               "Tambahkan sendiri ke `REFERENSI` di `app.py` dan periksa kembali isi setiap artikel sebelum dikutip.")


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
SUMBER = [
    ("WHO: Stroke (lembar fakta)", "https://www.who.int/news-room/fact-sheets/detail/Stroke"),
    ("WHO: Penyakit kardiovaskular (gejala dan pencegahan)", "https://www.who.int/News-Room/Fact-Sheets/Detail/Cardiovascular-Diseases-(Cvds)"),
    ("Lembar Fakta Stroke Global 1990-2023 (Global Burden of Disease)", "https://pmc.ncbi.nlm.nih.gov/articles/PMC13327665/"),
    ("World Stroke Organization: Global Stroke Fact Sheet 2025", "https://pmc.ncbi.nlm.nih.gov/articles/PMC11786524/"),
]


def page_news():
    st.title("📰 Berita & Informasi Terkini")
    st.subheader("🧠 Fakta Menarik Tentang Stroke")
    fakta = list(FAKTA_TETAP)
    df, _ = load_data()
    if df is not None:
        a = df.groupby("stroke")["age"].mean()
        h = df.groupby("hypertension")["stroke"].mean()
        fakta += [
            f"Di dataset proyek ini, rata-rata usia pasien stroke **{f'{a[1]:.1f}'.replace('.', ',')} tahun**, "
            f"sedangkan yang tidak stroke **{f'{a[0]:.1f}'.replace('.', ',')} tahun**.",
            f"Di dataset proyek ini, **{pct(h[1], 1)}** pasien dengan hipertensi pernah stroke, dibanding **{pct(h[0], 1)}** pada yang tidak hipertensi.",
        ]
    if st.button("🎲 Dapatkan Fakta Acak"):
        st.session_state["fakta"] = random.choice(fakta)
    st.success(st.session_state.get("fakta", "Tekan tombol di atas untuk menampilkan satu fakta tentang stroke."))

    st.subheader("🚨 Kenali Tanda Stroke")
    st.write("Tanda stroke muncul **tiba-tiba**. Tanda yang paling umum menurut WHO:")
    c1, c2 = st.columns(2)
    c1.markdown(
        "- Lemah mendadak pada **wajah, lengan, atau tungkai**, biasanya di satu sisi tubuh\n"
        "- **Kebas** mendadak pada wajah, lengan, atau tungkai, terutama di satu sisi\n"
        "- **Bingung**, sulit bicara, atau sulit memahami pembicaraan"
    )
    c2.markdown(
        "- **Gangguan penglihatan** pada satu atau kedua mata\n"
        "- Sulit berjalan, **pusing**, atau hilang keseimbangan dan koordinasi\n"
        "- **Sakit kepala hebat** tanpa sebab yang jelas"
    )
    st.error("**Bila tanda-tanda ini muncul, segera hubungi layanan gawat darurat atau bawa ke IGD terdekat.** "
             "Pada stroke, setiap menit berarti. Jangan menunggu gejala hilang sendiri.")

    st.subheader("🛡️ Cara Menurunkan Risiko")
    st.markdown(
        "- **Kendalikan tekanan darah tinggi** dengan gaya hidup sehat dan pengobatan yang tepat.\n"
        "- **Kurangi atau hentikan rokok** dan hindari asap rokok orang lain.\n"
        "- Jaga **kadar gula darah** dan **berat badan** tetap sehat.\n"
        "- Periksakan diri secara berkala, terutama bila berusia lanjut atau memiliki faktor risiko."
    )

    st.subheader("🔗 Sumber Informasi Terkini")
    for nama, url in SUMBER:
        st.link_button(nama, url)
    st.caption("Halaman ini berisi informasi edukasi dari sumber yang dikutip, bukan berita langsung. Untuk kabar terbaru, "
               "buka tautan sumber di atas. Informasi ini tidak menggantikan saran dokter.")


# ================================================================ NAVIGASI
PAGES = {"Informasi Dataset": page_dataset, "Hasil Analisis": page_results, "Prediksi Stroke": page_predict,
         "Penelitian Serupa": page_related, "Berita & Informasi Terkini": page_news}

with st.sidebar:
    st.markdown("## 📌 Menu")
    page = st.radio("Pilih halaman:", list(PAGES))
    st.divider()
    st.caption("Proyek Data Mining dan Visualisasi. Alat bantu skrining, bukan alat diagnosis.")

PAGES[page]()
