import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Load Model ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load("loan_model.pkl")
    scaler = joblib.load("loan_scaler.pkl")
    with open("model_info.json") as f:
        info = json.load(f)
    return model, scaler, info

model, scaler, info = load_model()

# ── Header ────────────────────────────────────────────────────
st.markdown("""
<div style='background:linear-gradient(135deg,#0f2027,#203a43,#2c5364);
     padding:32px 40px;border-radius:16px;text-align:center;margin-bottom:28px;
     box-shadow:0 8px 32px rgba(0,0,0,0.4)'>
  <h1 style='color:#FFD700;margin:0;font-size:2.2em;font-weight:900'>
    🏦 Loan Approval Prediction
  </h1>
  <p style='color:#a8d8f0;margin:10px 0 0;font-size:1.05em'>
    Sistem Prediksi Kelayakan Pinjaman Berbasis Machine Learning
  </p>
</div>
""", unsafe_allow_html=True)

# ── Metric Cards ──────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("🤖 Model",    "Random Forest")
c2.metric("✅ Accuracy", f"{info['test_accuracy']*100:.1f}%")
c3.metric("📊 F1-Score", f"{info['test_f1']:.4f}")
c4.metric("📈 ROC-AUC",  f"{info['test_auc']:.4f}")

st.markdown("---")

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📖 Panduan Penggunaan")
    st.info("Isi semua kolom di form utama, lalu klik tombol **Prediksi** di bawah.")
    st.markdown("---")
    st.markdown("### 🔑 Faktor Terpenting")
    st.write("1. **Credit History** — paling berpengaruh")
    st.write("2. **Total Income** — kemampuan cicil")
    st.write("3. **Loan-Income Ratio** — beban pinjaman")
    st.write("4. **EMI** — besar cicilan per periode")
    st.markdown("---")
    st.markdown("### 🎯 Interpretasi Hasil")
    st.success("✅ Prob > 60% → Kemungkinan DISETUJUI")
    st.warning("⚠️ Prob 40–60% → Borderline")
    st.error("❌ Prob < 40% → Kemungkinan DITOLAK")
    st.markdown("---")
    st.caption("Model: Random Forest Classifier\nDataset: Loan Prediction (Kaggle)\nDeveloped with Streamlit")

# ── Input Form ────────────────────────────────────────────────
st.subheader("📋 Masukkan Data Pemohon Pinjaman")

col_left, col_right = st.columns(2)

with col_left:
    st.markdown("**👤 Data Personal**")
    gender        = st.selectbox("Jenis Kelamin",      ["Male", "Female"])
    married       = st.selectbox("Status Pernikahan",  ["Yes", "No"])
    dependents    = st.selectbox("Jumlah Tanggungan",  ["0", "1", "2", "3+"])
    education     = st.selectbox("Pendidikan",         ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Status Pekerjaan",   ["Tidak Wiraswasta", "Wiraswasta"])
    property_area = st.selectbox("Lokasi Properti",    ["Semiurban", "Urban", "Rural"])

with col_right:
    st.markdown("**💰 Data Finansial**")
    app_inc   = st.number_input("Pendapatan Pemohon (Rp/bulan)",
                                min_value=0, max_value=100000, value=5000, step=500,
                                help="Pendapatan bulanan pemohon utama")
    coap_inc  = st.number_input("Pendapatan Co-Pemohon (Rp/bulan)",
                                min_value=0, max_value=100000, value=0, step=500,
                                help="Pendapatan pasangan/co-pemohon, isi 0 jika tidak ada")
    loan_amt  = st.number_input("Jumlah Pinjaman yang Diminta (Ribu Rp)",
                                min_value=1, max_value=10000, value=128, step=10)
    loan_term = st.selectbox("Tenor Pinjaman",
                             [360, 180, 120, 84, 60, 36, 12, 480],
                             format_func=lambda x: f"{x} hari ({x//30} bulan)")
    cr_hist   = st.radio("Riwayat Kredit",
                         ["✅ Baik — Tidak ada tunggakan (1)",
                          "❌ Buruk — Memiliki tunggakan (0)"],
                         index=0,
                         help="Riwayat pembayaran kredit sebelumnya")

# ── Tombol Prediksi ───────────────────────────────────────────
st.markdown("---")
predict_btn = st.button(
    "🔮  Prediksi Kelayakan Pinjaman",
    use_container_width=True,
    type="primary"
)

if predict_btn:
    # ── Encoding Input ────────────────────────────────────────
    g   = 1 if gender == "Male" else 0
    m   = 1 if married == "Yes" else 0
    d   = {"0": 0, "1": 1, "2": 2, "3+": 3}[dependents]
    e   = 0 if education == "Graduate" else 1
    s   = 1 if "Wiraswasta" in self_employed and "Tidak" not in self_employed else 0
    ch  = 1 if "Baik" in cr_hist else 0

    # ── Feature Engineering ───────────────────────────────────
    al  = np.log1p(app_inc)
    cl2 = np.log1p(coap_inc)
    ll  = np.log1p(loan_amt)
    ti  = app_inc + coap_inc
    tl  = np.log1p(ti)
    em  = loan_amt / (loan_term + 1e-9)
    eml = np.log1p(em)
    lr  = loan_amt / (ti + 1)
    ar  = 1 if property_area == "Rural"     else 0
    asu = 1 if property_area == "Semiurban" else 0
    au  = 1 if property_area == "Urban"     else 0

    # ── Prediksi ──────────────────────────────────────────────
    inp    = np.array([[g, m, d, e, s, ch, loan_term,
                        al, cl2, ll, tl, eml, lr, ar, asu, au]])
    inp_sc = scaler.transform(inp)
    pred   = model.predict(inp_sc)[0]
    prob   = model.predict_proba(inp_sc)[0]

    # ── Tampilkan Hasil ───────────────────────────────────────
    st.markdown("### 🎯 Hasil Prediksi")

    if pred == 1:
        st.success(f"✅  **PINJAMAN DISETUJUI**  —  "
                   f"Probabilitas Disetujui: **{prob[1]*100:.1f}%**")
        st.progress(float(prob[1]))
        if prob[1] >= 0.8:
            st.info("💡 Profil sangat kuat! Pemohon memiliki kelayakan tinggi.")
        else:
            st.info("💡 Pemohon memenuhi kriteria dasar kelayakan pinjaman.")
    else:
        st.error(f"❌  **PINJAMAN DITOLAK**  —  "
                 f"Probabilitas Disetujui: **{prob[1]*100:.1f}%**")
        st.progress(float(prob[1]))
        if ch == 0:
            st.warning("⚠️ **Utama:** Riwayat kredit buruk adalah penyebab utama penolakan.")
        elif ti < 3000:
            st.warning("⚠️ **Utama:** Total pendapatan terlalu rendah untuk jumlah pinjaman ini.")
        else:
            st.warning("⚠️ Pertimbangkan: kurangi jumlah pinjaman atau perpanjang tenor.")

    # ── Metrik Detail ─────────────────────────────────────────
    ca, cb = st.columns(2)
    ca.metric("Probabilitas Disetujui", f"{prob[1]*100:.1f}%",
              delta=f"{(prob[1]-0.5)*100:+.1f}% dari batas 50%")
    cb.metric("Probabilitas Ditolak",   f"{prob[0]*100:.1f}%")

    # ── Tabel Faktor ──────────────────────────────────────────
    st.markdown("### 📊 Analisis Faktor Pemohon")
    facts = pd.DataFrame({
        "Faktor"        : ["Riwayat Kredit", "Total Pendapatan",
                           "Jumlah Pinjaman", "Cicilan/Hari (EMI)",
                           "Loan-Income Ratio", "Tenor"],
        "Nilai"         : [
            "Baik ✅"  if ch else "Buruk ❌",
            f"Rp {ti:,.0f}",
            f"Rp {loan_amt:,} Ribu",
            f"{em:.2f} Ribu/hari",
            f"{lr:.3f}",
            f"{loan_term} hari ({loan_term//30} bulan)"
        ],
        "Status"        : [
            "✅ Mendukung"          if ch     else "❌ Risiko Tinggi",
            "✅ Mencukupi"          if ti>5000 else "⚠️ Perlu Ditingkatkan",
            "✅ Wajar"              if loan_amt<200 else "⚠️ Besar",
            "✅ Ringan"             if em<2   else "⚠️ Berat",
            "✅ Aman (<0.5)"        if lr<0.5 else "⚠️ Tinggi (>0.5)",
            "✅ Standar (30 thn)"   if loan_term==360 else "ℹ️ Non-Standar"
        ],
        "Bobot Pengaruh": ["⭐⭐⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐", "⭐⭐⭐", "⭐⭐", "⭐"]
    })
    st.dataframe(facts, use_container_width=True, hide_index=True)

    # ── Rekomendasi ───────────────────────────────────────────
    if pred == 0:
        st.markdown("### 💡 Rekomendasi untuk Meningkatkan Peluang")
        recs = []
        if ch == 0:
            recs.append("🔑 **Perbaiki riwayat kredit** — lunasi semua tunggakan yang ada")
        if ti < 5000:
            recs.append("💼 **Tingkatkan pendapatan** atau tambahkan co-pemohon berpenghasilan")
        if lr > 0.5:
            recs.append("📉 **Kurangi jumlah pinjaman** atau pinjam secara bertahap")
        if em > 2:
            recs.append("📅 **Perpanjang tenor** pinjaman untuk mengurangi cicilan harian")
        if not recs:
            recs.append("📋 Coba ajukan pinjaman dengan jumlah lebih kecil terlebih dahulu")
        for rec in recs:
            st.write(rec)

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "🤖 Model: Random Forest Classifier  |  "
    "📊 Dataset: Loan Prediction — Kaggle (Analytics Vidhya)  |  "
    "🚀 Dibuat dengan Streamlit  |  "
    "⚠️ Hasil prediksi bersifat indikatif, bukan keputusan resmi lembaga keuangan"
)
