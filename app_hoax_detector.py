import streamlit as st
import joblib
import os

# ======== FIX 1: Pastikan nama file sesuai dengan file yang ada ========
MODEL_PATH = "naive_bayes_model_Update.pkl"
VECTORIZER_PATH = "tfidf_vectorizer_Update.pkl"

# ======== FIX 2: Cek keberadaan file sebelum load ========
model_loaded = False
if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    model_loaded = True

# Logo dan identitas kampus
col1, col2 = st.columns([1, 5])
with col1:
    st.image("logo_unissula.png", width=90)
with col2:
    st.markdown("""
    <div style="line-height: 1.2;">
        <p style='font-size:22px; font-weight: bold; margin-bottom: 6px;'>Universitas Islam Sultan Agung</p>
        <p style='font-size:18px; margin-bottom: 2px;'>Fakultas Teknologi Industri</p>
        <p style='font-size:18px;'>Teknik Informatika</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Judul aplikasi
st.markdown("<h1 style='text-align: center;'>🔍 Deteksi Hoax pada Teks</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align: center;'>Aplikasi ini menggunakan model <b>Naive Bayes</b> dan teknik <b>TF-IDF</b> untuk mendeteksi apakah sebuah teks termasuk hoax atau bukan.</p>",
    unsafe_allow_html=True
)

st.markdown("---")

# Input teks
input_text = st.text_area("Masukkan teks:")

# Tombol prediksi
if st.button("Prediksi"):
    if not model_loaded:
        st.error("❌ Model atau vectorizer belum ditemukan. Harap pastikan file `naive_bayes_model_Update.pkl` dan `tfidf_vectorizerUpdate.pkl` ada di folder ini.")
    elif input_text.strip() == "":
        st.warning("⚠️ Silakan masukkan teks terlebih dahulu.")
    else:
        input_vector = vectorizer.transform([input_text])
        prediction = model.predict(input_vector)[0]
        proba = model.predict_proba(input_vector)[0]

        # Probabilitas dalam format persen
        proba_hoax = proba[1] * 100
        proba_benar = proba[0] * 100

        if prediction == 1:
            st.markdown("<div style='background-color:#ffe6e6; padding:10px; border-radius:10px;'>💣 <b>Hasil:</b> <span style='color:#800000;'>HOAX</span></div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='background-color:#e6ffe6; padding:10px; border-radius:10px;'>✅ <b>Hasil:</b> <span style='color:green;'>BUKAN HOAX</span></div>", unsafe_allow_html=True)

        # Tampilkan probabilitas
        st.markdown("### 📊 Probabilitas:")
        st.markdown(f"➤ **Hoax** : {proba_hoax:.2f}%")
        st.markdown(f"➤ **Benar** : {proba_benar:.2f}%")
