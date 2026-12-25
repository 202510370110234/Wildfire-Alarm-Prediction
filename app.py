import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import os

# Konfigurasi Halaman
st.set_page_config(
    page_title="Wildfire Alarm Prediction",
    page_icon="🔥",
    layout="wide"
)


# Load Model, Scaler, dan Encoders (di-cache agar cepat)
@st.cache_resource
def load_assets():
    model_ann = tf.keras.models.load_model("ann_wildfire_model.h5")
    model_xgb = joblib.load("xgb_wildfire_model.pkl")
    scaler = joblib.load("scaler.pkl")
    encoders = joblib.load("encoders.pkl")
    return model_ann, model_xgb, scaler, encoders

try:
    model_ann, model_xgb, scaler, encoders = load_assets()
except Exception as e:
    st.error(
        f"Gagal memuat model/file pendukung. Pastikan semua file .h5 dan .pkl "
        f"ada di folder yang sama dengan app.py. Error: {e}"
    )
    st.stop()

# Header Utama
st.title("🔥 Wildfire Alarm Prediction")
st.markdown(
    "**Sistem Peringatan Dini Potensi Kebakaran Hutan** menggunakan perbandingan "
    "model **Artificial Neural Network (ANN)** dan **XGBoost**."
)
st.divider()

# Membuat 2 Tab
tab1, tab2 = st.tabs(["🚨 Prediksi Real-Time", "📊 Evaluasi & Analisis Model"])

# ==================== TAB 1: PREDIKSI ====================
with tab1:
    st.subheader("Masukkan Parameter Kondisi Kebakaran / Lokasi")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fire_year = st.number_input("Tahun Kejadian (FIRE_YEAR)", min_value=1992, max_value=2030, value=2015)
        discovery_doy = st.slider(
            "Hari ke- dalam Tahun (DISCOVERY_DOY)",
            min_value=1, max_value=366, value=180,
            help="1 = 1 Januari, 180 = Akhir Juni, 365 = 31 Desember"
        )
        discovery_time = st.number_input("Waktu Deteksi (Format HHMM, contoh 1430 = 14:30)", min_value=0, max_value=2359, value=1400)
        latitude = st.number_input("Latitude (Garis Lintang)", min_value=17.0, max_value=72.0, value=38.5, format="%.4f")
        
    with col2:
        longitude = st.number_input("Longitude (Garis Bujur)", min_value=-180.0, max_value=-60.0, value=-120.5, format="%.4f")
        state = st.selectbox("Negara Bagian (STATE)", options=sorted(encoders['state'].classes_))
        owner = st.selectbox("Kepemilikan Lahan (OWNER_DESCR)", options=sorted(encoders['owner'].classes_))
        cause = st.selectbox("Dugaan Penyebab (STAT_CAUSE_DESCR)", options=sorted(encoders['cause'].classes_))
    
    st.markdown("---")
    
    if st.button("🔍 Prediksi Risiko Alarm Kebakaran", use_container_width=True, type="primary"):
        # Encode input kategorikal
        state_enc = encoders['state'].transform([state])[0]
        owner_enc = encoders['owner'].transform([owner])[0]
        cause_enc = encoders['cause'].transform([cause])[0]
        
        # Susun DataFrame sesuai urutan fitur saat training
        features = [
            'FIRE_YEAR', 'DISCOVERY_DOY', 'DISCOVERY_TIME',
            'LATITUDE', 'LONGITUDE', 'STATE_ENC', 'OWNER_ENC', 'CAUSE_ENC'
        ]
        input_df = pd.DataFrame([[
            fire_year, discovery_doy, discovery_time,
            latitude, longitude, state_enc, owner_enc, cause_enc
        ]], columns=features)
        
        # Scaling untuk ANN
        input_scaled = scaler.transform(input_df)
        
        # Prediksi ANN
        prob_ann = float(model_ann.predict(input_scaled, verbose=0)[0][0])
        pred_ann = 1 if prob_ann > 0.5 else 0
        
        # Prediksi XGBoost
        prob_xgb = float(model_xgb.predict_proba(input_df)[0][1])
        pred_xgb = int(model_xgb.predict(input_df)[0])
        
        st.subheader("Hasil Perbandingan Prediksi")
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            st.markdown("### 🧠 Model ANN (Feedforward NN)")
            if pred_ann == 1:
                st.error("**ALARM BAHAYA (Kelas C–G)**\n\nPotensi Kebakaran Besar Terdeteksi")
            else:
                st.success("**ALARM NORMAL (Kelas A–B)**\n\nRisiko Kebakaran Kecil / Terkendali")
            st.progress(prob_ann)
            st.caption(f"Probabilitas Kebakaran Besar: **{prob_ann*100:.2f}%**")
            
        with res_col2:
            st.markdown("### 🌲 Model XGBoost *(Direkomendasikan)*")
            if pred_xgb == 1:
                st.error("**ALARM BAHAYA (Kelas C–G)**\n\nPotensi Kebakaran Besar Terdeteksi")
            else:
                st.success("**ALARM NORMAL (Kelas A–B)**\n\nRisiko Kebakaran Kecil / Terkendali")
            st.progress(prob_xgb)
            st.caption(f"Probabilitas Kebakaran Besar: **{prob_xgb*100:.2f}%**")
            
        st.info(
            "💡 **Catatan:** Dalam sistem peringatan dini kebakaran hutan, hasil dari **XGBoost** lebih "
            "direkomendasikan karena memiliki nilai **Recall (65,19%)** yang jauh lebih tinggi dibandingkan ANN (29,82%)."
        )

# ==================== TAB 2: EVALUASI ====================
with tab2:
    st.subheader("Perbandingan Performa Model")
    
    df_eval = pd.DataFrame({
        "Model": ["ANN (Feedforward NN)", "XGBoost"],
        "Accuracy": ["76.73%", "71.58%"],
        "Precision": ["25.29%", "29.14%"],
        "Recall": ["29.82%", "65.19%"],
        "F1-Score": ["27.37%", "40.28%"]
    })
    st.table(df_eval)
    
    if os.path.exists("evaluasi_model.png"):
        st.image(
            "evaluasi_model.png",
            caption="Loss Curve ANN & Confusion Matrix (ANN vs XGBoost)",
            use_container_width=True
        )
    
    st.markdown("""
    ### Analisis Hasil
    - **Loss Curve ANN:** Training berhenti otomatis pada *epoch* ke-5 melalui `EarlyStopping` karena *validation loss* mulai meningkat sementara *training loss* menurun.
    - **Confusion Matrix & Recall:** Dataset memiliki ketidakseimbangan kelas (*imbalanced*), di mana kasus kebakaran kecil (Kelas A–B) jauh lebih banyak dibanding kebakaran besar (Kelas C–G). Meskipun **ANN** mencatatkan akurasi sedikit lebih tinggi (**76,73%**), model **XGBoost** jauh lebih unggul untuk deteksi dini dengan **Recall 65,19%** dan **F1-Score 40,28%** (meminimalkan *False Negative* / kebakaran besar yang terlewat).
    """)