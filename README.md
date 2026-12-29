# 🔥 Wildfire Alarm Prediction

Sistem Peringatan Dini Potensi Kebakaran Hutan (*Wildfire Alarm Prediction*) berbasis *Machine Learning* yang membandingkan performa **Artificial Neural Network (ANN)** dan **XGBoost**. Proyek ini dibuat untuk memenuhi Ujian Akhir Praktikum (UAP) Pembelajaran Mesin bertema *Environment*.

## 👤 Identitas Pembuat
- **Nama:** Muaz Izzuddin Syarif Hikmatiyar
- **NIM:** 202510370110234
- **Mata Kuliah / Kelas:** Pembelajaran Mesin — K

## 🌐 Tautan Demo Langsung
- **Streamlit App:** https://wildfire-alarm-prediction-7ze8oubstf9lzookfekcvn.streamlit.app/

---

## 📊 Perbandingan & Evaluasi Model

Sistem ini mengklasifikasikan risiko kebakaran hutan menjadi dua kategori:
- **Kelas A–B (0):** Alarm Normal (Risiko Kebakaran Kecil / Terkendali)
- **Kelas C–G (1):** Alarm Bahaya (Potensi Kebakaran Besar)

### 1. Ringkasan Metrik Evaluasi

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **ANN (Feedforward NN)** | 76.73% | 25.29% | 29.82% | 27.37% |
| **XGBoost** | 71.58% | 29.14% | **65.19%** | **40.28%** |

### 2. Visualisasi Loss Curve & Confusion Matrix

<img width="819" height="206" alt="Cuplikan layar 2026-12-26 023136" src="https://github.com/user-attachments/assets/f02cec9f-3b76-4d21-968b-9534a44cc232" />

### 3. Analisis Hasil
- **Loss Curve ANN (Balanced):** Model dilatih selama 15 *epoch* (0–14). *Training loss* turun konsisten dari ~0,76 hingga ~0,64, sedangkan *validation loss* stabil di rentang ~0,63–0,65 dan semakin rapat dengan *training loss* di akhir pelatihan.
- **Confusion Matrix :**
  - **ANN:** *True Negative* **2.954**, *False Positive* **2.169**, *False Negative* **255**, *True Positive* **622**.
  - **XGBoost:** *True Negative* **3.731**, *False Positive* **1.392**, *False Negative* **295**, *True Positive* **582**.
- **Rekomendasi Model:** Pada kasus peringatan dini kebakaran hutan, model **XGBoost** lebih direkomendasikan karena mampu menjaga keseimbangan deteksi dengan nilai **Recall** dan **F1-Score** yang tinggi, sehingga meminimalkan risiko kebakaran besar yang terlewat (*False Negative*).

---

## 📁 Struktur Proyek

```text
Wildfire-Alarm-Prediction/
├── .gitignore
├── app.py                        # Aplikasi web Streamlit
├── requirements.txt              # Daftar library Python yang dibutuhkan
├── README.md                     # Dokumentasi proyek
├── ann_wildfire_model.h5         # Model ANN terlatih
├── xgb_wildfire_model.pkl        # Model XGBoost terlatih
├── scaler.pkl                    # Scaler untuk normalisasi input ANN
├── encoders.pkl                  # Label encoder untuk fitur kategorikal 
└── evaluasi_model.png            # Visualisasi evaluasi model  
```
---
## 🚀 Cara Menjalankan Secara Lokal
Pastikan di komputer sudah terinstal Python (disarankan versi 3.9–3.11) dan Git.

1. **Clone repositori dari GitHub:**
   ```bash
   git clone https://github.com/202510370110234/Wildfire-Alarm-Prediction.git
   cd Wildfire-Alarm-Prediction
   ```

2. **(Opsional tapi disarankan) Buat dan aktifkan virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - **Windows (CMD):**
     ```cmd
     python -m venv venv
     venv\Scripts\activate.bat
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```
3. **Install semua dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan aplikasi web Streamlit:**
   ```bash
   streamlit run app.py
   ```

5. **Buka di browser:**
   Jika browser tidak terbuka otomatis, akses alamat lokal yang muncul di terminal:
   ```text
   http://localhost:8501
   ```

6. **Menghentikan program:**
   Tekan **`Ctrl + C`** di terminal.
