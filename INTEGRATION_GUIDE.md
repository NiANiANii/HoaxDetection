# Panduan Integrasi Model Deteksi Berita Hoaks untuk Web Dashboard

Dokumen ini ditujukan kepada pengembang web (*web developer* / *backend engineer*) yang akan mengintegrasikan model deteksi berita hoaks berformat **`.keras`** ke dalam dashboard website.

---

## 1. Spesifikasi Model

- **File Model**: `models/hoax_bilstm_model.keras`
- **Arsitektur**: Bidirectional LSTM (BiLSTM) dengan Keras / TensorFlow.
- **Tipe Model**: **End-to-End** (lapisan normalisasi dan `TextVectorization` sudah tertanam langsung di dalam file `.keras`).
- **Input**: Array string teks berita mentah (`numpy.ndarray` atau `list` of `str`). Tidak memerlukan preprocessing atau tokenisasi manual di backend web!
- **Output**: Array nilai probabilitas berjenis `float32` dengan rentang `[0.0 - 1.0]`.
  - Nilai $\ge 0.50$ diklasifikasikan sebagai **HOAKS**.
  - Nilai $< 0.50$ diklasifikasikan sebagai **FAKTA / VALID**.

---

## 2. Cara Memuat dan Menjalankan Model (Python)

### Instalasi Dependensi Minimal
Backend web hanya membutuhkan dependensi:
```bash
pip install tensorflow numpy
```
*(Atau jika menggunakan CPU-only di server hosting: `pip install tensorflow-cpu numpy`)*

### Contoh Kode Minimal Pemanggilan Model
```python
import tensorflow as tf
from tensorflow import keras

# 1. Load model sekali saja saat server backend pertama kali dijalankan (startup)
model = keras.models.load_model("models/hoax_bilstm_model.keras")

def predict_hoax(text: str) -> dict:
    # 2. Masukkan teks mentah langsung ke model
    input_data = tf.constant([text])
    probability = float(model.predict(input_data, verbose=0)[0][0])
    
    is_hoax = probability >= 0.50
    confidence = (probability if is_hoax else 1.0 - probability) * 100.0

    return {
        "text": text,
        "is_hoax": is_hoax,
        "label": "HOAKS" if is_hoax else "FAKTA / VALID",
        "hoax_probability": round(probability, 4),
        "confidence_percentage": round(confidence, 2)
    }

# Uji coba:
if __name__ == "__main__":
    test_text = "Beredar video pembagian uang tunai 5 juta dari presiden melalui link berikut"
    result = predict_hoax(test_text)
    print(result)
```

---

## 3. Template Endpoint API Siap Pakai

Berikut adalah template backend REST API yang dapat langsung disalin ke proyek backend web:

### Opsi A: FastAPI (Rekomendasi untuk Performa Tinggi & Dokumentasi Swagger Otomatis)
```python
# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import keras
import numpy as np

app = FastAPI(
    title="API Deteksi Berita Hoaks",
    description="Backend microservice deteksi hoaks berbasis BiLSTM",
    version="1.0.0"
)

# Load model saat inisialisasi
MODEL_PATH = "models/hoax_bilstm_model.keras"
try:
    model = keras.models.load_model(MODEL_PATH)
except Exception as e:
    model = None
    print(f"Error memuat model: {e}")

class NewsRequest(BaseModel):
    text: str

class NewsResponse(BaseModel):
    text: str
    label: str
    is_hoax: bool
    hoax_probability: float
    confidence_percentage: float

@app.get("/api/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/api/predict", response_model=NewsResponse)
def predict(request: NewsRequest):
    if not model:
        raise HTTPException(status_code=500, detail="Model belum siap dimuat.")
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Teks berita tidak boleh kosong.")
    
    input_data = np.array([request.text], dtype=object)
    prob = float(model.predict(input_data, verbose=0)[0][0])
    is_hoax = prob >= 0.50
    conf = (prob if is_hoax else 1.0 - prob) * 100.0

    return NewsResponse(
        text=request.text,
        label="HOAKS" if is_hoax else "FAKTA / VALID",
        is_hoax=is_hoax,
        hoax_probability=round(prob, 4),
        confidence_percentage=round(conf, 2)
    )

# Jalankan dengan: uvicorn main:app --host 0.0.0.0 --port 8000
```

### Opsi B: Flask (Standar Ringan)
```python
# app.py
from flask import Flask, request, jsonify
import keras
import numpy as np

app = Flask(__name__)
model = keras.models.load_model("models/hoax_bilstm_model.keras")

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "Teks tidak boleh kosong"}), 400
    
    prob = float(model.predict(np.array([text], dtype=object), verbose=0)[0][0])
    is_hoax = prob >= 0.50
    
    return jsonify({
        "text": text,
        "label": "HOAKS" if is_hoax else "FAKTA / VALID",
        "is_hoax": is_hoax,
        "hoax_probability": round(prob, 4),
        "confidence_percentage": round((prob if is_hoax else 1.0 - prob) * 100.0, 2)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
```

---

## 4. Format Respon JSON untuk Frontend Web

Contoh respon JSON yang diterima frontend dashboard:
```json
{
  "text": "Beredar klaim bahwa pendaftaran bansos hanya melalui tautan ini",
  "label": "HOAKS",
  "is_hoax": true,
  "hoax_probability": 0.9678,
  "confidence_percentage": 96.78
}
```

### Rekomendasi Tampilan UI Web:
- **Badge Warna**:
  - Jika `is_hoax === true`: Tampilkan badge merah bertuliskan **"HOAKS"**.
  - Jika `is_hoax === false`: Tampilkan badge hijau bertuliskan **"FAKTA / RESMI"**.
- **Progress Bar Keyakinan**:
  - Gunakan `confidence_percentage` untuk progress bar tingkat akurasi prediksi.
- **Rekomendasi Aksi Pengguna**:
  - Berikan tips literasi digital jika terdeteksi hoaks (misal: "Jangan sebarkan informasi ini sebelum memverifikasi ke portal cekfakta / komdigi").
