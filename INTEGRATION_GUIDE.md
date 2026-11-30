# Panduan Integrasi Model Deteksi Berita Hoaks (IndoBERT Lite TensorFlow) untuk Web Dashboard

Dokumen ini ditujukan kepada pengembang web (*web developer* / *backend engineer*) yang akan mengintegrasikan model deteksi berita hoaks berbasis **IndoBERT Lite (`indobenchmark/indobert-lite-base-p1`)** ke dalam dashboard website.

---

## 1. Spesifikasi Model

- **Direktori Model**: `models/indobert_hoax_tf/`
- **Isi Direktori**:
  - `tf_model.h5` (~47 MB, kompatibel langsung di GitHub < 100 MB)
  - `config.json` (konfigurasi arsitektur ALBERT IndoBERT Lite + `id2label`)
  - `tokenizer_config.json`, `spiece.model` / `vocab.txt` (tokenizer bawaan)
- **Arsitektur**: `TFAutoModelForSequenceClassification` (`transformers` + `tf-keras`)
- **Label Kelas**:
  - `0`: **FAKTA / VALID**
  - `1`: **HOAKS**

---

## 2. Cara Memuat dan Menjalankan Model (Python)

### Instalasi Dependensi Backend Web
```bash
pip install tensorflow tf-keras transformers sentencepiece
```

> [!IMPORTANT]
> Wajib menyetel `os.environ["TF_USE_LEGACY_KERAS"] = "1"` **sebelum** mengimpor `tensorflow` atau `transformers` jika menggunakan TensorFlow 2.16 ke atas.

### Contoh Kode Minimal Pemanggilan Model
```python
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["USE_TORCH"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import tensorflow as tf
from transformers import BertTokenizer, TFAutoModelForSequenceClassification

MODEL_DIR = "models/indobert_hoax_tf"

# 1. Load tokenizer dan model sekali saja saat server startup
tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
model = TFAutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

def predict_hoax(text: str) -> dict:
    # 2. Tokenisasi teks dan prediksi logits
    inputs = tokenizer(text, return_tensors="tf", truncation=True, max_length=128, padding=True)
    logits = model(inputs).logits
    probs = tf.nn.softmax(logits, axis=-1).numpy()[0]

    prob_fakta, prob_hoax = float(probs[0]), float(probs[1])
    is_hoax = prob_hoax >= 0.50
    confidence = (prob_hoax if is_hoax else prob_fakta) * 100.0

    return {
        "text": text,
        "is_hoax": is_hoax,
        "label": "HOAKS" if is_hoax else "FAKTA / VALID",
        "hoax_probability": round(prob_hoax, 4),
        "confidence_percentage": round(confidence, 2)
    }

# Uji coba:
if __name__ == "__main__":
    print(predict_hoax("Prabowo menjadi Presiden"))
    print(predict_hoax("Kode token listrik gratis untuk tiga bulan pemakaian"))
```

---

## 3. Template Endpoint REST API Siap Pakai

### Opsi A: FastAPI (Rekomendasi)
```python
# main.py
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["USE_TORCH"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import tensorflow as tf
from transformers import BertTokenizer, TFAutoModelForSequenceClassification

app = FastAPI(title="API Deteksi Berita Hoaks IndoBERT", version="2.0.0")

MODEL_DIR = "models/indobert_hoax_tf"
tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
model = TFAutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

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
    return {"status": "ok", "model": "indobert-lite-base-p1"}

@app.post("/api/predict", response_model=NewsResponse)
def predict(request: NewsRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Teks berita tidak boleh kosong.")

    inputs = tokenizer(request.text, return_tensors="tf", truncation=True, max_length=128, padding=True)
    probs = tf.nn.softmax(model(inputs).logits, axis=-1).numpy()[0]
    prob_fakta, prob_hoax = float(probs[0]), float(probs[1])
    is_hoax = prob_hoax >= 0.50

    return NewsResponse(
        text=request.text,
        label="HOAKS" if is_hoax else "FAKTA / VALID",
        is_hoax=is_hoax,
        hoax_probability=round(prob_hoax, 4),
        confidence_percentage=round((prob_hoax if is_hoax else prob_fakta) * 100.0, 2)
    )
# Jalankan: uvicorn main:app --host 0.0.0.0 --port 8000
```

### Opsi B: Flask
```python
# app.py
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["USE_TORCH"] = "0"

from flask import Flask, request, jsonify
import tensorflow as tf
from transformers import BertTokenizer, TFAutoModelForSequenceClassification

app = Flask(__name__)
MODEL_DIR = "models/indobert_hoax_tf"
tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
model = TFAutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "Teks tidak boleh kosong"}), 400

    inputs = tokenizer(text, return_tensors="tf", truncation=True, max_length=128, padding=True)
    probs = tf.nn.softmax(model(inputs).logits, axis=-1).numpy()[0]
    prob_fakta, prob_hoax = float(probs[0]), float(probs[1])
    is_hoax = prob_hoax >= 0.50

    return jsonify({
        "text": text,
        "label": "HOAKS" if is_hoax else "FAKTA / VALID",
        "is_hoax": is_hoax,
        "hoax_probability": round(prob_hoax, 4),
        "confidence_percentage": round((prob_hoax if is_hoax else prob_fakta) * 100.0, 2)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
```
