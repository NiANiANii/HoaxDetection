"""
Script Contoh Pemanggilan Model Deteksi Berita Hoaks (.keras)
Dibuat untuk referensi integrasi ke Web Dashboard.
"""

import sys
import os
import warnings
import numpy as np

# Suppress TensorFlow logging info & harmless Bidirectional masking warning
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", message=".*does not support masking.*")

import tensorflow as tf
from tensorflow import keras

from text_utils import clean_text

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "hoax_bilstm_model.keras")

def load_hoax_detector(model_path=MODEL_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file tidak ditemukan di {model_path}. Pastikan notebook pelatihan telah dieksekusi.")
    
    print(f"[*] Memuat model dari: {model_path} ...")
    model = keras.models.load_model(model_path)
    print("[+] Model berhasil dimuat!")
    return model

def predict_news(model, text: str) -> dict:
    # Normalisasi teks agar konsisten dengan preprocessing pelatihan
    cleaned = clean_text(text) or text.strip().lower()
    input_data = tf.constant([cleaned])
    probability = float(model.predict(input_data, verbose=0)[0][0])
    
    is_hoax = probability >= 0.50
    confidence = (probability if is_hoax else 1.0 - probability) * 100.0

    return {
        "input_text": text,
        "is_hoax": is_hoax,
        "label": "HOAKS" if is_hoax else "FAKTA / VALID",
        "hoax_probability": round(probability, 4),
        "confidence_percentage": round(confidence, 2)
    }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Uji coba inferensi model deteksi berita hoaks.")
    parser.add_argument("--text", type=str, default=None, help="Kalimat berita yang ingin diuji")
    args = parser.parse_args()

    model = load_hoax_detector()

    if args.text:
        test_samples = [args.text]
    else:
        test_samples = [
            "Beredar tautan di media sosial mengklaim pemerintah membagikan bantuan saldo dana 5 juta rupiah tanpa syarat.",
            "Kementerian Kesehatan mengimbau masyarakat untuk melengkapi vaksinasi polio sesuai jadwal di fasilitas kesehatan terdekat."
        ]

    print("\n" + "="*60)
    print("HASIL PENGUJIAN INFERENSI MODEL BI-LSTM")
    print("="*60)

    for i, sample in enumerate(test_samples, 1):
        res = predict_news(model, sample)
        print(f"\n[Kasus {i}]")
        print(f"Teks Berita : {res['input_text']}")
        print(f"Klasifikasi : {res['label']}")
        print(f"Probabilitas: {res['hoax_probability']}")
        print(f"Tingkat Keyakinan: {res['confidence_percentage']}%")

    print("\n" + "="*60)
