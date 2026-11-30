"""
Script Contoh Pemanggilan Model Deteksi Berita Hoaks IndoBERT Lite (TensorFlow / tf-keras).
Dibuat untuk referensi integrasi ke Web Dashboard.
"""

import os
import re
import sys

# Wajib diset sebelum import tensorflow agar transformers kompatibel dengan tf-keras
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["USE_TORCH"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
from transformers import BertTokenizer, TFAutoModelForSequenceClassification

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models", "indobert_hoax_tf")


def load_hoax_detector(model_dir=MODEL_DIR):
    if not os.path.exists(model_dir):
        raise FileNotFoundError(
            f"Direktori model tidak ditemukan di {model_dir}. "
            "Pastikan notebook deteksi_hoaks_indobert.ipynb telah dijalankan."
        )

    print(f"[*] Memuat model IndoBERT dari: {model_dir} ...")
    tokenizer = BertTokenizer.from_pretrained(model_dir)
    model = TFAutoModelForSequenceClassification.from_pretrained(model_dir)
    print("[+] Model IndoBERT berhasil dimuat!")
    return tokenizer, model


def predict_news(tokenizer, model, text: str) -> dict:
    clean_in = re.sub(r"[^\w\s]", " ", re.sub(r"http\S+|www\S+", " ", text))
    clean_in = re.sub(r"\s+", " ", clean_in).strip()
    inputs = tokenizer(
        clean_in,
        return_tensors="tf",
        truncation=True,
        max_length=96,
        padding=True
    )
    logits = model(inputs).logits
    probs = tf.nn.softmax(logits, axis=-1).numpy()[0]
    prob_fakta, prob_hoax = float(probs[0]), float(probs[1])

    is_hoax = prob_hoax >= 0.50
    confidence = (prob_hoax if is_hoax else prob_fakta) * 100.0

    return {
        "input_text": text,
        "is_hoax": is_hoax,
        "label": "HOAKS" if is_hoax else "FAKTA / VALID",
        "hoax_probability": round(prob_hoax, 4),
        "confidence_percentage": round(confidence, 2)
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Uji coba inferensi model IndoBERT deteksi berita hoaks.")
    parser.add_argument("--text", type=str, default=None, help="Kalimat berita yang ingin diuji")
    args = parser.parse_args()

    tokenizer, model = load_hoax_detector()

    if args.text:
        test_samples = [args.text]
    else:
        test_samples = [
            "Prabowo menjadi Presiden",
            "Kementerian Kesehatan mengumumkan jadwal imunisasi polio",
            "Kode token listrik gratis untuk tiga bulan pemakaian",
            "Beredar tautan di media sosial mengklaim pemerintah membagikan bantuan saldo dana 5 juta rupiah tanpa syarat."
        ]

    print("\n" + "=" * 65)
    print("HASIL PENGUJIAN INFERENSI MODEL INDOBERT LITE (TENSORFLOW)")
    print("=" * 65)

    for i, sample in enumerate(test_samples, 1):
        res = predict_news(tokenizer, model, sample)
        badge = "🚨 HOAKS" if res["is_hoax"] else "✅ FAKTA"
        print(f"\n[Kasus {i}]")
        print(f"Teks Berita      : {res['input_text']}")
        print(f"Klasifikasi      : {badge} ({res['label']})")
        print(f"Probabilitas Hoaks: {res['hoax_probability']}")
        print(f"Tingkat Keyakinan: {res['confidence_percentage']}%")

    print("\n" + "=" * 65)
