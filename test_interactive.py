#!/usr/bin/env python3
"""
Aplikasi CLI Interaktif Pengujian Model Deteksi Berita Hoaks IndoBERT Lite (TensorFlow).
Tinggal jalankan: ./run.sh atau python test_interactive.py
"""

import os
import re
import sys

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["USE_TORCH"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
from transformers import BertTokenizer, TFAutoModelForSequenceClassification

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models", "indobert_hoax_tf")


def print_banner():
    print("\n" + "=" * 65)
    print("   🤖 SISTEM DETEKSI BERITA HOAKS (INDOBERT LITE - TENSORFLOW) 🤖")
    print("=" * 65)
    print(f"Model directory: {MODEL_DIR}")
    print("Ketik berita yang ingin diuji, lalu tekan ENTER.")
    print("Ketik 'exit' atau 'q' untuk keluar.\n" + "-" * 65)


def main():
    if not os.path.exists(MODEL_DIR):
        print(f"❌ Error: Direktori model tidak ditemukan di {MODEL_DIR}")
        sys.exit(1)

    print("[*] Sedang memuat model IndoBERT ke memori...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    model = TFAutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    print("✅ Model berhasil dimuat dan siap digunakan!")

    print_banner()

    print("💡 Contoh teks yang bisa dicoba:")
    print("  1. Prabowo menjadi Presiden")
    print("  2. Kode token listrik gratis untuk tiga bulan pemakaian\n")

    while True:
        try:
            user_input = input("\n📝 Masukkan teks berita: ").strip()
            if not user_input:
                continue

            if user_input.lower() in ["exit", "q", "keluar"]:
                print("\nTerima kasih telah menggunakan sistem deteksi hoaks. Sampai jumpa!")
                break

            clean_in = re.sub(r"[^\w\s]", " ", re.sub(r"http\S+|www\S+", " ", user_input))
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
            conf = (prob_hoax if is_hoax else prob_fakta) * 100.0

            print("\n" + "—" * 50)
            if is_hoax:
                print("Hasil Klasifikasi : 🚨 HOAKS (TERINDIKASI PALSU)")
            else:
                print("Hasil Klasifikasi : ✅ FAKTA / RESMI (VALID)")
            print(f"Tingkat Keyakinan : {conf:.2f}% (Probabilitas Hoaks: {prob_hoax:.4f})")
            print("—" * 50)

        except (KeyboardInterrupt, EOFError):
            print("\nProgram dihentikan.")
            break


if __name__ == "__main__":
    main()
