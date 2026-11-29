#!/usr/bin/env python3
"""
Aplikasi CLI Interaktif Pengujian Model Deteksi Berita Hoaks.
Tinggal jalankan: python test_interactive.py
"""

import os
import sys
import warnings

# Sembunyikan pesan log internal TensorFlow & warning mask Keras
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", message=".*does not support masking.*")

import tensorflow as tf
from tensorflow import keras

from text_utils import clean_text

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "hoax_bilstm_model.keras")

def print_banner():
    print("\n" + "="*65)
    print("   🔍 SISTEM DETEKSI BERITA HOAKS (BI-LSTM DEEP LEARNING) 🔍   ")
    print("="*65)
    print("Model file: models/hoax_bilstm_model.keras")
    print("Ketik berita yang ingin diuji, lalu tekan ENTER.")
    print("Ketik 'exit' atau 'q' untuk keluar.\n" + "-"*65)

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: File model tidak ditemukan di {MODEL_PATH}")
        sys.exit(1)

    print("[*] Sedang memuat model BiLSTM ke memori...")
    model = keras.models.load_model(MODEL_PATH)
    print("✅ Model berhasil dimuat dan siap digunakan!")

    print_banner()

    # Contoh berita siap pakai untuk panduan
    print("💡 Contoh teks yang bisa dicoba:")
    print("  1. Beredar kabar bansos saldo dana 5 juta gratis lewat link pendaftaran ini")
    print("  2. Kemenkes mengimbau masyarakat untuk melengkapi vaksinasi polio di puskesmas\n")

    while True:
        try:
            user_input = input("\n📝 Masukkan teks berita: ").strip()
            if not user_input:
                continue

            if user_input.lower() in ["exit", "q", "keluar"]:
                print("\nTerima kasih telah menggunakan sistem deteksi hoaks. Sampai jumpa!")
                break

            # Normalisasi & inferensi teks
            cleaned_input = clean_text(user_input) or user_input.lower()
            tensor_in = tf.constant([cleaned_input])
            prob = float(model.predict(tensor_in, verbose=0)[0][0])
            is_hoax = prob >= 0.50
            conf = (prob if is_hoax else 1.0 - prob) * 100.0

            print("\n" + "—"*50)
            if is_hoax:
                print(f"Hasil Klasifikasi : 🚨 HOAKS (TERINDIKASI PALSU)")
            else:
                print(f"Hasil Klasifikasi : ✅ FAKTA / RESMI (VALID)")
            print(f"Tingkat Keyakinan : {conf:.2f}% (Probabilitas Hoaks: {prob:.4f})")
            print("—"*50)

        except (KeyboardInterrupt, EOFError):
            print("\nProgram dihentikan.")
            break

if __name__ == "__main__":
    main()
