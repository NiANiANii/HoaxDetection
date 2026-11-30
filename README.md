# Deteksi Berita Hoaks Menggunakan IndoBERT Lite (TensorFlow)

Proyek Deep Learning Natural Language Processing (NLP) untuk mendeteksi berita hoaks berbahasa Indonesia menggunakan model **IndoBERT Lite (`indobenchmark/indobert-lite-base-p1`)** berbasis TensorFlow (`tf-keras` + `transformers`).

Dataset latih merupakan gabungan seimbang antara:
- **Kelas Fakta (`0`)**: Berita resmi Antara News, Detik, dan Kompas (`Cleaned Dataset V3`).
- **Kelas Hoaks (`1`)**: Narasi hoaks TurnBackHoax.id (`Cleaned Dataset V3`) + Judul bersih Komdigi (`archive(2)/komdigi_hoaks.csv`).

---

## 📁 Struktur Direktori

```
Deteksi Berita Hoax/
├── Cleaned Dataset V3/             # Antara, Detik, Kompas (Fakta) & TBH (Hoaks)
├── archive(2)/                     # Komdigi hoaks dataset
├── deteksi_hoaks_indobert.ipynb    # [UTAMA] Notebook IndoBERT standar Google Colab
├── deteksi_hoaks_lstm.ipynb        # (Arsip) Notebook BiLSTM sebelumnya
├── models/
│   └── indobert_hoax_tf/           # [MODEL FINAL] Folder bobot TF (~47MB) & Tokenizer
├── plots/
│   ├── indobert_training_history.png
│   └── indobert_confusion_matrix.png
├── inference_example.py            # Contoh script pemanggilan model IndoBERT
├── test_interactive.py             # CLI interaktif pengujian teks
├── run.sh                          # Shortcut menjalankan CLI interaktif
├── INTEGRATION_GUIDE.md            # Panduan integrasi backend Web Dashboard
├── requirements.txt                # Dependensi Python
└── README.md                       # Dokumentasi proyek
```

---

## 🛠️ Cara Menjalankan

### Opsi A: Google Colab
1. Buka [Google Colab](https://colab.research.google.com) dan aktifkan GPU (*Runtime -> Change runtime type -> T4 GPU*).
2. Upload file `deteksi_hoaks_indobert.ipynb`, folder `Cleaned Dataset V3/`, dan `archive(2)/`.
3. Jalankan seluruh sel (*Run All*).

### Opsi B: Lokal (Terminal / VS Code)
1. **Aktifkan Environment & Install Dependensi**:
   ```bash
   uv venv .venv --python 3.11
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Uji Coba Interaktif via Terminal**:
   ```bash
   ./run.sh
   ```
   atau:
   ```bash
   python inference_example.py --text "Prabowo menjadi Presiden"
   ```
