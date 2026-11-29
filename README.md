# Deteksi Berita Hoaks Menggunakan Bidirectional LSTM

Proyek Deep Learning Natural Language Processing (NLP) untuk mendeteksi berita hoaks berbahasa Indonesia dari arsip laporan klarifikasi penanganan hoaks Komdigi (Kementerian Komunikasi dan Digital). Model dibangun menggunakan metode **Bidirectional LSTM (BiLSTM)** dengan Keras / TensorFlow dan diekspor ke dalam format **`.keras`** yang siap diintegrasikan ke web dashboard.

---

## 📁 Struktur Direktori

```
Deteksi Berita Hoax/
├── archive(2)/
│   ├── komdigi_hoaks.csv           # Dataset mentah 17.185 artikel laporan penanganan hoaks
│   └── komdigi_hoaks.json
├── deteksi_hoaks_lstm.ipynb        # [UTAMA] Jupyter Notebook standar Google Colab
├── models/
│   └── hoax_bilstm_model.keras     # [HASIL MODEL] File model .keras end-to-end siap pakai
├── plots/
│   ├── training_history.png        # Grafik riwayat Loss & Accuracy per Epoch
│   └── confusion_matrix.png        # Heatmap Confusion Matrix pada Test Set
├── data/
│   └── processed/
│       ├── train.csv               # Data latih (80%)
│       ├── val.csv                 # Data validasi (10%)
│       └── test.csv                # Data uji (10%)
├── inference_example.py            # Script contoh pemanggilan model untuk developer
├── INTEGRATION_GUIDE.md            # Panduan lengkap integrasi bagi developer website
├── requirements.txt                # Dependensi Python
└── README.md                       # Dokumentasi proyek
```

---

## 🚀 Fitur Utama & Keunggulan Model

1. **Jupyter Notebook Lengkap (`deteksi_hoaks_lstm.ipynb`)**:
   - Disusun dengan format standar **Google Colab** lengkap dengan sel markdown naratif, EDA, visualisasi grafik, dan sel kode terstruktur.
2. **Model End-to-End (`hoax_bilstm_model.keras`)**:
   - Lapisan normalisasi dan `TextVectorization` sudah tertanam di dalam model.
   - Backend web dapat langsung mengirimkan teks string mentah (`str`) tanpa perlu memikirkan tokenisasi atau padding manual.
3. **Arsitektur Bidirectional LSTM (BiLSTM)**:
   - Menangkap konteks kata dari dua arah (maju dan mundur) sehingga mampu memahami makna kalimat berita secara komprehensif.
4. **Siap Diintegrasikan ke Web Dashboard**:
   - Disediakan file `INTEGRATION_GUIDE.md` dengan template kode backend **FastAPI** dan **Flask** siap pakai.

---

## 🛠️ Cara Penggunaan

### Opsi A: Menjalankan di Google Colab
1. Buka [Google Colab](https://colab.research.google.com).
2. Upload file notebook `deteksi_hoaks_lstm.ipynb`.
3. Upload folder dataset `archive(2)/` ke workspace Colab.
4. Jalankan sel kode satu per satu (*Run All*).

### Opsi B: Menjalankan Secara Lokal
1. **Clone/Buka Direktori Proyek**:
   ```bash
   cd "Deteksi Berita Hoax"
   ```
2. **Buat Virtual Environment & Install Dependensi**:
   ```bash
   uv venv .venv --python 3.11
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Buka Notebook**:
   Jalankan VS Code atau Jupyter Lab:
   ```bash
   jupyter lab deteksi_hoaks_lstm.ipynb
   ```
4. **Uji Coba Inferensi Cepat dari Terminal**:
   ```bash
   python inference_example.py --text "Pemerintah membagikan bantuan saldo dana 5 juta gratis melalui tautan berikut"
   ```

---

## 📊 Integrasi ke Web Dashboard

Untuk rekan pengembang web yang bertugas membangun dashboard website, lihat file **[INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md)** untuk:
- Cara memuat model `.keras` dengan 3 baris kode.
- Format input dan output JSON standar.
- Template microservice FastAPI / Flask yang siap disalin.
