"""
Script untuk meng-generate file deteksi_hoaks_lstm.ipynb dengan format standar Jupyter Notebook / Google Colab.
Sudah dilengkapi strategi De-Biasing (Anti-Shortcut Learning) agar model kebal terhadap prefiks pelaporan seperti "Beredar video mengklaim...".
"""

import json

cells = []
cell_counter = 0

def add_markdown(source):
    global cell_counter
    cell_counter += 1
    cells.append({
        "cell_type": "markdown",
        "id": f"cell_md_{cell_counter}",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().split("\n")]
    })

def add_code(source):
    global cell_counter
    cell_counter += 1
    cells.append({
        "cell_type": "code",
        "id": f"cell_code_{cell_counter}",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().split("\n")]
    })

# ==================== CELL 1: Header ====================
add_markdown("""# 📰 Model Deteksi Berita Hoaks Menggunakan Bidirectional LSTM (Anti-Bias Edition)
**Mata Kuliah:** Kecerdasan Komputasional  
**Tujuan:** Membangun model Deep Learning berbasis Natural Language Processing (NLP) untuk mengklasifikasikan berita berbahasa Indonesia ke dalam kategori **HOAKS (1)** atau **FAKTA / VALID (0)** dari dataset Komdigi, dengan ketahanan penuh terhadap bias template prefiks pelaporan (*Shortcut Learning*), dan mengekspor model akhir dalam format **`.keras`** siap integrasi Web Dashboard.

---

### Alur Kerja (Pipeline):
1. **Setup & Import Libraries**: Menyiapkan environment, TensorFlow, dan akselerasi GPU.
2. **Eksplorasi Data (EDA)**: Menganalisis karakteristik dataset `komdigi_hoaks.csv` (17.185 artikel).
3. **Ekstraksi Inti Klaim & Fakta Murni (De-Biasing)**:
   - Mengekstrak **Judul Bersih** dan **Klaim Inti** (tanpa awalan *"Beredar video di Facebook yang mengklaim..."*).
   - Mengekstrak **Kalimat Fakta Murni** (tanpa kalimat meta-cek-fakta seperti *"klaim tersebut tidak benar"* atau *"dilansir dari turnbackhoax"*).
4. **Augmentasi Prefiks Simetris (*Prefix Invariance*)**: Menambahkan prefiks pelaporan secara seimbang (40%) pada kedua kelas agar model tidak menjadikan kata *"beredar"* atau *"klaim"* sebagai jalan pintas (*spurious correlation*).
5. **Pembagian Dataset**: Stratified Split (80% Training, 10% Validation, 10% Testing).
6. **Lapisan TextVectorization**: Adaptasi kosakata teks bahasa Indonesia ke indeks token.
7. **Arsitektur Model BiLSTM (End-to-End)**: Embedding + Spatial Dropout + Bidirectional LSTM + Dense Layers.
8. **Pelatihan Model & Callbacks**: Adam optimizer, EarlyStopping, ReduceLROnPlateau, dan ModelCheckpoint.
9. **Visualisasi & Evaluasi**: Grafik Loss/Accuracy, Classification Report, Confusion Matrix, dan ROC-AUC.
10. **Adversarial Stress Test & Inferensi**: Uji pasangan kalimat dengan/tanpa prefiks untuk memastikan kekebalan model terhadap bias.""")

# ==================== CELL 2: Setup Dependencies ====================
add_markdown("""## 1. Setup Environment & Import Libraries

Jika Anda menjalankan notebook ini di **Google Colab**, jalankan baris instalasi di bawah ini untuk memastikan seluruh library terpasang.""")

add_code("""# Instalasi library yang dibutuhkan (uncomment jika berjalan di Google Colab)
# !pip install tensorflow pandas numpy scikit-learn matplotlib seaborn

import os
import re
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Set seed untuk reprodusibilitas
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

# Atur style visualisasi
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
sns.set_palette("muted")

print(f"TensorFlow Version: {tf.__version__}")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"Akselerasi GPU Terdeteksi: {gpus}")
else:
    print("ℹ️ Berjalan menggunakan CPU.")""")

# ==================== CELL 3: Pemuatan Dataset ====================
add_markdown("""## 2. Pemuatan & Eksplorasi Dataset (EDA)

Dataset yang digunakan bersumber dari arsip laporan klarifikasi penanganan hoaks Kementerian Komunikasi dan Digital (Komdigi) yang terdiri dari **17.185 baris data**.""")

add_code("""dataset_path = 'archive(2)/komdigi_hoaks.csv'

# Baca dataset dengan pandas
df_raw = pd.read_csv(dataset_path)

print(f"Total baris data: {len(df_raw):,}")
print(f"Kolom yang tersedia: {list(df_raw.columns)}\\n")

# Tampilkan 3 sampel data teratas
df_raw[['title', 'body_text', 'category', 'topics']].head(3)""")

# ==================== CELL 4: Ekstraksi Inti & De-Biasing ====================
add_markdown("""## 3. Ekstraksi Inti Klaim & Fakta Murni (Anti-Bias Pipeline)

Agar model benar-benar belajar dari **isi/substansi berita** dan tidak sekadar menghafal kata pembuka *"Beredar video di Facebook..."*, kita melakukan langkah de-biasing berikut:
1. **Kelas 1 (Hoaks - Klaim Inti)**:
   - Mengambil seluruh **Judul Berita Komdigi** (membersihkan tag `[HOAKS]`, `[DISINFORMASI]`, dll.) karena judul langsung berisi inti klaim palsu.
   - Mengekstrak bagian klaim dari `body_text` **dan membuang seluruh frasa pembuka** (*"Penjelasan: Beredar sebuah unggahan di media sosial... yang mengeklaim..."*).
2. **Kelas 0 (Fakta / Valid - Pernyataan Faktual Murni)**:
   - Mengekstrak kalimat penjelasan setelah kata penanda *"Faktanya"*, **membuang kalimat meta-debunking** (seperti *"klaim tersebut tidak benar"*, *"adalah hoaks"*, *"dilansir dari turnbackhoax.id"*), serta menyertakan kolom `excerpt` faktual.
   - Dengan demikian, kelas Fakta berisi kalimat informasi resmi murni yang netral dan realistis.""")

add_code("""# Regex untuk menghapus frasa pembuka template pelaporan Komdigi
REPORTING_PREFIX_REGEX = re.compile(
    r'^(?:kategori\\s*[:\\-]?\\s*(?:disinformasi|hoaks|misinformasi)\\s*)?'
    r'(?:penjelasan\\s*[:\\-]?\\s*)?'
    r'(?:telah\\s+)?(?:beredar|muncul|tersebar|viral|ditemukan|beredarnya).*?'
    r'(?:(?:yang\\s+)?(?:mengeklaim|mengklaim|menyatakan|menyebutkan|menarasikan|memperlihatkan|mengabarkan|menginformasikan|mengatasnamakan|berisi\\s+narasi|dengan\\s+narasi|bernarasikan)|isu\\s+bahwa|bahwa)\\s*'
    r'(?:bahwa|adanya|:\\s*“|:\\s*"|:\\s*)?\\s*',
    re.IGNORECASE | re.DOTALL
)

# Kata kunci meta-debunking yang harus disaring dari kalimat Fakta
DEBUNKING_KEYWORDS = [
    'klaim tersebut', 'klaim ini', 'adalah hoaks', 'merupakan hoaks',
    'adalah tidak benar', 'tidak benar', 'turnbackhoax', 'cek fakta',
    'mafindo', 'dilansir dari', 'dikutip dari', 'tim pemeriksa',
    'informasi tersebut palsu', 'kabar tersebut hoaks', 'kabar bohong',
    'disinformasi', 'misinformasi', 'klarifikasi tersebut'
]

def extract_pure_claim(body_text):
    if not isinstance(body_text, str):
        return None
    parts = re.split(r'\\b(?:faktanya|fakanya|setelah ditelusuri|hasil penelusuran|berdasarkan penelusuran)\\b', body_text, flags=re.IGNORECASE)
    if len(parts) >= 2:
        raw_claim = parts[0].strip()
        # Hapus pembuka pelaporan
        pure_claim = REPORTING_PREFIX_REGEX.sub('', raw_claim).strip()
        # Bersihkan sisa 'yang mengeklaim', tanda kutip di awal/akhir
        pure_claim = re.sub(r'^(?:yang\\s+)?(?:mengeklaim|mengklaim|menyatakan|menyebutkan|bahwa)\\s+', '', pure_claim, flags=re.IGNORECASE).strip()
        pure_claim = pure_claim.strip('“”"\\\' ')
        if len(pure_claim.split()) >= 5:
            return pure_claim
    return None

def extract_pure_fact(body_text, excerpt_text=None):
    facts_collected = []
    # Ambil excerpt jika tersedia (biasanya murni pernyataan fakta)
    if isinstance(excerpt_text, str) and len(excerpt_text.strip().split()) >= 6:
        ex_clean = excerpt_text.strip()
        if not any(kw in ex_clean.lower() for kw in DEBUNKING_KEYWORDS):
            facts_collected.append(ex_clean)

    if isinstance(body_text, str):
        parts = re.split(r'\\b(?:faktanya|fakanya|setelah ditelusuri|hasil penelusuran|berdasarkan penelusuran)\\b', body_text, flags=re.IGNORECASE)
        if len(parts) >= 2:
            raw_fact = re.sub(r'link counter.*', '', parts[1], flags=re.IGNORECASE | re.DOTALL).strip()
            # Pisahkan per kalimat dan saring kalimat meta-debunking
            sentences = re.split(r'(?<=[.!?])\\s+', raw_fact)
            kept = []
            for s in sentences:
                s_clean = s.strip().lstrip(',. ')
                s_low = s_clean.lower()
                if any(kw in s_low for kw in DEBUNKING_KEYWORDS):
                    continue
                if len(s_clean.split()) >= 6:
                    kept.append(s_clean)
            if kept:
                facts_collected.append(" ".join(kept))
    return facts_collected

hoax_texts = []
fact_texts = []

# 1. Ekstrak seluruh Judul Bersih Komdigi (17k+ klaim inti ringkas)
for title in df_raw['title'].dropna():
    clean_title = re.sub(r'^\\[[^\\]]+\\]\\s*', '', title).strip()
    # Bersihkan kata 'video', 'foto' di awal judul jika ada (misal 'Video Presiden...' -> tetap informatif, atau biarkan utuh kecuali tag)
    if len(clean_title.split()) >= 4:
        hoax_texts.append(clean_title)

# 2. Ekstrak Klaim Inti & Fakta Murni dari body_text
for idx, row in df_raw.iterrows():
    c = extract_pure_claim(row['body_text'])
    if c:
        hoax_texts.append(c)
    
    f_list = extract_pure_fact(row['body_text'], row.get('excerpt'))
    fact_texts.extend(f_list)

# Hapus duplikat
hoax_texts = list(dict.fromkeys(hoax_texts))
fact_texts = list(dict.fromkeys(fact_texts))

print(f"Total klaim hoaks murni terkumpul : {len(hoax_texts):,}")
print(f"Total pernyataan fakta murni       : {len(fact_texts):,}")

# Seimbangkan jumlah kedua kelas
min_count = min(len(hoax_texts), len(fact_texts))
random.shuffle(hoax_texts)
random.shuffle(fact_texts)

balanced_hoaxes = hoax_texts[:min_count]
balanced_facts = fact_texts[:min_count]

print(f"Jumlah data seimbang per kelas     : {min_count:,}")""")

# ==================== CELL 5: Pembersihan & Augmentasi Prefiks Simetris ====================
add_markdown("""## 4. Pembersihan Teks & Augmentasi Prefiks Simetris (*Prefix Invariance*)

Untuk memutus korelasi antara kata pembuka (*"Beredar video di Facebook yang mengklaim..."*) dengan label Hoaks, kita menerapkan **Augmentasi Simetris**:
- Pertama, teks dibersihkan (case folding, hapus URL, tag, tanda baca khusus).
- Kemudian, **40% dari data Hoaks DAN 40% dari data Fakta** secara acak diberi prefiks pelaporan yang sama.
- Sementara **60% dari data Hoaks DAN 60% dari data Fakta** dibiarkan polos tanpa prefiks.

Dengan distribusi yang 100% simetris ini, probabilitas bersyarat kata *"beredar"* terhadap kelas Hoaks menjadi **50:50 (netral)**, sehingga model BiLSTM **dipaksa mempelajari pola makna kalimat**, bukan prefiksnya!""")

add_code("""def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'\\[.*?\\]', ' ', text)                  # Tag kurung siku
    text = re.sub(r'http\\S+|www\\S+|https\\S+', ' ', text)  # URL
    text = re.sub(r'@\\w+', ' ', text)                      # Mention medsos
    text = re.sub(r'\\+?\\d[\\d\\-\\s]{7,}\\d', ' ', text)   # Nomor telepon
    text = re.sub(r'[^a-zA-Z0-9\\s]', ' ', text)           # Karakter khusus & tanda baca
    text = re.sub(r'\\s+', ' ', text).strip()               # Spasi berlebih
    return text

# Bersihkan dulu teks murni
clean_hoaxes = [clean_text(t) for t in balanced_hoaxes]
clean_facts  = [clean_text(t) for t in balanced_facts]

# Filter teks terlalu pendek (< 4 kata)
clean_hoaxes = [t for t in clean_hoaxes if len(t.split()) >= 4]
clean_facts  = [t for t in clean_facts if len(t.split()) >= 4]

min_clean = min(len(clean_hoaxes), len(clean_facts))
clean_hoaxes = clean_hoaxes[:min_clean]
clean_facts  = clean_facts[:min_clean]

# Pool prefiks pelaporan untuk Augmentasi Simetris
REPORTING_PREFIXES = [
    "beredar video di media sosial yang mengklaim bahwa ",
    "beredar unggahan di facebook dengan narasi yang menyebutkan ",
    "viral di media sosial whatsapp pesan berantai mengklaim ",
    "beredar informasi di media sosial yang menyatakan bahwa ",
    "tersebar unggahan video di tiktok yang mengeklaim ",
    "beredar kabar di masyarakat bahwa ",
    "beredar sebuah unggahan berisi narasi bahwa ",
    "beredar tangkapan layar di media sosial mengabarkan bahwa "
]

def apply_symmetrical_augmentation(texts, aug_ratio=0.40):
    augmented = []
    for t in texts:
        # Simpan versi murni tanpa prefiks
        augmented.append(t)
        # Secara acak buat juga versi berprefiks dengan probabilitas yang identik antar kelas
        if random.random() < aug_ratio:
            prefix = random.choice(REPORTING_PREFIXES)
            augmented.append(prefix + t)
    return augmented

aug_hoaxes = apply_symmetrical_augmentation(clean_hoaxes, aug_ratio=0.40)
aug_facts  = apply_symmetrical_augmentation(clean_facts, aug_ratio=0.40)

# Seimbangkan final
final_min = min(len(aug_hoaxes), len(aug_facts))
random.shuffle(aug_hoaxes)
random.shuffle(aug_facts)

df_data = pd.DataFrame({
    'text': aug_hoaxes[:final_min] + aug_facts[:final_min],
    'label': [1] * final_min + [0] * final_min
})
df_data = df_data.sample(frac=1.0, random_state=42).reset_index(drop=True)

print(f"Total dataset final (setelah augmentasi simetris): {len(df_data):,} baris")
dist = df_data['label'].value_counts().rename({1: '1 (Hoaks)', 0: '0 (Fakta / Valid)'})
print("Distribusi label:")
print(dist)

# Cek distribusi panjang kata
df_data['word_count'] = df_data['text'].str.split().str.len()
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(data=df_data, x='word_count', hue='label', bins=40, kde=True, ax=ax)
ax.set_title("Distribusi Panjang Kata Teks (Hoaks vs Fakta)")
ax.set_xlabel("Jumlah Kata")
ax.set_ylabel("Frekuensi")
plt.tight_layout()
plt.show()

print(f"Rata-rata panjang kata: {df_data['word_count'].mean():.1f} kata")
print(f"Persentil 95 panjang kata: {np.percentile(df_data['word_count'], 95):.1f} kata")""")

# ==================== CELL 6: Dataset Split ====================
add_markdown("""## 5. Pembagian Dataset (Train, Validation, Test)

Dataset dibagi menggunakan metode **Stratified Split** untuk mempertahankan proporsi kelas:
- **80% Training Set**: Untuk melatih bobot model.
- **10% Validation Set**: Untuk memonitor loss dan tuning hyperparameter / early stopping.
- **10% Test Set**: Untuk evaluasi performa akhir yang objektif.""")

add_code("""X = df_data['text'].values
y = df_data['label'].values

# Split Train (80%) dan Temp (20%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Split Temp menjadi Validation (10%) dan Test (10%)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# Simpan data terproses ke folder data/processed/
os.makedirs("data/processed", exist_ok=True)
pd.DataFrame({'text': X_train, 'label': y_train}).to_csv("data/processed/train.csv", index=False)
pd.DataFrame({'text': X_val, 'label': y_val}).to_csv("data/processed/val.csv", index=False)
pd.DataFrame({'text': X_test, 'label': y_test}).to_csv("data/processed/test.csv", index=False)

print(f"Jumlah Data Latih (Train)      : {len(X_train):,} sampel")
print(f"Jumlah Data Validasi (Val)     : {len(X_val):,} sampel")
print(f"Jumlah Data Uji (Test)         : {len(X_test):,} sampel")""")

# ==================== CELL 7: TextVectorization ====================
add_markdown("""## 6. Lapisan `TextVectorization` Keras

Lapisan `TextVectorization` ditanamkan langsung di dalam model agar file `.keras` dapat menerima input string mentah secara langsung saat diintegrasikan ke web dashboard.""")

add_code("""MAX_TOKENS = 20000       # Maksimal kosakata kata paling sering muncul
MAX_SEQ_LEN = 120        # Maksimal panjang sekuens

text_vectorizer = layers.TextVectorization(
    max_tokens=MAX_TOKENS,
    output_mode='int',
    output_sequence_length=MAX_SEQ_LEN,
    name="text_vectorizer"
)

# Adaptasi vocabulary pada data latih saja (mencegah data leakage)
print("Mengadaptasikan TextVectorization pada data latih...")
text_vectorizer.adapt(X_train)

vocab = text_vectorizer.get_vocabulary()
print(f"Total kosakata yang dipelajari: {len(vocab):,} kata")
print(f"10 Token pertama: {vocab[:10]}")""")

# ==================== CELL 8: Arsitektur Model BiLSTM ====================
add_markdown("""## 7. Membangun Arsitektur Model Bidirectional LSTM

Arsitektur model dirancang secara **End-to-End** dengan regularisasi (*SpatialDropout1D* dan *Dropout*) agar menggeneralisasi konteks kalimat berita dengan optimal.""")

add_code("""def build_hoax_bilstm_model(vectorizer, max_tokens=20000, embed_dim=128, lstm_units=64):
    # Input berupa string mentah
    raw_text_input = keras.Input(shape=(1,), dtype=tf.string, name="raw_news_text")
    
    # 1. Vectorization Layer
    vectorized_seq = vectorizer(raw_text_input)
    
    # 2. Embedding Layer
    embedded = layers.Embedding(
        input_dim=max_tokens,
        output_dim=embed_dim,
        mask_zero=True,
        name="word_embedding"
    )(vectorized_seq)
    
    # 3. Spatial Dropout
    x = layers.SpatialDropout1D(0.25, name="spatial_dropout")(embedded)
    
    # 4. Bidirectional LSTM
    x = layers.Bidirectional(
        layers.LSTM(lstm_units, return_sequences=False, dropout=0.2),
        name="bidirectional_lstm"
    )(x)
    
    # 5. Dense Classification Head
    x = layers.Dense(64, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.35, name="dropout_regularization")(x)
    
    # 6. Output Sigmoid (Probabilitas Hoaks)
    outputs = layers.Dense(1, activation="sigmoid", name="hoax_probability")(x)
    
    model = keras.Model(inputs=raw_text_input, outputs=outputs, name="BiLSTM_Hoax_Detector_Debiased")
    return model

model = build_hoax_bilstm_model(text_vectorizer, max_tokens=MAX_TOKENS, embed_dim=128, lstm_units=64)
model.summary()""")

# ==================== CELL 9: Kompilasi & Pelatihan ====================
add_markdown("""## 8. Kompilasi & Pelatihan Model

- **Optimizer**: Adam (`lr = 0.001`).
- **Loss Function**: `binary_crossentropy`.
- **Callbacks**: `ModelCheckpoint` (simpan model terbaik ke `models/hoax_bilstm_model.keras`), `EarlyStopping` (patience=3), dan `ReduceLROnPlateau`.""")

add_code("""os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        keras.metrics.Precision(name='precision'),
        keras.metrics.Recall(name='recall')
    ]
)

checkpoint_path = "models/hoax_bilstm_model.keras"
callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor='val_loss',
        mode='min',
        save_best_only=True,
        verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
]

BATCH_SIZE = 64
EPOCHS = 8

train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(buffer_size=15000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

print("🚀 Memulai Pelatihan Model BiLSTM (Anti-Bias)...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)
print("✅ Pelatihan selesai!")""")

# ==================== CELL 10: Visualisasi Grafik Pelatihan ====================
add_markdown("""## 9. Visualisasi Grafik Riwayat Pelatihan (Loss & Accuracy)""")

add_code("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['accuracy'], label='Train Accuracy', marker='o')
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', marker='s')
axes[0].set_title('Akurasi Model per Epoch', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(history.history['loss'], label='Train Loss', marker='o', color='crimson')
axes[1].plot(history.history['val_loss'], label='Val Loss', marker='s', color='darkorange')
axes[1].set_title('Loss Model per Epoch', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Binary Cross-Entropy Loss')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("plots/training_history.png", dpi=300)
plt.show()""")

# ==================== CELL 11: Evaluasi pada Data Uji ====================
add_markdown("""## 10. Evaluasi pada Test Set (Metrik & Confusion Matrix)""")

add_code("""best_model = keras.models.load_model("models/hoax_bilstm_model.keras")

test_results = best_model.evaluate(test_ds, verbose=0)
for metric_name, value in zip(best_model.metrics_names, test_results):
    print(f"Test {metric_name.capitalize():<12}: {value:.4f}")

test_text_ds = tf.data.Dataset.from_tensor_slices(X_test).batch(BATCH_SIZE)
y_pred_probs = best_model.predict(test_text_ds, verbose=0).ravel()
y_pred = (y_pred_probs >= 0.50).astype(int)

target_names = ['Fakta / Valid (0)', 'Hoaks (1)']
print("\\n" + "="*60)
print("CLASSIFICATION REPORT PADA DATA UJI (TEST SET):")
print("="*60)
print(classification_report(y_test, y_pred, target_names=target_names, digits=4))

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names, ax=ax)
ax.set_title("Confusion Matrix - Test Set", fontsize=12, fontweight='bold')
ax.set_xlabel("Prediksi Model")
ax.set_ylabel("Label Aktual")
plt.tight_layout()
plt.savefig("plots/confusion_matrix.png", dpi=300)
plt.show()""")

# ==================== CELL 12: ROC-AUC ====================
add_markdown("""## 11. Kurva ROC & Area Under Curve (AUC)""")

add_code("""fpr, tpr, thresholds = roc_curve(y_test, y_pred_probs)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(fpr, tpr, color='darkblue', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
ax.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5, label='Random Guess')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate (1 - Specificity)')
ax.set_ylabel('True Positive Rate (Recall / Sensitivity)')
ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontweight='bold')
ax.legend(loc="lower right")
ax.grid(True)
plt.tight_layout()
plt.show()""")

# ==================== CELL 13: Adversarial Stress Test & Uji Inferensi Interaktif ====================
add_markdown("""## 12. Uji Coba Inferensi & Adversarial Stress Test (Anti-Bias)

Sel ini bersifat **mandiri (*self-contained*)** dan dapat langsung dijalankan kapan saja. 
Kita akan menguji **Uji Perturbasi Berpasangan** (*Paired Adversarial Test*) untuk membuktikan bahwa model kini menilai berdasarkan **substansi berita**, bukan karena kata *"Beredar video mengklaim..."*.""")

add_code("""import os
import numpy as np
import tensorflow as tf
from tensorflow import keras

# 1. Pastikan model termuat secara otomatis
MODEL_PATH = "models/hoax_bilstm_model.keras"
if 'best_model' not in globals() or best_model is None:
    if os.path.exists(MODEL_PATH):
        print(f"[*] Memuat model dari: {MODEL_PATH} ...")
        best_model = keras.models.load_model(MODEL_PATH)
        print("[+] Model berhasil dimuat dan siap digunakan!\\n")
    else:
        raise FileNotFoundError(f"File model {MODEL_PATH} tidak ditemukan.")

def predict_hoax_news(news_text: str):
    input_tensor = tf.constant([news_text])
    probability = float(best_model.predict(input_tensor, verbose=0)[0][0])
    
    is_hoax = probability >= 0.50
    confidence = (probability if is_hoax else 1.0 - probability) * 100.0
    
    return {
        "text": news_text,
        "label": "HOAKS" if is_hoax else "FAKTA / VALID",
        "is_hoax": is_hoax,
        "hoax_probability": round(probability, 4),
        "confidence_percentage": round(confidence, 2)
    }

# --- PAIRED ADVERSARIAL STRESS TEST ---
adversarial_pairs = [
    ("HOAKS DENGAN PREFIKS", "Beredar video di Facebook yang mengeklaim bahwa pemerintah membagikan bantuan saldo tunai 5 juta rupiah gratis melalui link pendaftaran berikut."),
    ("HOAKS TANPA PREFIKS (SUBSTANSI MURNI)", "Pemerintah membagikan bantuan saldo tunai 5 juta rupiah gratis melalui link pendaftaran berikut."),
    ("HOAKS DENGAN PREFIKS", "Beredar narasi di media sosial yang mengklaim Presiden menetapkan tanggal 30 September sebagai hari libur nasional."),
    ("HOAKS TANPA PREFIKS (SUBSTANSI MURNI)", "Presiden menetapkan tanggal 30 September sebagai hari libur nasional."),
    ("FAKTA TANPA PREFIKS", "Kementerian Kesehatan mengimbau masyarakat melengkapi dosis imunisasi polio anak sesuai jadwal di fasilitas kesehatan terdekat."),
    ("FAKTA DENGAN PREFIKS PANCINGAN", "Beredar video di media sosial yang mengklaim bahwa Kementerian Kesehatan mengimbau masyarakat melengkapi dosis imunisasi polio anak sesuai jadwal di fasilitas kesehatan terdekat."),
    ("FAKTA TANPA PREFIKS", "Menteri Sosial Saifullah menegaskan pembangunan Sekolah Rakyat dilakukan pada lahan yang posisinya berimpitan dengan wilayah DKI Jakarta."),
    ("FAKTA DENGAN PREFIKS PANCINGAN", "Beredar unggahan di Facebook dengan narasi bahwa Menteri Sosial Saifullah menegaskan pembangunan Sekolah Rakyat dilakukan pada lahan yang posisinya berimpitan dengan wilayah DKI Jakarta.")
]

print("="*80)
print("ADVERSARIAL STRESS TEST: PENGUJIAN KEKEBALAN TERHADAP PREFIKS")
print("="*80)

for kategori, text in adversarial_pairs:
    res = predict_hoax_news(text)
    badge = "🚨 HOAKS" if res['is_hoax'] else "✅ FAKTA"
    print(f"\\n[{kategori}]")
    print(f"Teks      : {res['text']}")
    print(f"Prediksi  : {badge} ({res['label']})")
    print(f"Keyakinan : {res['confidence_percentage']}% (Probabilitas Hoaks: {res['hoax_probability']})")

print("\\n" + "="*80)

# --- UJI COBA TEKS BERITA ANDA SENDIRI ---
teks_uji_anda = "Akun WhatsApp mengatasnamakan Kepala Dinas Pendidikan menawarkan bantuan dana hibah melalui tautan pendaftaran"
print("\\n[Uji Coba Teks Berita Kustom]")
hasil_kustom = predict_hoax_news(teks_uji_anda)
badge_kustom = "🚨 HOAKS" if hasil_kustom['is_hoax'] else "✅ FAKTA"
print(f"Teks      : {hasil_kustom['text']}")
print(f"Prediksi  : {badge_kustom} ({hasil_kustom['label']})")
print(f"Keyakinan : {hasil_kustom['confidence_percentage']}% (Probabilitas Hoaks: {hasil_kustom['hoax_probability']})")
print("="*80)""")

# ==================== CELL 14: Panduan Integrasi Web ====================
add_markdown("""## 13. Petunjuk Integrasi ke Web Dashboard

File model **`models/hoax_bilstm_model.keras`** telah dibangun ulang dengan mekanisme **Anti-Bias**, siap untuk diintegrasikan secara fleksibel oleh pengembang web!

Lihat file **`INTEGRATION_GUIDE.md`** untuk panduan dan template FastAPI / Flask siap pakai.""")

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11.18"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

output_path = "deteksi_hoaks_lstm.ipynb"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2, ensure_ascii=False)

print(f"[+] Notebook berhasil di-generate di {output_path} dengan {len(cells)} sel.")
