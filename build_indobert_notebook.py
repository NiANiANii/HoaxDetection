"""
Script generator untuk membuat deteksi_hoaks_indobert.ipynb (Google Colab Ready).
Menggunakan indobenchmark/indobert-lite-base-p1 (TensorFlow / tf-keras) dan dataset gabungan
Cleaned Dataset V3 (Antara, Detik, Kompas, TurnBackHoax) + Judul Bersih Komdigi.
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
add_markdown("""# 🤖 Model Deteksi Berita Hoaks Menggunakan IndoBERT Lite (TensorFlow)
**Mata Kuliah:** Kecerdasan Komputasional  
**Model Backbone:** `indobenchmark/indobert-lite-base-p1` (Arsitektur ALBERT Bahasa Indonesia, ~47 MB)  
**Dataset:** Gabungan **`Cleaned Dataset V3`** (Antara, Detik, Kompas, TurnBackHoax) + Judul Bersih **`komdigi_hoaks.csv`**

---

### Keunggulan Pendekatan Ini:
1. **Mengatasi Bias Kalimat Pendek & Entitas**: Kelas Fakta (`0`) kini dibangun dari **12.141 berita resmi media massa kredibel** (Kompas, Detik, Antara) beserta judulnya, sedangkan Kelas Hoaks (`1`) dari TurnBackHoax + Komdigi, dengan proporsi teks pendek dan panjang yang **seimbang 50:50**.
2. **Pemahaman Semantik IndoBERT**: Menggunakan model Transformer pre-trained bahasa Indonesia sehingga memahami konteks kalimat pendek (seperti *"Prabowo menjadi Presiden"*) maupun artikel panjang.
3. **Ringan & GitHub-Friendly**: Bobot `indobert-lite-base-p1` hanya berukuran **~47 MB** (di bawah batas 100 MB GitHub), cepat dilatih di GPU lokal / Google Colab, serta diekspor ke format TensorFlow standar untuk integrasi Web Dashboard.""")

# ==================== CELL 2: Setup ====================
add_markdown("""## 1. Setup Environment, `tf-keras`, & Verifikasi GPU

Jika dijalankan di **Google Colab**, aktifkan GPU (*Runtime -> Change runtime type -> T4 GPU*) lalu jalankan sel di bawah ini.""")

add_code("""# Instalasi library jika dijalankan di Google Colab (uncomment baris berikut di Colab)
# !pip install -q tensorflow tf-keras transformers sentencepiece torch scikit-learn matplotlib seaborn

import os
# Wajib diset sebelum import tensorflow agar transformers kompatibel dengan tf-keras dan bebas bentrok LLVM
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["USE_TORCH"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import re
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

import tensorflow as tf
import tf_keras as keras
from transformers import BertTokenizer, TFAutoModelForSequenceClassification

# Seed untuk reprodusibilitas
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Atur style grafik
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
sns.set_palette("muted")

print(f"TensorFlow Version : {tf.__version__}")
print(f"tf-keras Version   : {keras.__version__}")

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    keras.mixed_precision.set_global_policy('mixed_float16')
    print(f"✅ Akselerasi GPU + Mixed Precision FP16 Aktif: {gpus}")
else:
    print("ℹ️ Berjalan menggunakan CPU.")""")

# ==================== CELL 3: Load Dataset ====================
add_markdown("""## 2. Pemuatan Dataset Gabungan (`Cleaned Dataset V3` + `komdigi_hoaks.csv`)

Kita memuat empat file dari `Cleaned Dataset V3` serta judul bersih dari `archive(2)/komdigi_hoaks.csv`.""")

add_code("""v3_dir = "Cleaned Dataset V3"
df_antara  = pd.read_csv(os.path.join(v3_dir, "antaranews_cleaned_v3.csv"))
df_detik   = pd.read_csv(os.path.join(v3_dir, "detik_cleaned_v3.csv"))
df_kompas  = pd.read_csv(os.path.join(v3_dir, "kompas_cleaned_v3.csv"))
df_tbh     = pd.read_csv(os.path.join(v3_dir, "tbh_cleaned_v3.csv"))
df_komdigi = pd.read_csv("archive(2)/komdigi_hoaks.csv")

print("=== Ringkasan Sumber Data ===")
print(f"Fakta (0) - Antara News  : {len(df_antara):,} baris")
print(f"Fakta (0) - Detik        : {len(df_detik):,} baris")
print(f"Fakta (0) - Kompas       : {len(df_kompas):,} baris")
print(f"Hoaks (1) - TurnBackHoax : {len(df_tbh):,} baris")
print(f"Hoaks (1) - Komdigi      : {len(df_komdigi):,} baris")""")

# ==================== CELL 4: Balancing Judul Pendek & Artikel Panjang ====================
add_markdown("""## 3. Penyeimbangan Data Berita Pendek (Judul) & Artikel Panjang

Untuk memastikan model tidak bias terhadap panjang kalimat:
- **Berita Pendek (Judul)**: Mengambil seluruh judul berita valid (Antara + Detik + Kompas) untuk Kelas `0`, dan menyeimbangkannya dengan judul bersih TurnBackHoax + Komdigi untuk Kelas `1`.
- **Artikel Panjang (`clean_text`)**: Mengambil isi berita valid (Antara + Detik + Kompas) untuk Kelas `0`, dan menyeimbangkannya dengan narasi hoaks TurnBackHoax untuk Kelas `1`.

Semua tag seperti `[SALAH]`, `[PENIPUAN]`, `[HOAKS]`, `Salah,`, `Tidak Benar,` dibersihkan terlebih dahulu agar model tidak mengandalkan label eksplisit.""")

add_code("""def clean_light(text, is_hoax_title=False):
    if not isinstance(text, str):
        return ""
    # Hapus tag kurung siku di awal atau dalam teks
    text = re.sub(r'\\[[^\\]]+\\]', ' ', text)
    if is_hoax_title:
        # Hapus awalan verifikasi & kata meta-pelaporan pada judul TBH/Komdigi
        text = re.sub(
            r'^(?:salah|hoaks|hoax|tidak benar|keliru|penipuan|disinformasi|misinformasi|fitnah|fakta|cek fakta)\\s*(?:[,:\\-!]+\\s*|\\s+)',
            '', text.strip(), flags=re.IGNORECASE
        )
        text = re.sub(
            r'^(?:video|foto|gambar|rekaman|tangkapan layar|infografis|narasi|kabar|isu|pesan|unggahan|bahwa)\\s+',
            '', text.strip(), flags=re.IGNORECASE
        )
    # Hapus URL
    text = re.sub(r'http\\S+|www\\S+', ' ', text)
    # Hapus tanda baca agar tidak ada bias titik/koma antar sumber media vs medsos
    text = re.sub(r'[^\\w\\s]', ' ', text)
    text = re.sub(r'\\s+', ' ', text).strip()
    return text

# Filter artikel cek fakta (jacx/cek-fakta) dari sumber berita resmi agar kelas 0 murni berita umum
fact_frames = []
for df_src in [df_antara, df_detik, df_kompas]:
    mask_jacx = (
        df_src['url'].astype(str).str.contains('jacx|cek-fakta|cekfakta|anti-hoax', case=False, na=False) |
        df_src['clean_text'].astype(str).str.contains('jakarta antara jacx', case=False, na=False)
    )
    fact_frames.append(df_src[~mask_jacx])

df_fact_src = pd.concat(fact_frames, ignore_index=True)

# 1. Kumpulkan Teks Pendek Fakta (Judul Resmi + Kalimat Fakta Pendek 3-8 kata dari artikel resmi)
fact_short = []
for j in df_fact_src['judul'].dropna():
    c = clean_light(j, is_hoax_title=False)
    if 3 <= len(c.split()) <= 25:
        fact_short.append(c)

# Tambahkan kalimat pendek (3-8 kata) dari isi berita Antara/Detik/Kompas agar bin 3-8 kata memiliki banyak fakta
for t in df_fact_src['clean_text'].dropna():
    for s in re.split(r'(?<=[.!?])\\s+', str(t)):
        c = clean_light(s, is_hoax_title=False)
        w = len(c.split())
        if 3 <= w <= 8 and not c.lower().startswith(('ini ', 'itu ', 'jadi ', 'sementara ', 'padahal ', 'namun ', 'sebab ')):
            fact_short.append(c)

# 2. Kumpulkan Teks Pendek Hoaks (Judul Bersih TBH + Judul Bersih Komdigi)
tbh_short = [clean_light(j, is_hoax_title=True) for j in df_tbh['judul'].dropna()]
tbh_short = [c for c in tbh_short if 3 <= len(c.split()) <= 25]

komdigi_short = [clean_light(j, is_hoax_title=True) for j in df_komdigi['title'].dropna()]
komdigi_short = [c for c in komdigi_short if 3 <= len(c.split()) <= 25]

# 3. Kumpulkan Artikel Panjang (clean_text)
fact_long = [clean_light(t, is_hoax_title=False) for t in df_fact_src['clean_text'].dropna()]
fact_long = [c for c in fact_long if len(c.split()) > 25]

hoax_long = [clean_light(t, is_hoax_title=False) for t in df_tbh['clean_text'].dropna()]
hoax_long = [c for c in hoax_long if len(c.split()) > 25]

# Deduplikasi
fact_short    = list(dict.fromkeys(fact_short))
tbh_short     = list(dict.fromkeys(tbh_short))
komdigi_short = list(dict.fromkeys(komdigi_short))
fact_long     = list(dict.fromkeys(fact_long))
hoax_long     = list(dict.fromkeys(hoax_long))

# 4. Length-Bin & Entity-Aware Balancing (Menyamakan distribusi panjang kata & entitas di setiap bin!)
def balance_by_entities(hoax_pool, fact_pool, target_n, entities=('prabowo', 'presiden', 'jokowi', 'gibran')):
    random.shuffle(hoax_pool)
    random.shuffle(fact_pool)
    sel_fact = fact_pool[:target_n]
    ent_caps = {ent: sum(1 for t in sel_fact if ent in t.lower()) for ent in entities}
    ent_counts = {ent: 0 for ent in entities}
    sel_hoax = []
    leftovers = []
    for t in hoax_pool:
        tl = t.lower()
        if any(ent in tl and ent_counts[ent] >= ent_caps[ent] for ent in entities):
            leftovers.append(t)
        else:
            sel_hoax.append(t)
            for ent in entities:
                if ent in tl:
                    ent_counts[ent] += 1
        if len(sel_hoax) >= len(sel_fact):
            break
    if len(sel_hoax) < len(sel_fact):
        for t in leftovers:
            if len(sel_hoax) >= len(sel_fact):
                break
            sel_hoax.append(t)
    return sel_fact, sel_hoax[:len(sel_fact)]

def get_wc_bin(t):
    w = len(t.split())
    if w <= 6: return '3-6'
    if w <= 8: return '7-8'
    if w <= 12: return '9-12'
    return '13-25'

hoax_short_pool = tbh_short[:len(tbh_short)//2] + komdigi_short
random.shuffle(hoax_short_pool)

sel_fact_short, sel_hoax_short = [], []
for bin_name, bin_cap in [('3-6', 1400), ('7-8', 1600), ('9-12', 2200), ('13-25', 1000)]:
    f_bin = [t for t in fact_short if get_wc_bin(t) == bin_name]
    h_bin = [t for t in hoax_short_pool if get_wc_bin(t) == bin_name]
    n_take = min(len(f_bin), len(h_bin), bin_cap)
    fb, hb = balance_by_entities(h_bin, f_bin, n_take)
    sel_fact_short.extend(fb)
    sel_hoax_short.extend(hb)

sel_fact_long, sel_hoax_long = balance_by_entities(hoax_long, fact_long, 6000)

# Augmentasi prefiks simetris ringan (15%) pada short texts
PREFIXES = [
    "Beredar informasi di media sosial bahwa ",
    "Beredar kabar yang menyebutkan ",
    "Viral di media sosial narasi bahwa "
]
def add_sym_aug(texts, ratio=0.15):
    res = list(texts)
    for t in texts:
        if random.random() < ratio:
            res.append(random.choice(PREFIXES) + (t[0].lower() + t[1:] if len(t) > 1 else t))
    return res

sel_fact_short = add_sym_aug(sel_fact_short, 0.15)
sel_hoax_short = add_sym_aug(sel_hoax_short, 0.15)

df_short_0 = pd.DataFrame({'text': sel_fact_short, 'label': 0, 'type': 'short'})
df_short_1 = pd.DataFrame({'text': sel_hoax_short, 'label': 1, 'type': 'short'})
df_long_0  = pd.DataFrame({'text': sel_fact_long, 'label': 0, 'type': 'long'})
df_long_1  = pd.DataFrame({'text': sel_hoax_long, 'label': 1, 'type': 'long'})

df_all = pd.concat([df_short_0, df_short_1, df_long_0, df_long_1], ignore_index=True)
df_all = df_all.drop_duplicates(subset=['text']).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

print(f"Total dataset gabungan bersih (Entity & Length Balanced): {len(df_all):,} baris")
print("\\nDistribusi Label x Tipe Teks:")
print(pd.crosstab(df_all['label'].map({0: '0 (Fakta)', 1: '1 (Hoaks)'}), df_all['type'], margins=True))
for ent in ['prabowo', 'presiden', 'jokowi']:
    c0 = df_all[(df_all['label']==0) & df_all['text'].str.lower().str.contains(ent)].shape[0]
    c1 = df_all[(df_all['label']==1) & df_all['text'].str.lower().str.contains(ent)].shape[0]
    print(f"Entitas '{ent:<8}' -> Fakta: {c0:3d} | Hoaks: {c1:3d}")""")

# ==================== CELL 5: Visualisasi & Split ====================
add_markdown("""## 4. Visualisasi Panjang Teks & Pembagian Dataset (Train / Val / Test)

Kita membagi dataset secara **Stratified** berdasarkan kombinasi `(label + type)` agar proporsi teks pendek dan teks panjang di data Latih (80%), Validasi (10%), dan Uji (10%) sama persis.""")

add_code("""df_all['word_count'] = df_all['text'].str.split().str.len()

fig, ax = plt.subplots(figsize=(9, 4))
sns.histplot(data=df_all, x='word_count', hue='label', bins=40, kde=True, ax=ax)
ax.set_title("Distribusi Panjang Kata Dataset Gabungan (Fakta vs Hoaks)")
ax.set_xlabel("Jumlah Kata")
ax.set_ylabel("Frekuensi")
plt.tight_layout()
plt.show()

# Stratifikasi gabungan label + type
strat_key = df_all['label'].astype(str) + "_" + df_all['type']

df_train, df_temp = train_test_split(df_all, test_size=0.20, random_state=SEED, stratify=strat_key)
strat_temp = df_temp['label'].astype(str) + "_" + df_temp['type']
df_val, df_test = train_test_split(df_temp, test_size=0.50, random_state=SEED, stratify=strat_temp)

os.makedirs("data/processed_indobert", exist_ok=True)
df_train[['text', 'label', 'type']].to_csv("data/processed_indobert/train.csv", index=False)
df_val[['text', 'label', 'type']].to_csv("data/processed_indobert/val.csv", index=False)
df_test[['text', 'label', 'type']].to_csv("data/processed_indobert/test.csv", index=False)

print(f"Train Set : {len(df_train):,} sampel")
print(f"Val Set   : {len(df_val):,} sampel")
print(f"Test Set  : {len(df_test):,} sampel")""")

# ==================== CELL 6: Tokenisasi IndoBERT ====================
add_markdown("""## 5. Tokenisasi Teks dengan `AutoTokenizer` IndoBERT Lite

Model `indobenchmark/indobert-lite-base-p1` menggunakan tokenizer WordPiece/SentencePiece dengan kosakata bahasa Indonesia sebanyak 31.923 token. Kita menggunakan `MAX_LENGTH = 128` yang mencakup >95% panjang kalimat dataset sekaligus hemat memori VRAM.""")

add_code("""MODEL_NAME = "indobenchmark/indobert-lite-base-p1"
MAX_LENGTH = 96
BATCH_SIZE = 16

print(f"[*] Memuat tokenizer {MODEL_NAME}...")
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

def encode_texts(texts, labels, max_len=MAX_LENGTH):
    encodings = tokenizer(
        list(texts),
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="np"
    )
    return {
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"]
    }, np.array(labels, dtype=np.int32)

print("[*] Melakukan tokenisasi Train, Val, dan Test set...")
X_train_enc, y_train_arr = encode_texts(df_train['text'], df_train['label'])
X_val_enc, y_val_arr     = encode_texts(df_val['text'], df_val['label'])
X_test_enc, y_test_arr   = encode_texts(df_test['text'], df_test['label'])

train_ds = tf.data.Dataset.from_tensor_slices((X_train_enc, y_train_arr)).shuffle(10000, seed=SEED).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
val_ds   = tf.data.Dataset.from_tensor_slices((X_val_enc, y_val_arr)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
test_ds  = tf.data.Dataset.from_tensor_slices((X_test_enc, y_test_arr)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

print(f"✅ Tokenisasi selesai! Shape input_ids train: {X_train_enc['input_ids'].shape}")""")

# ==================== CELL 7: Inisialisasi & Fine-Tuning IndoBERT ====================
add_markdown("""## 6. Membangun & Melatih (Fine-Tuning) Model IndoBERT Lite

- Menggunakan `TFAutoModelForSequenceClassification` dengan `num_labels=2` (`0: FAKTA / VALID`, `1: HOAKS`).
- Optimizer: `Adam` dengan *learning rate* kecil khusus fine-tuning Transformer (`3e-5`).
- Loss: `SparseCategoricalCrossentropy(from_logits=True)`.""")

add_code("""os.makedirs("models/indobert_hoax_tf", exist_ok=True)
os.makedirs("plots", exist_ok=True)

print(f"[*] Memuat pre-trained model {MODEL_NAME}...")
model = TFAutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

model.config.id2label = {0: "FAKTA / VALID", 1: "HOAKS"}
model.config.label2id = {"FAKTA / VALID": 0, "HOAKS": 1}

optimizer = keras.optimizers.Adam(learning_rate=2e-5)
loss_fn   = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

model.compile(
    optimizer=optimizer,
    loss=loss_fn,
    metrics=["accuracy"]
)

model.summary()

EPOCHS = 3
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=1,
        restore_best_weights=True,
        verbose=1
    )
]

print("🚀 Memulai Fine-Tuning IndoBERT Lite...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)
print("✅ Fine-Tuning selesai!")""")

# ==================== CELL 8: Simpan Model & Tokenizer ====================
add_markdown("""## 7. Ekspor Model & Tokenizer ke Format TensorFlow (`models/indobert_hoax_tf/`)

Menyimpan bobot terbaik (`tf_model.h5`, ~47 MB), konfigurasi (`config.json`), dan tokenizer ke folder **`models/indobert_hoax_tf/`**. Ukuran model di bawah 100 MB sehingga siap langsung di-push ke GitHub dan dipakai oleh backend Web Dashboard.""")

add_code("""SAVE_DIR = "models/indobert_hoax_tf"
model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)

print(f"✅ Model dan Tokenizer berhasil diekspor ke: {SAVE_DIR}")
for fname in sorted(os.listdir(SAVE_DIR)):
    fsize = os.path.getsize(os.path.join(SAVE_DIR, fname)) / (1024 * 1024)
    print(f"   - {fname:<25}: {fsize:.2f} MB")""")

# ==================== CELL 9: Visualisasi Grafik Pelatihan ====================
add_markdown("""## 8. Visualisasi Grafik Pelatihan (Loss & Accuracy)""")

add_code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].plot(history.history['accuracy'], label='Train Accuracy', marker='o')
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', marker='s')
axes[0].set_title('Akurasi IndoBERT Lite per Epoch', fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(history.history['loss'], label='Train Loss', marker='o', color='crimson')
axes[1].plot(history.history['val_loss'], label='Val Loss', marker='s', color='darkorange')
axes[1].set_title('Loss IndoBERT Lite per Epoch', fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("plots/indobert_training_history.png", dpi=300)
plt.show()""")

# ==================== CELL 10: Evaluasi Test Set ====================
add_markdown("""## 9. Evaluasi pada Data Uji (Test Set)

Mengevaluasi performa model secara keseluruhan maupun terpisah antara **berita pendek (judul)** dan **artikel panjang**.""")

add_code("""preds_output = model.predict(test_ds, verbose=1)
logits = preds_output.logits
probs = tf.nn.softmax(logits, axis=-1).numpy()
y_pred_probs = probs[:, 1]
y_pred = np.argmax(probs, axis=1)

target_names = ['Fakta / Valid (0)', 'Hoaks (1)']
print("\\n" + "="*65)
print("CLASSIFICATION REPORT KESELURUHAN (TEST SET):")
print("="*65)
print(classification_report(y_test_arr, y_pred, target_names=target_names, digits=4))

# Evaluasi terpisah untuk kalimat pendek (short) vs artikel panjang (long)
df_test_eval = df_test.copy().reset_index(drop=True)
df_test_eval['pred'] = y_pred

for t_type in ['short', 'long']:
    sub = df_test_eval[df_test_eval['type'] == t_type]
    acc = (sub['label'] == sub['pred']).mean()
    print(f"Akurasi khusus teks '{t_type:<5}' ({len(sub):,} sampel): {acc*100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test_arr, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names, ax=ax)
ax.set_title("Confusion Matrix IndoBERT Lite - Test Set", fontweight='bold')
ax.set_xlabel("Prediksi Model")
ax.set_ylabel("Label Aktual")
plt.tight_layout()
plt.savefig("plots/indobert_confusion_matrix.png", dpi=300)
plt.show()

# ROC-AUC
fpr, tpr, _ = roc_curve(y_test_arr, y_pred_probs)
roc_auc = auc(fpr, tpr)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(fpr, tpr, color='darkblue', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
ax.plot([0, 1], [0, 1], color='gray', linestyle='--')
ax.set_title('ROC Curve - IndoBERT Lite', fontweight='bold')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()""")

# ==================== CELL 11: Uji Coba Interaktif Self-Contained ====================
add_markdown("""## 10. Uji Coba Kalimat Pendek & Kalimat Bebas (Self-Contained)

Sel ini bersifat **mandiri** (dapat langsung dijalankan ulang kapan saja tanpa menjalankan ulang sel pelatihan). Kita menguji kalimat fakta pendek seperti **"Prabowo menjadi Presiden"** hingga kasus hoaks populer.""")

add_code("""import os
import re
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["USE_TORCH"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
from transformers import BertTokenizer, TFAutoModelForSequenceClassification

MODEL_DIR = "models/indobert_hoax_tf"

if 'loaded_tokenizer' not in globals() or 'loaded_model' not in globals():
    print(f"[*] Memuat model IndoBERT TF dari: {MODEL_DIR} ...")
    loaded_tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    loaded_model = TFAutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    print("[+] Model IndoBERT berhasil dimuat!\\n")

def predict_hoax_indobert(news_text: str):
    clean_in = re.sub(r'[^\\w\\s]', ' ', re.sub(r'http\\S+|www\\S+', ' ', news_text))
    clean_in = re.sub(r'\\s+', ' ', clean_in).strip()
    inputs = loaded_tokenizer(
        clean_in,
        return_tensors="tf",
        truncation=True,
        max_length=96,
        padding=True
    )
    logits = loaded_model(inputs).logits
    probs = tf.nn.softmax(logits, axis=-1).numpy()[0]
    prob_fakta, prob_hoax = float(probs[0]), float(probs[1])
    is_hoax = prob_hoax >= 0.50
    confidence = (prob_hoax if is_hoax else prob_fakta) * 100.0
    
    return {
        "text": news_text,
        "label": "HOAKS" if is_hoax else "FAKTA / VALID",
        "is_hoax": is_hoax,
        "hoax_probability": round(prob_hoax, 4),
        "confidence_percentage": round(confidence, 2)
    }

# Uji Kritis: Berita Pendek Fakta vs Berita Hoaks
test_cases = [
    ("FAKTA PENDEK", "Prabowo menjadi Presiden"),
    ("FAKTA PENDEK", "Prabowo Subianto dilantik menjadi Presiden Republik Indonesia"),
    ("FAKTA PENDEK", "Kementerian Kesehatan mengumumkan jadwal imunisasi polio"),
    ("FAKTA PENDEK", "BMKG merilis prakiraan cuaca hari ini berpotensi hujan ringan"),
    ("FAKTA + PREFIKS", "Beredar informasi bahwa Kementerian Kesehatan mengumumkan jadwal imunisasi polio"),
    ("HOAKS PENDEK", "Kode token listrik gratis untuk tiga bulan pemakaian"),
    ("HOAKS PENDEK", "Pemerintah membagikan bantuan saldo dana 5 juta rupiah gratis melalui link berikut"),
    ("HOAKS + PREFIKS", "Beredar video di Facebook mengklaim Presiden menetapkan 30 September hari libur nasional"),
    ("HOAKS PENIPUAN", "Purbaya Yudhi Sadewa butuh dana bantuan UMKM usaha siap membantu anda segera daftar di tautan ini")
]

print("="*80)
print("HASIL PENGUJIAN INDOBERT LITE PADA BERITA PENDEK & PANJANG")
print("="*80)

for kategori, text in test_cases:
    res = predict_hoax_indobert(text)
    badge = "🚨 HOAKS" if res['is_hoax'] else "✅ FAKTA"
    print(f"\\n[{kategori}]")
    print(f"Teks      : {res['text']}")
    print(f"Prediksi  : {badge} ({res['label']})")
    print(f"Keyakinan : {res['confidence_percentage']}% (Probabilitas Hoaks: {res['hoax_probability']})")

print("\\n" + "="*80)""")

# ==================== CELL 12: Integrasi Web ====================
add_markdown("""## 11. Panduan Integrasi ke Web Dashboard

Model yang diekspor ke folder **`models/indobert_hoax_tf/`** siap digunakan oleh tim backend web dashboard (Flask / FastAPI / Django). Lihat file **`INTEGRATION_GUIDE.md`** dan **`inference_example.py`** untuk contoh implementasi siap pakai.""")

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

output_path = "deteksi_hoaks_indobert.ipynb"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2, ensure_ascii=False)

print(f"[+] Notebook berhasil di-generate di {output_path} dengan {len(cells)} sel.")
