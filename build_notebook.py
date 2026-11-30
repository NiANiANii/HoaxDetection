"""
Script generator untuk membuat deteksi_hoaks_lstm.ipynb (Google Colab & Lokal Ready).
Menggunakan arsitektur Bidirectional LSTM dengan parameter optimal dan dataset gabungan
yang diperkaya:
1. Cleaned Dataset V3 (Antara News, Detik, Kompas -> Fakta; TurnBackHoax -> Hoaks)
2. Arsip Komdigi (archive(2)/komdigi_hoaks.csv -> Fakta Murni & Klaim Hoaks Bersih)
Dilengkapi Length-Bin & Entity-Aware Balancing serta Augmentasi Prefiks Simetris.
"""

import json

cells = []
cell_counter = 0


def add_markdown(source: str) -> None:
    global cell_counter
    cell_counter += 1
    cells.append(
        {
            "cell_type": "markdown",
            "id": f"cell_md_{cell_counter}",
            "metadata": {},
            "source": [line + "\n" for line in source.strip().split("\n")],
        }
    )


def add_code(source: str) -> None:
    global cell_counter
    cell_counter += 1
    cells.append(
        {
            "cell_type": "code",
            "id": f"cell_code_{cell_counter}",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.strip().split("\n")],
        }
    )


# ==================== CELL 1: Header ====================
add_markdown(
    """# 🛡️ Sistem Deteksi Berita Hoaks Bahasa Indonesia — Bidirectional LSTM (Enriched Dataset & Anti-Bias)
**Mata Kuliah:** Kecerdasan Komputasional  
**Arsitektur:** End-to-End `TextVectorization` + `Embedding(128, L2)` + `SpatialDropout1D(0.35)` + `Bidirectional(LSTM(64))` + Regularized Classification Head  
**Dataset Gabungan Diperkaya:**
- **Kelas Fakta (`0`)**: Berita media massa resmi **`Cleaned Dataset V3`** (Antara News, Detik, Kompas — judul, kalimat pendek, dan artikel penuh) **+** Pernyataan klarifikasi fakta murni dari **`archive(2)/komdigi_hoaks.csv`** (`excerpt` & bagian setelah *"Faktanya"*).
- **Kelas Hoaks (`1`)**: Narasi & judul bersih **`TurnBackHoax`** (`tbh_cleaned_v3.csv`) **+** Judul & inti klaim bersih dari **`archive(2)/komdigi_hoaks.csv`**.

---

### Keunggulan Pipeline Ini:
1. **Bebas Kebocoran Data (*Article-Level Split*)**: Pembagian Train/Val/Test (80%/10%/10%) dilakukan berdasarkan `source_id` artikel sebelum penyeimbangan dan augmentasi.
2. **Anti Length-Bias & Entity-Bias**: Menyeimbangkan distribusi panjang kata di 6 rentang (`3-6`, `7-10`, `11-15`, `16-25`, `26-40`, `41+` kata) serta menyamakan proporsi entitas penting (`prabowo`, `presiden`, `jokowi`, `gibran`, `kemenkes`, `bansos`) pada kedua kelas.
3. **Kekebalan Prefiks (*Prefix Invariance*)**: Menerapkan augmentasi prefiks pelaporan secara simetris (20% Fakta, 20% Hoaks) dan membersihkan tanda baca/tag kurung siku.
4. **Siap Integrasi Dashboard**: Mengekspor model ke `models/hoax_bilstm_model.keras` beserta metrik lengkap `models/model_metrics.json` untuk dashboard **VeriFakta Analytics**."""
)

# ==================== CELL 2: Setup ====================
add_markdown(
    """## 1. Setup Lingkungan & Deteksi Akselerasi GPU

Jika dijalankan di **Google Colab**, aktifkan GPU (*Runtime -> Change runtime type -> T4 GPU*) lalu jalankan sel ini."""
)

add_code(
    """# Uncomment baris di bawah jika menjalankan di Google Colab dan perlu instalasi tambahan
# !pip install -q tensorflow scikit-learn matplotlib seaborn pandas numpy

import json
import os
import random
import re
import time
import warnings
from datetime import datetime, timezone

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", message=".*does not support masking.*")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tensorflow import keras
from tensorflow.keras import layers

# Seed untuk reprodusibilitas
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
sns.set_palette("muted")

print(f"TensorFlow Version : {tf.__version__}")
print(f"Keras Version      : {keras.__version__}")

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"✅ GPU Aktif (CuDNN Accelerated BiLSTM): {gpus}")
else:
    print("ℹ️ Berjalan menggunakan CPU.")"""
)

# ==================== CELL 3: Load Dataset ====================
add_markdown(
    """## 2. Pemuatan Dataset Diperkaya (`Cleaned Dataset V3` + `komdigi_hoaks.csv`)

Kita memuat seluruh sumber data berita valid, hoaks media sosial, serta arsip klarifikasi Komdigi."""
)

add_code(
    """v3_dir = "Cleaned Dataset V3"
df_antara  = pd.read_csv(os.path.join(v3_dir, "antaranews_cleaned_v3.csv"))
df_detik   = pd.read_csv(os.path.join(v3_dir, "detik_cleaned_v3.csv"))
df_kompas  = pd.read_csv(os.path.join(v3_dir, "kompas_cleaned_v3.csv"))
df_tbh     = pd.read_csv(os.path.join(v3_dir, "tbh_cleaned_v3.csv"))
df_komdigi = pd.read_csv("archive(2)/komdigi_hoaks.csv")

print("=== Ringkasan Dataset Sumber ===")
print(f"Fakta (0) - Antara News  : {len(df_antara):,} baris")
print(f"Fakta (0) - Detik        : {len(df_detik):,} baris")
print(f"Fakta (0) - Kompas       : {len(df_kompas):,} baris")
print(f"Hoaks (1) - TurnBackHoax : {len(df_tbh):,} baris")
print(f"Arsip Komdigi (0 & 1)    : {len(df_komdigi):,} baris")"""
)

# ==================== CELL 4: Ekstraksi & Pembersihan ====================
add_markdown(
    """## 3. Ekstraksi Inti Klaim, Fakta Komdigi, & Pembersihan Teks Anti-Bias

Langkah-langkah ekstraksi dari setiap sumber:
1. **Antara, Detik, Kompas (Fakta - Label `0`)**: Menyaring artikel cek-fakta/JACX agar murni berita umum, lalu mengekstrak judul resmi, kalimat pendek faktual (3–10 kata), dan artikel utuh.
2. **Komdigi Fakta (Label `0`)**: Mengekstrak kolom `excerpt` serta kalimat klarifikasi setelah penanda *"Faktanya"* / *"Hasil penelusuran"*, sambil menyaring frasa meta-debunking (*"klaim tersebut tidak benar"*, *"adalah hoaks"*, dll.).
3. **TurnBackHoax & Komdigi Hoaks (Label `1`)**: Membersihkan tag `[SALAH]`, `[HOAKS]`, `[PENIPUAN]`, awalan pelaporan (*"Beredar video..."*), serta mengambil inti klaim sebelum *"Faktanya"*."""
)

add_code(
    """REPORTING_PREFIX_REGEX = re.compile(
    r"^(?:kategori\\s*[:\\-]?\\s*(?:disinformasi|hoaks|misinformasi)\\s*)?"
    r"(?:penjelasan\\s*[:\\-]?\\s*)?"
    r"(?:telah\\s+)?(?:beredar|muncul|tersebar|viral|ditemukan|beredarnya).*?"
    r"(?:(?:yang\\s+)?(?:mengeklaim|mengklaim|menyatakan|menyebutkan|menarasikan|"
    r"memperlihatkan|mengabarkan|menginformasikan|mengatasnamakan|"
    r"berisi\\s+narasi|dengan\\s+narasi|bernarasikan)|isu\\s+bahwa|bahwa)\\s*"
    r"(?:bahwa|adanya|:\\s*“|:\\s*\\\"|:\\s*)?\\s*",
    re.IGNORECASE | re.DOTALL,
)

DEBUNKING_KEYWORDS = (
    "klaim tersebut", "klaim ini", "adalah hoaks", "merupakan hoaks",
    "adalah tidak benar", "tidak benar", "turnbackhoax", "cek fakta",
    "mafindo", "dilansir dari", "dikutip dari", "tim pemeriksa",
    "informasi tersebut palsu", "kabar tersebut hoaks", "kabar bohong",
    "disinformasi", "misinformasi", "klarifikasi tersebut",
    "tidak terbukti benar", "hasil rekayasa", "hasil suntingan",
    "hasil editan", "proses editing", "penyuntingan", "karangan fiktif",
    "fiktif belaka", "manipulasi", "tangkapan layar tersebut",
    "unggahan tersebut", "video tersebut", "foto tersebut",
    "narasi tersebut", "postingan tersebut", "link counter",
    "adalah palsu", "hoaks", "keliru", "palsu",
)

_ABBREV_PATTERN = re.compile(
    r"\\b(Dr|Drs|Dra|Prof|Ir|H|Hj|Mohd|Muh|Mhd|No|Jl|Ds|Kec|Kab|Prov|"
    r"dkk|dll|dsb|dst|yth|Tbk|PT|CV|UD|RSUD|KPK|RI|S\\.H|M\\.H|M\\.Si|S\\.Pd|M\\.Pd)\\.",
    re.IGNORECASE,
)

_FACT_SPLIT_REGEX = re.compile(
    r"\\b(?:faktanya|fakanya|setelah ditelusuri|hasil penelusuran|berdasarkan penelusuran)\\b",
    re.IGNORECASE,
)


def split_sentences_id(text: str) -> list:
    if not isinstance(text, str) or not text.strip():
        return []
    placeholder = "<DOT>"
    protected = _ABBREV_PATTERN.sub(lambda m: m.group(0)[:-1] + placeholder, text)
    protected = re.sub(r"\\b([A-Z])\\.", rf"\\1{placeholder}", protected)
    protected = re.sub(r"(\\d)\\.(\\d)", rf"\\1{placeholder}\\2", protected)
    parts = re.split(r"(?<=[.!?])\\s+", protected)
    return [p.replace(placeholder, ".").strip().lstrip(",. ") for p in parts if p.strip()]


def clean_text(text: str, is_hoax_title: bool = False) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = re.sub(r"\\[[^\\]]+\\]", " ", text)
    if is_hoax_title:
        text = re.sub(
            r"^(?:salah|hoaks|hoax|tidak benar|keliru|penipuan|disinformasi|misinformasi|fitnah|fakta|cek fakta)\\s*(?:[,:\\-!]+\\s*|\\s+)",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"^(?:video|foto|gambar|rekaman|tangkapan layar|infografis|narasi|kabar|isu|pesan|unggahan|bahwa)\\s+",
            "",
            text.strip(),
            flags=re.IGNORECASE,
        )
    text = text.lower()
    text = re.sub(r"http\\S+|www\\S+|https\\S+", " ", text)
    text = re.sub(r"@\\w+", " ", text)
    # Hapus boilerplate nama media portal berita agar tidak menjadi shortcut fitur
    text = re.sub(r"\\b(?:antaranews|antara\\s+news|jakarta\\s+antara|kompas\\s*com|detikcom|detiknews)\\b", " ", text)
    text = re.sub(r"\\+?\\d[\\d\\-\\s]{7,}\\d", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\\s]", " ", text)
    return re.sub(r"\\s+", " ", text).strip()


def extract_pure_claim(body_text: str):
    if not isinstance(body_text, str):
        return None
    parts = _FACT_SPLIT_REGEX.split(body_text)
    if len(parts) < 2:
        return None
    raw_claim = parts[0].strip()
    pure_claim = REPORTING_PREFIX_REGEX.sub("", raw_claim).strip()
    pure_claim = re.sub(
        r"^(?:yang\\s+)?(?:mengeklaim|mengklaim|menyatakan|menyebutkan|bahwa)\\s+",
        "",
        pure_claim,
        flags=re.IGNORECASE,
    ).strip("“”\\\"' ")
    if len(pure_claim.split()) >= 5:
        return pure_claim
    return None


def extract_pure_facts(body_text: str, excerpt_text=None) -> list:
    collected = []
    if isinstance(excerpt_text, str):
        ex = excerpt_text.strip()
        if len(ex.split()) >= 4 and not any(kw in ex.lower() for kw in DEBUNKING_KEYWORDS):
            collected.append(ex)

    if isinstance(body_text, str):
        parts = _FACT_SPLIT_REGEX.split(body_text)
        if len(parts) >= 2:
            raw_fact = re.sub(r"link counter.*", "", parts[1], flags=re.IGNORECASE | re.DOTALL).strip()
            kept_sents = []
            for sent in split_sentences_id(raw_fact):
                low = sent.lower()
                if any(kw in low for kw in DEBUNKING_KEYWORDS):
                    continue
                if len(sent.split()) >= 4:
                    kept_sents.append(sent)
                    collected.append(sent)
            if len(kept_sents) >= 2:
                joined = " ".join(kept_sents)
                if len(joined.split()) >= 26:
                    collected.append(joined)
    return collected


# Kumpulkan kandidat dengan source_id untuk menjamin pembagian split bebas kebocoran
rows = []

# 1. Sumber Fakta Resmi V3 (Antara, Detik, Kompas)
for src_name, df_src in [("antara", df_antara), ("detik", df_detik), ("kompas", df_kompas)]:
    mask_jacx = (
        df_src["url"].astype(str).str.contains("jacx|cek-fakta|cekfakta|anti-hoax", case=False, na=False)
        | df_src["clean_text"].astype(str).str.contains("jakarta antara jacx", case=False, na=False)
    )
    for idx, r in df_src[~mask_jacx].iterrows():
        sid = f"{src_name}_{idx}"
        j_clean = clean_text(r.get("judul"), is_hoax_title=False)
        if 3 <= len(j_clean.split()) <= 25:
            rows.append((sid, src_name, j_clean, 0))

        ct_raw = str(r.get("clean_text", ""))
        for sent in split_sentences_id(ct_raw):
            cs = clean_text(sent, is_hoax_title=False)
            w = len(cs.split())
            if 3 <= w <= 10 and not cs.startswith(("ini ", "itu ", "jadi ", "sementara ", "padahal ", "namun ", "sebab ")):
                rows.append((sid, src_name, cs, 0))

        ct_clean = clean_text(ct_raw, is_hoax_title=False)
        if len(ct_clean.split()) >= 16:
            rows.append((sid, src_name, ct_clean, 0))

# 2. Sumber Hoaks V3 (TurnBackHoax)
for idx, r in df_tbh.iterrows():
    sid = f"tbh_{idx}"
    j_clean = clean_text(r.get("judul"), is_hoax_title=True)
    if 3 <= len(j_clean.split()) <= 25:
        rows.append((sid, "tbh", j_clean, 1))
    ct_clean = clean_text(r.get("clean_text"), is_hoax_title=False)
    if len(ct_clean.split()) >= 11:
        rows.append((sid, "tbh", ct_clean, 1))

# 3. Sumber Arsip Komdigi (Hoaks & Klarifikasi Fakta Murni)
for idx, r in df_komdigi.iterrows():
    sid = f"komdigi_{idx}"
    j_clean = clean_text(r.get("title"), is_hoax_title=True)
    if 3 <= len(j_clean.split()) <= 25:
        rows.append((sid, "komdigi_hoax", j_clean, 1))

    claim = extract_pure_claim(r.get("body_text"))
    if claim:
        c_clean = clean_text(claim, is_hoax_title=False)
        if len(c_clean.split()) >= 5:
            rows.append((sid, "komdigi_hoax", c_clean, 1))

    for fact in extract_pure_facts(r.get("body_text"), r.get("excerpt")):
        f_clean = clean_text(fact, is_hoax_title=False)
        if len(f_clean.split()) >= 3:
            rows.append((sid, "komdigi_fact", f_clean, 0))

rdf = pd.DataFrame(rows, columns=["source_id", "origin", "text", "label"]).drop_duplicates(subset=["text"]).reset_index(drop=True)
rdf["wc"] = rdf["text"].str.split().str.len()

print(f"Total kandidat unik terkumpul: {len(rdf):,} baris")
print("\\nRincian asal sumber data:")
print(rdf.groupby(["label", "origin"]).size().rename("jumlah"))"""
)

# ==================== CELL 5: Leak-Free Split, Length & Entity Balancing ====================
add_markdown(
    """## 4. Penyeimbangan Length-Bin, Entity-Aware Balancing, & Augmentasi Simetris

Agar model tidak memiliki bias panjang kata maupun bias tokoh politik:
1. **Article-Level Split (80/10/10)** berdasarkan `source_id` terlebih dahulu agar **0% kebocoran teks** antara data latih, validasi, dan uji.
2. **Fine-Grained Length-Bin Balancing**: Menyamakan jumlah Fakta dan Hoaks pada 6 rentang kata (`3-6`, `7-10`, `11-15`, `16-25`, `26-40`, `41+`).
3. **Entity-Aware Balancing**: Dalam setiap rentang panjang, proporsi kata entitas sensitif (`prabowo`, `presiden`, `jokowi`, `gibran`, `kemenkes`, `bansos`) pada kelas yang lebih besar dibatasi agar seimbang dengan kelas pembandingnya.
4. **Augmentasi Prefiks Simetris (20%)**: Menambahkan awalan pelaporan (*"beredar informasi bahwa..."*, dll.) ke 20% Fakta dan 20% Hoaks pada data Train & Val."""
)

add_code(
    """FINE_BINS = [0, 6, 10, 15, 25, 40, 100000]
FINE_LABELS = ["3-6", "7-10", "11-15", "16-25", "26-40", "41+"]
rdf["fine_bin"] = pd.cut(rdf["wc"], bins=FINE_BINS, labels=FINE_LABELS)

SENSITIVE_ENTITIES = ("prabowo", "presiden", "jokowi", "gibran", "kemenkes", "bansos", "vaksin", "polio")


def filter_to_caps(df_in: pd.DataFrame, ent_caps: dict, seed: int = SEED) -> pd.DataFrame:
    \"\"\"Menyaring dataframe agar kemunculan setiap entitas sensitif tidak melebihi batas kuota.\"\"\"
    shuf = df_in.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    counts = {ent: 0 for ent in SENSITIVE_ENTITIES}
    keep_idx = []
    # Prioritaskan baris berentitas terlebih dahulu agar kuota terisi penuh secara proporsional
    has_ent_idx = [i for i, t in enumerate(shuf["text"]) if any(ent in t for ent in SENSITIVE_ENTITIES)]
    no_ent_idx = [i for i, t in enumerate(shuf["text"]) if not any(ent in t for ent in SENSITIVE_ENTITIES)]

    for i in has_ent_idx:
        t = shuf["text"].iat[i]
        if any(ent in t and counts[ent] >= ent_caps[ent] for ent in SENSITIVE_ENTITIES):
            continue
        keep_idx.append(i)
        for ent in SENSITIVE_ENTITIES:
            if ent in t:
                counts[ent] += 1
    keep_idx.extend(no_ent_idx)
    return shuf.iloc[keep_idx].sample(frac=1.0, random_state=seed).reset_index(drop=True)


def balance_pair_strict(df_a: pd.DataFrame, df_b: pd.DataFrame, seed: int = SEED):
    \"\"\"Menyeimbangkan dua kelas secara simetris 1:1 baik dari jumlah sampel maupun entitas sensitif.\"\"\"
    texts_a = df_a["text"].tolist()
    texts_b = df_b["text"].tolist()
    ent_caps = {
        ent: min(sum(1 for t in texts_a if ent in t), sum(1 for t in texts_b if ent in t))
        for ent in SENSITIVE_ENTITIES
    }

    cap_a = filter_to_caps(df_a, ent_caps, seed=seed)
    cap_b = filter_to_caps(df_b, ent_caps, seed=seed)

    n_take = min(len(cap_a), len(cap_b))
    # Pastikan pemotongan ke n_take tetap mempertahankan baris berentitas secara seimbang
    def take_exact(df_cap, n):
        if len(df_cap) <= n:
            return df_cap
        has_e = df_cap[df_cap["text"].apply(lambda t: any(ent in t for ent in SENSITIVE_ENTITIES))]
        no_e = df_cap[~df_cap["text"].apply(lambda t: any(ent in t for ent in SENSITIVE_ENTITIES))]
        if len(has_e) >= n:
            return has_e.sample(n=n, random_state=seed)
        return pd.concat([has_e, no_e.sample(n=n - len(has_e), random_state=seed)], ignore_index=True)

    return take_exact(cap_a, n_take), take_exact(cap_b, n_take)


def balance_split_anti_bias(sub_df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    parts = []
    for _, grp in sub_df.groupby("fine_bin", observed=False):
        g0 = grp[grp["label"] == 0]
        g1 = grp[grp["label"] == 1]
        if len(g0) == 0 or len(g1) == 0:
            continue
        sel0, sel1 = balance_pair_strict(g0, g1, seed=seed)
        parts.extend([sel0, sel1])
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


REPORTING_PREFIXES = [
    "beredar video di media sosial yang mengklaim bahwa ",
    "beredar unggahan di facebook dengan narasi yang menyebutkan ",
    "viral di media sosial whatsapp pesan berantai mengklaim ",
    "beredar informasi di media sosial yang menyatakan bahwa ",
    "tersebar unggahan video di tiktok yang mengeklaim ",
    "beredar kabar di masyarakat bahwa ",
    "beredar sebuah unggahan berisi narasi bahwa ",
    "beredar tangkapan layar di media sosial mengabarkan bahwa ",
]


def apply_symmetrical_prefix_augmentation(df_split: pd.DataFrame, aug_ratio: float = 0.20, seed: int = SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    texts, labels = [], []
    for text, label in zip(df_split["text"], df_split["label"]):
        texts.append(text)
        labels.append(int(label))
        if rng.random() < aug_ratio:
            texts.append(rng.choice(REPORTING_PREFIXES) + text)
            labels.append(int(label))
    return pd.DataFrame({"text": texts, "label": labels}).sample(frac=1.0, random_state=seed).reset_index(drop=True)


# 1. Split berdasarkan source_id (80% Train, 10% Val, 10% Test)
rng_np = np.random.default_rng(SEED)
unique_sources = np.array(rdf["source_id"].unique(), dtype=object)
rng_np.shuffle(unique_sources)

n_src = len(unique_sources)
train_src = set(unique_sources[: int(0.80 * n_src)])
val_src   = set(unique_sources[int(0.80 * n_src) : int(0.90 * n_src)])
test_src  = set(unique_sources[int(0.90 * n_src) :])

train_base = balance_split_anti_bias(rdf[rdf["source_id"].isin(train_src)], seed=SEED)
val_base   = balance_split_anti_bias(rdf[rdf["source_id"].isin(val_src)], seed=SEED + 1)
test_clean = balance_split_anti_bias(rdf[rdf["source_id"].isin(test_src)], seed=SEED + 2)

# 2. Augmentasi prefiks simetris 20% pada Train & Val (Test dibiarkan bersih murni)
train_df = apply_symmetrical_prefix_augmentation(train_base, aug_ratio=0.20, seed=SEED)
val_df   = apply_symmetrical_prefix_augmentation(val_base, aug_ratio=0.20, seed=SEED + 1)
test_df  = test_clean[["text", "label"]].copy()

# Simpan dataset terproses
os.makedirs("data/processed", exist_ok=True)
train_df.to_csv("data/processed/train.csv", index=False)
val_df.to_csv("data/processed/val.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print("=== Ukuran Dataset Final (Seimbang & Anti-Bias) ===")
print(f"Train Set : {len(train_df):,} sampel (Fakta={(train_df['label']==0).sum():,} | Hoaks={(train_df['label']==1).sum():,})")
print(f"Val Set   : {len(val_df):,} sampel (Fakta={(val_df['label']==0).sum():,} | Hoaks={(val_df['label']==1).sum():,})")
print(f"Test Set  : {len(test_df):,} sampel (Fakta={(test_df['label']==0).sum():,} | Hoaks={(test_df['label']==1).sum():,})")

print("\\nDistribusi Panjang Kata pada Train Base (sebelum augmentasi):")
print(pd.crosstab(train_base["fine_bin"], train_base["label"].map({0: "Fakta (0)", 1: "Hoaks (1)"}), margins=True))

print("\\nKeseimbangan Entitas Pendek (<= 10 kata) pada Train Base:")
short_tb = train_base[train_base["wc"] <= 10]
for ent in SENSITIVE_ENTITIES:
    c0 = short_tb[(short_tb["label"] == 0) & short_tb["text"].str.contains(ent)].shape[0]
    c1 = short_tb[(short_tb["label"] == 1) & short_tb["text"].str.contains(ent)].shape[0]
    print(f"  - {ent:<10}: Fakta={c0:3d} | Hoaks={c1:3d}")

# Visualisasi distribusi panjang kata
train_df["wc"] = train_df["text"].str.split().str.len()
fig, ax = plt.subplots(figsize=(9, 4))
sns.histplot(data=train_df[train_df["wc"] <= 150], x="wc", hue="label", bins=40, kde=True, ax=ax)
ax.set_title("Distribusi Panjang Kata Training Set (0=Fakta, 1=Hoaks)", fontweight="bold")
ax.set_xlabel("Jumlah Kata")
ax.set_ylabel("Frekuensi")
plt.tight_layout()
plt.show()"""
)

# ==================== CELL 6: TextVectorization ====================
add_markdown(
    """## 5. Lapisan `TextVectorization` Keras (End-to-End)

Lapisan `TextVectorization` (bernama `text_vectorizer`) disematkan langsung di dalam model `.keras` agar menerima input string secara langsung tanpa preprocessing eksternal."""
)

add_code(
    """MAX_TOKENS = 25000
MAX_SEQ_LEN = 120

X_train = train_df["text"].astype(str).values
y_train = train_df["label"].values.astype("float32")
X_val   = val_df["text"].astype(str).values
y_val   = val_df["label"].values.astype("float32")
X_test  = test_df["text"].astype(str).values
y_test  = test_df["label"].values.astype("float32")

text_vectorizer = layers.TextVectorization(
    max_tokens=MAX_TOKENS,
    output_mode="int",
    output_sequence_length=MAX_SEQ_LEN,
    name="text_vectorizer",
)

print("Mengadaptasikan TextVectorization pada data latih...")
adapt_ds = tf.data.Dataset.from_tensor_slices(X_train).batch(512)
text_vectorizer.adapt(adapt_ds)

vocab = text_vectorizer.get_vocabulary()
print(f"Total kosakata dipelajari : {len(vocab):,} kata")
print(f"10 Token pertama         : {vocab[:10]}")"""
)

# ==================== CELL 7: Arsitektur BiLSTM Optimal ====================
add_markdown(
    """## 6. Membangun Arsitektur Model Bidirectional LSTM (Parameter Optimal)

Arsitektur optimal untuk dataset gabungan (~80-100rb sampel):
- **`Embedding(25000, 128, mask_zero=True, L2=1e-5)`**: Kapasitas representasi kata yang kaya namun terkendali dari overfitting kata tunggal.
- **`SpatialDropout1D(0.35)`**: Regularisasi tingkat vektor kata agar model membaca konteks sekuensial kalimat.
- **`Bidirectional(LSTM(64, dropout=0.30))`**: Menangkap konteks sekuensial dua arah (*forward* & *backward*) sekaligus mempertahankan akselerasi GPU **CuDNN** (`recurrent_dropout=0`).
- **`Dense(64, ReLU, L2=1e-4)` + `Dropout(0.40)`**: Lapisan ekstraksi fitur non-linear teratur sebelum klasifikasi probabilistik **Sigmoid**."""
)

add_code(
    """EMBED_DIM = 128
LSTM_UNITS = 64


def build_hoax_bilstm_model(vectorizer, max_tokens=MAX_TOKENS, embed_dim=EMBED_DIM, lstm_units=LSTM_UNITS):
    raw_text_input = keras.Input(shape=(1,), dtype=tf.string, name="raw_news_text")

    vectorized_seq = vectorizer(raw_text_input)

    embedded = layers.Embedding(
        input_dim=max_tokens,
        output_dim=embed_dim,
        mask_zero=True,
        embeddings_regularizer=keras.regularizers.l2(1e-5),
        name="word_embedding",
    )(vectorized_seq)

    x = layers.SpatialDropout1D(0.35, name="spatial_dropout")(embedded)

    x = layers.Bidirectional(
        layers.LSTM(lstm_units, return_sequences=False, dropout=0.30),
        name="bidirectional_lstm",
    )(x)

    x = layers.Dense(64, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4), name="dense_features")(x)
    x = layers.Dropout(0.40, name="dropout_regularization")(x)

    outputs = layers.Dense(1, activation="sigmoid", name="hoax_probability")(x)

    return keras.Model(inputs=raw_text_input, outputs=outputs, name="BiLSTM_Hoax_Detector_Enriched")


model = build_hoax_bilstm_model(text_vectorizer)
model.summary()"""
)

# ==================== CELL 8: Kompilasi & Pelatihan ====================
add_markdown(
    """## 7. Kompilasi & Pelatihan Model BiLSTM

- **Optimizer**: `Adam(learning_rate=6e-4, clipnorm=1.0)`
- **Loss**: `binary_crossentropy` untuk pemantauan validasi loss yang selaras dengan akurasi.
- **Callbacks**: `ModelCheckpoint` (`models/hoax_bilstm_model.keras`), `EarlyStopping(patience=3)`, dan `ReduceLROnPlateau(factor=0.5, patience=1)`."""
)

add_code(
    """os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

BATCH_SIZE = 128
EPOCHS = 10

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=6e-4, clipnorm=1.0),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
        keras.metrics.AUC(name="auc"),
    ],
)

checkpoint_path = "models/hoax_bilstm_model.keras"
callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1,
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=1,
        min_lr=1e-5,
        verbose=1,
    ),
]

train_ds = (
    tf.data.Dataset.from_tensor_slices((X_train, y_train))
    .shuffle(buffer_size=30000, seed=SEED)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
val_ds = (
    tf.data.Dataset.from_tensor_slices((X_val, y_val))
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
test_ds = (
    tf.data.Dataset.from_tensor_slices((X_test, y_test))
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

print("🚀 Memulai Pelatihan Model BiLSTM (Enriched Dataset: V3 + Komdigi Fakta)...")
t_start = time.perf_counter()
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1,
)
train_seconds = time.perf_counter() - t_start
print(f"✅ Pelatihan selesai dalam {train_seconds:.1f} detik!")"""
)

# ==================== CELL 9: Visualisasi Riwayat Pelatihan ====================
add_markdown(
    """## 8. Visualisasi Grafik Riwayat Pelatihan (Accuracy & Loss)"""
)

add_code(
    """fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history["accuracy"], label="Train Accuracy", marker="o")
axes[0].plot(history.history["val_accuracy"], label="Val Accuracy", marker="s")
axes[0].set_title("Akurasi Model BiLSTM per Epoch", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(history.history["loss"], label="Train Loss", marker="o", color="crimson")
axes[1].plot(history.history["val_loss"], label="Val Loss", marker="s", color="darkorange")
axes[1].set_title("Loss Model BiLSTM per Epoch", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Binary Cross-Entropy Loss")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("plots/training_history.png", dpi=300)
plt.show()"""
)

# ==================== CELL 10: Evaluasi Lengkap & Simpan Metrik ====================
add_markdown(
    """## 9. Evaluasi Komprehensif pada Test Set & Penyimpanan `model_metrics.json`

Selain mengukur metrik pada **Test Set bersih**, sel ini juga menguji **Ketahanan Prefiks (100% Prefixed Test Set)**, rincian akurasi per panjang kalimat, dan menyimpan `models/model_metrics.json` agar dashboard `app.py` otomatis termutakhirkan."""
)

add_code(
    """best_model = keras.models.load_model("models/hoax_bilstm_model.keras")

y_true = y_test.astype(int)
y_pred_probs = best_model.predict(tf.constant(X_test), batch_size=BATCH_SIZE, verbose=0).ravel()
y_pred = (y_pred_probs >= 0.50).astype(int)

target_names = ["Fakta / Valid (0)", "Hoaks (1)"]
print("=" * 64)
print("CLASSIFICATION REPORT PADA DATA UJI (TEST SET):")
print("=" * 64)
print(classification_report(y_true, y_pred, target_names=target_names, digits=4))

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names, ax=ax)
ax.set_title("Confusion Matrix - Test Set (Enriched BiLSTM)", fontsize=12, fontweight="bold")
ax.set_xlabel("Prediksi Model")
ax.set_ylabel("Label Aktual")
plt.tight_layout()
plt.savefig("plots/confusion_matrix.png", dpi=300)
plt.show()

# Uji Ketahanan Prefiks (100% Prefixed Test Set)
rng_pref = random.Random(SEED)
prefixed_X_test = [rng_pref.choice(REPORTING_PREFIXES) + str(t) for t in X_test]
p_probs = best_model.predict(tf.constant(prefixed_X_test), batch_size=BATCH_SIZE, verbose=0).ravel()
p_preds = (p_probs >= 0.50).astype(int)

print(f"Akurasi Test Set Bersih    : {accuracy_score(y_true, y_pred)*100:.2f}% | F1: {f1_score(y_true, y_pred):.4f}")
print(f"Akurasi Test Set Berprefiks: {accuracy_score(y_true, p_preds)*100:.2f}% | F1: {f1_score(y_true, p_preds):.4f}")

# Rincian panjang kata kompatibel dengan dashboard app.py
APP_LEN_BINS = [0, 10, 15, 25, 40, 100000]
APP_LEN_LABELS = ["4-10", "11-15", "16-25", "26-40", "41+"]
eval_df = test_df.copy()
eval_df["wc"] = eval_df["text"].astype(str).str.split().str.len()
eval_df["len_bin"] = pd.cut(eval_df["wc"], bins=APP_LEN_BINS, labels=APP_LEN_LABELS)
eval_df["prob"] = y_pred_probs
eval_df["pred"] = y_pred
eval_df["correct"] = y_pred == y_true

by_len = {}
print("\\n=== Akurasi per Rentang Panjang Kalimat ===")
for b in APP_LEN_LABELS:
    g0 = eval_df[(eval_df["label"] == 0) & (eval_df["len_bin"] == b)]
    g1 = eval_df[(eval_df["label"] == 1) & (eval_df["len_bin"] == b)]
    by_len[f"label_0_{b}"] = {"count": int(len(g0)), "accuracy": round(float(g0["correct"].mean()), 4) if len(g0) else 0.0, "mean_prob": round(float(g0["prob"].mean()), 4) if len(g0) else 0.0}
    by_len[f"label_1_{b}"] = {"count": int(len(g1)), "accuracy": round(float(g1["correct"].mean()), 4) if len(g1) else 0.0, "mean_prob": round(float(g1["prob"].mean()), 4) if len(g1) else 0.0}
    print(f"  [{b:<5} kata] Fakta: {by_len[f'label_0_{b}']['accuracy']*100:5.2f}% (n={len(g0):4d}) | Hoaks: {by_len[f'label_1_{b}']['accuracy']*100:5.2f}% (n={len(g1):4d})")

# Simpan model_metrics.json untuk dashboard VeriFakta Analytics
fpr_full, tpr_full, _ = roc_curve(y_true, y_pred_probs)
roc_auc_val = float(auc(fpr_full, tpr_full))
step = max(1, len(fpr_full) // 120)
fpr_sampled = [round(float(x), 5) for x in fpr_full[::step]]
tpr_sampled = [round(float(x), 5) for x in tpr_full[::step]]
if fpr_sampled[-1] != 1.0:
    fpr_sampled.append(1.0)
    tpr_sampled.append(1.0)

bins_hist = np.linspace(0.0, 1.0, 21)
hist_fakta, _ = np.histogram(y_pred_probs[y_true == 0], bins=bins_hist)
hist_hoaks, _ = np.histogram(y_pred_probs[y_true == 1], bins=bins_hist)
fp_df = eval_df[(eval_df["label"] == 0) & (eval_df["pred"] == 1)].sort_values("prob", ascending=False).head(12)
fn_df = eval_df[(eval_df["label"] == 1) & (eval_df["pred"] == 0)].sort_values("prob", ascending=True).head(12)

v1_baseline = None
if os.path.exists("models/v1_baseline.json"):
    with open("models/v1_baseline.json", encoding="utf-8") as f:
        v1_baseline = json.load(f)


def split_summary(d):
    wc = d["text"].astype(str).str.split().str.len()
    return {
        "total": int(len(d)),
        "fakta_count": int((d["label"] == 0).sum()),
        "hoaks_count": int((d["label"] == 1).sum()),
        "fakta_mean_words": round(float(wc[d["label"] == 0].mean()), 2),
        "hoaks_mean_words": round(float(wc[d["label"] == 1].mean()), 2),
    }


adv_cases = [
    ("FAKTA PENDEK (ENTITAS PRABOWO)", 0, "Prabowo menjadi Presiden"),
    ("FAKTA RESMI (ENTITAS PRABOWO)", 0, "Presiden Prabowo Subianto melantik sejumlah menteri di Istana Negara"),
    ("FAKTA TANPA PREFIKS", 0, "Kementerian Kesehatan mengumumkan jadwal imunisasi polio"),
    ("FAKTA DENGAN PREFIKS PANCINGAN", 0, "Beredar informasi bahwa Kementerian Kesehatan mengumumkan jadwal imunisasi polio"),
    ("HOAKS DENGAN PREFIKS", 1, "Beredar video di Facebook yang mengeklaim bahwa pemerintah membagikan bantuan saldo tunai 5 juta rupiah gratis melalui link pendaftaran berikut."),
    ("HOAKS TANPA PREFIKS (SUBSTANSI MURNI)", 1, "Pemerintah membagikan bantuan saldo tunai 5 juta rupiah gratis melalui link pendaftaran berikut."),
    ("HOAKS PENDEK (ENTITAS PRABOWO)", 1, "Prabowo membagikan uang tunai sepuluh juta rupiah lewat WhatsApp"),
    ("HOAKS TANPA PREFIKS (SUBSTANSI MURNI)", 1, "Presiden menetapkan tanggal 30 September sebagai hari libur nasional"),
    ("FAKTA TANPA PREFIKS", 0, "Menteri Sosial Saifullah menegaskan pembangunan Sekolah Rakyat dilakukan pada lahan yang posisinya berimpitan dengan wilayah DKI Jakarta."),
    ("FAKTA DENGAN PREFIKS PANCINGAN", 0, "Beredar unggahan di Facebook dengan narasi bahwa Menteri Sosial Saifullah menegaskan pembangunan Sekolah Rakyat dilakukan pada lahan yang posisinya berimpitan dengan wilayah DKI Jakarta."),
]
adv_clean_inputs = [clean_text(t, is_hoax_title=False) for _, _, t in adv_cases]
adv_probs = best_model.predict(tf.constant(adv_clean_inputs), verbose=0).ravel()
adv_results = []
for (cat, exp_lbl, raw_t), pv in zip(adv_cases, adv_probs):
    p_val = float(pv)
    pred_lbl = 1 if p_val >= 0.50 else 0
    conf = (p_val if pred_lbl == 1 else 1.0 - p_val) * 100.0
    adv_results.append(
        {
            "kategori": cat,
            "expected_label": exp_lbl,
            "predicted_label": pred_lbl,
            "is_correct": pred_lbl == exp_lbl,
            "text": raw_t,
            "hoax_probability": round(p_val, 4),
            "confidence_percentage": round(conf, 2),
        }
    )

report_dict = classification_report(y_true, y_pred, target_names=target_names, output_dict=True, digits=4)
metrics_payload = {
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "model_info": {
        "name": best_model.name,
        "keras_version": keras.__version__,
        "tensorflow_version": tf.__version__,
        "total_params": int(best_model.count_params()),
        "max_tokens": MAX_TOKENS,
        "max_seq_len": MAX_SEQ_LEN,
        "embed_dim": EMBED_DIM,
        "lstm_units": LSTM_UNITS,
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "epochs_run": len(history.history["loss"]),
        "training_seconds": round(train_seconds, 1),
    },
    "dataset_stats": {
        "train": split_summary(train_df),
        "val": split_summary(val_df),
        "test": split_summary(test_df),
    },
    "history": {k: [round(float(v), 6) for v in vals] for k, vals in history.history.items()},
    "test_evaluation": {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(roc_auc_val, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "roc_curve": {"fpr": fpr_sampled, "tpr": tpr_sampled},
        "prob_histogram": {
            "bin_edges": [round(float(x), 2) for x in bins_hist],
            "fakta_counts": [int(x) for x in hist_fakta],
            "hoaks_counts": [int(x) for x in hist_hoaks],
        },
        "by_length": by_len,
        "false_positives": [{"text": r["text"], "wc": int(r["wc"]), "prob": round(float(r["prob"]), 4)} for _, r in fp_df.iterrows()],
        "false_negatives": [{"text": r["text"], "wc": int(r["wc"]), "prob": round(float(r["prob"]), 4)} for _, r in fn_df.iterrows()],
    },
    "prefixed_test_evaluation": {
        "accuracy": round(float(accuracy_score(y_true, p_preds)), 4),
        "precision": round(float(precision_score(y_true, p_preds)), 4),
        "recall": round(float(recall_score(y_true, p_preds)), 4),
        "f1": round(float(f1_score(y_true, p_preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, p_probs)), 4),
    },
    "adversarial_stress_test": adv_results,
    "v1_baseline_comparison": v1_baseline,
}

with open("models/model_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics_payload, f, indent=2, ensure_ascii=False)
print("[+] Metrik lengkap disimpan ke models/model_metrics.json")"""
)

# ==================== CELL 11: Kurva ROC-AUC ====================
add_markdown("""## 10. Kurva ROC & Area Under Curve (AUC)""")

add_code(
    """fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(fpr_full, tpr_full, color="darkblue", lw=2, label=f"ROC Curve (AUC = {roc_auc_val:.4f})")
ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.5, label="Random Guess")
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel("False Positive Rate (1 - Specificity)")
ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")
ax.set_title("Receiver Operating Characteristic (ROC) Curve - Enriched BiLSTM", fontweight="bold")
ax.legend(loc="lower right")
ax.grid(True)
plt.tight_layout()
plt.savefig("plots/roc_curve.png", dpi=300)
plt.show()"""
)

# ==================== CELL 12: Self-Contained Adversarial & Short-Text Stress Test ====================
add_markdown(
    """## 11. Uji Inferensi Mandiri & Adversarial Stress Test (Kalimat Pendek, Entitas, & Prefiks)

Sel ini bersifat **mandiri (*self-contained*)** dan langsung memuat `models/hoax_bilstm_model.keras` untuk menguji kasus krusial termasuk kalimat pendek berentitas (*"Prabowo menjadi Presiden"*), fakta dengan prefiks pancingan, serta hoaks tanpa prefiks."""
)

add_code(
    """import os
import re
import tensorflow as tf
from tensorflow import keras

MODEL_PATH = "models/hoax_bilstm_model.keras"
if "best_model" not in globals() or best_model is None:
    if os.path.exists(MODEL_PATH):
        print(f"[*] Memuat model dari: {MODEL_PATH} ...")
        best_model = keras.models.load_model(MODEL_PATH)
        print("[+] Model berhasil dimuat dan siap digunakan!\\n")
    else:
        raise FileNotFoundError(f"File model {MODEL_PATH} tidak ditemukan.")


def normalize_input(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\\[.*?\\]", " ", text)
    text = re.sub(r"http\\S+|www\\S+|https\\S+", " ", text)
    text = re.sub(r"@\\w+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\\s]", " ", text)
    return re.sub(r"\\s+", " ", text).strip()


def predict_hoax_news(news_text: str):
    cleaned = normalize_input(news_text)
    probability = float(best_model.predict(tf.constant([cleaned]), verbose=0)[0][0])
    is_hoax = probability >= 0.50
    confidence = (probability if is_hoax else 1.0 - probability) * 100.0
    return {
        "text": news_text,
        "label": "HOAKS" if is_hoax else "FAKTA / VALID",
        "is_hoax": is_hoax,
        "hoax_probability": round(probability, 4),
        "confidence_percentage": round(confidence, 2),
    }


stress_tests = [
    ("FAKTA PENDEK (ENTITAS PRABOWO)", "Prabowo menjadi Presiden"),
    ("FAKTA RESMI (ENTITAS PRABOWO)", "Presiden Prabowo Subianto melantik sejumlah menteri di Istana Negara"),
    ("FAKTA TANPA PREFIKS", "Kementerian Kesehatan mengumumkan jadwal imunisasi polio"),
    ("FAKTA + PREFIKS PANCINGAN", "Beredar informasi bahwa Kementerian Kesehatan mengumumkan jadwal imunisasi polio"),
    ("FAKTA TANPA PREFIKS", "Menteri Sosial Saifullah menegaskan pembangunan Sekolah Rakyat dilakukan pada lahan yang posisinya berimpitan dengan wilayah DKI Jakarta."),
    ("FAKTA + PREFIKS PANCINGAN", "Beredar unggahan di Facebook dengan narasi bahwa Menteri Sosial Saifullah menegaskan pembangunan Sekolah Rakyat dilakukan pada lahan yang posisinya berimpitan dengan wilayah DKI Jakarta."),
    ("HOAKS DENGAN PREFIKS", "Beredar video di Facebook yang mengeklaim bahwa pemerintah membagikan bantuan saldo tunai 5 juta rupiah gratis melalui link pendaftaran berikut."),
    ("HOAKS TANPA PREFIKS", "Pemerintah membagikan bantuan saldo tunai 5 juta rupiah gratis melalui link pendaftaran berikut."),
    ("HOAKS PENDEK (ENTITAS PRABOWO)", "Prabowo membagikan uang tunai sepuluh juta rupiah lewat WhatsApp"),
    ("HOAKS TANPA PREFIKS", "Presiden menetapkan tanggal 30 September sebagai hari libur nasional"),
]

print("=" * 84)
print("ADVERSARIAL STRESS TEST: KALIMAT PENDEK, ENTITAS, & KEKEBALAN PREFIKS")
print("=" * 84)
for kategori, text in stress_tests:
    res = predict_hoax_news(text)
    badge = "🚨 HOAKS" if res["is_hoax"] else "✅ FAKTA"
    print(f"\\n[{kategori}]")
    print(f"Teks      : {res['text']}")
    print(f"Prediksi  : {badge} ({res['label']})")
    print(f"Keyakinan : {res['confidence_percentage']}% (Probabilitas Hoaks: {res['hoax_probability']})")
print("\\n" + "=" * 84)"""
)

# ==================== CELL 13: Panduan Integrasi ====================
add_markdown(
    """## 12. Ringkasan Integrasi Dashboard & CLI

Model BiLSTM yang telah dilatih ulang menggunakan gabungan **`Cleaned Dataset V3`** dan **Fakta + Hoaks Komdigi** kini tersimpan pada:
- Model Keras End-to-End: `models/hoax_bilstm_model.keras`
- Metrik & Diagnostik Dashboard: `models/model_metrics.json`
- Grafik Pelatihan & Evaluasi: `plots/training_history.png`, `plots/confusion_matrix.png`, `plots/roc_curve.png`

Model dapat langsung digunakan pada dashboard **Streamlit** (`python -m streamlit run app.py`) maupun skrip inferensi."""
)

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11.18",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

output_path = "deteksi_hoaks_lstm.ipynb"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2, ensure_ascii=False)

print(f"[+] Notebook berhasil di-generate di {output_path} dengan {len(cells)} sel.")
