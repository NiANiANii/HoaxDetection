"""
Pipeline pelatihan ulang Model BiLSTM Deteksi Berita Hoaks (v2 - Length-Balanced & Leak-Free).
Menggunakan dataset mentah archive(2)/komdigi_hoaks.csv untuk menghasilkan:
- data/processed/{train,val,test}.csv (bebas kebocoran artikel & seimbang panjang katanya)
- models/hoax_bilstm_model.keras (end-to-end TextVectorization + BiLSTM)
- models/model_metrics.json (riwayat training & hasil evaluasi lengkap untuk dashboard)
- plots/{training_history,confusion_matrix}.png
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import warnings
from datetime import datetime, timezone

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", message=".*does not support masking.*")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from text_utils import (
    REPORTING_PREFIXES,
    clean_text,
    extract_pure_claim,
    extract_pure_facts,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_CSV_PATH = os.path.join(BASE_DIR, "archive(2)", "komdigi_hoaks.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
MODEL_PATH = os.path.join(MODELS_DIR, "hoax_bilstm_model.keras")
METRICS_PATH = os.path.join(MODELS_DIR, "model_metrics.json")
V1_BASELINE_PATH = os.path.join(MODELS_DIR, "v1_baseline.json")

SEED = 42
MAX_TOKENS = 20000
MAX_SEQ_LEN = 120
EMBED_DIM = 96
LSTM_UNITS = 64
BATCH_SIZE = 64
EPOCHS = 8
AUG_RATIO = 0.40

LEN_BINS = [0, 10, 15, 25, 40, 1000]
LEN_LABELS = ["4-10", "11-15", "16-25", "26-40", "41+"]


def set_reproducibility(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def extract_all_candidates(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Extract cleaned hoax titles/claims (1) and pure facts (0) tagged with source article_idx."""
    rows: list[tuple[int, str, int]] = []
    for idx, row in df_raw.iterrows():
        title = row.get("title")
        if isinstance(title, str):
            clean_t = clean_text(re.sub(r"^\[[^\]]+\]\s*", "", title))
            if len(clean_t.split()) >= 4:
                rows.append((idx, clean_t, 1))

        claim = extract_pure_claim(row.get("body_text"))
        if claim:
            clean_c = clean_text(claim)
            if len(clean_c.split()) >= 5:
                rows.append((idx, clean_c, 1))

        for fact in extract_pure_facts(row.get("body_text"), row.get("excerpt")):
            clean_f = clean_text(fact)
            if len(clean_f.split()) >= 5:
                rows.append((idx, clean_f, 0))

    rdf = pd.DataFrame(rows, columns=["article_idx", "text", "label"]).drop_duplicates(subset=["text"])
    rdf["wc"] = rdf["text"].str.split().str.len()
    rdf["len_bin"] = pd.cut(rdf["wc"], bins=LEN_BINS, labels=LEN_LABELS)
    return rdf.reset_index(drop=True)


def balance_split_by_length(sub: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Balance Hoaks and Fakta equally within each word-length bin to eliminate length bias."""
    parts = []
    for _, group in sub.groupby("len_bin", observed=False):
        g0 = group[group["label"] == 0]
        g1 = group[group["label"] == 1]
        m = min(len(g0), len(g1))
        if m > 0:
            parts.append(g0.sample(m, random_state=seed))
            parts.append(g1.sample(m, random_state=seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def apply_symmetrical_prefix_augmentation(df_split: pd.DataFrame, aug_ratio: float = AUG_RATIO) -> pd.DataFrame:
    """Add reporting prefixes symmetrically to both classes without crossing dataset splits."""
    texts: list[str] = []
    labels: list[int] = []
    for text, label in zip(df_split["text"], df_split["label"]):
        texts.append(text)
        labels.append(int(label))
        if random.random() < aug_ratio:
            prefix = random.choice(REPORTING_PREFIXES)
            texts.append(prefix + text)
            labels.append(int(label))
    out = pd.DataFrame({"text": texts, "label": labels})
    return out.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def build_bilstm_model(vectorizer: layers.TextVectorization) -> keras.Model:
    """Construct end-to-end regularized BiLSTM classifier."""
    raw_text_input = keras.Input(shape=(1,), dtype=tf.string, name="raw_news_text")
    vectorized_seq = vectorizer(raw_text_input)
    embedded = layers.Embedding(
        input_dim=MAX_TOKENS,
        output_dim=EMBED_DIM,
        mask_zero=True,
        name="word_embedding",
    )(vectorized_seq)
    x = layers.SpatialDropout1D(0.30, name="spatial_dropout")(embedded)
    x = layers.Bidirectional(
        layers.LSTM(LSTM_UNITS, return_sequences=False, dropout=0.25),
        name="bidirectional_lstm",
    )(x)
    x = layers.Dense(64, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.40, name="dropout_regularization")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="hoax_probability")(x)
    return keras.Model(inputs=raw_text_input, outputs=outputs, name="BiLSTM_Hoax_Detector_v2")


def save_plots(history_dict: dict, cm: np.ndarray) -> None:
    """Save static training history and confusion matrix PNG plots."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history_dict["accuracy"], label="Train Accuracy", marker="o")
    axes[0].plot(history_dict["val_accuracy"], label="Val Accuracy", marker="s")
    axes[0].set_title("Akurasi Model per Epoch", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history_dict["loss"], label="Train Loss", marker="o", color="crimson")
    axes[1].plot(history_dict["val_loss"], label="Val Loss", marker="s", color="darkorange")
    axes[1].set_title("Loss Model per Epoch", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Binary Cross-Entropy Loss")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "training_history.png"), dpi=300)
    plt.close(fig)

    target_names = ["Fakta / Valid (0)", "Hoaks (1)"]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(target_names)),
        yticks=np.arange(len(target_names)),
        xticklabels=target_names,
        yticklabels=target_names,
        title="Confusion Matrix - Test Set (v2)",
        xlabel="Prediksi Model",
        ylabel="Label Aktual",
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=300)
    plt.close(fig)


def evaluate_and_collect_metrics(
    model: keras.Model,
    df_test: pd.DataFrame,
    history_dict: dict,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    train_seconds: float,
) -> dict:
    """Run full evaluation on test set, prefixed test set, length bins, and adversarial pairs."""
    texts = df_test["text"].astype(str).tolist()
    y_true = df_test["label"].to_numpy(dtype=int)

    probs = model.predict(tf.constant(texts), batch_size=BATCH_SIZE, verbose=0).ravel()
    preds = (probs >= 0.50).astype(int)

    cm = confusion_matrix(y_true, preds)
    save_plots(history_dict, cm)

    fpr, tpr, _ = roc_curve(y_true, probs)
    roc_auc = float(auc(fpr, tpr))
    # Downsample ROC curve points for compact JSON storage
    step = max(1, len(fpr) // 120)
    fpr_sampled = [round(float(x), 5) for x in fpr[::step]]
    tpr_sampled = [round(float(x), 5) for x in tpr[::step]]
    if fpr_sampled[-1] != 1.0:
        fpr_sampled.append(1.0)
        tpr_sampled.append(1.0)

    # Length-bin accuracy breakdown
    eval_df = df_test.copy()
    eval_df["wc"] = eval_df["text"].astype(str).str.split().str.len()
    eval_df["len_bin"] = pd.cut(eval_df["wc"], bins=LEN_BINS, labels=LEN_LABELS)
    eval_df["prob"] = probs
    eval_df["pred"] = preds
    eval_df["correct"] = preds == y_true

    by_len = {}
    for (lbl, b), grp in eval_df.groupby(["label", "len_bin"], observed=False):
        by_len[f"label_{int(lbl)}_{b}"] = {
            "count": int(len(grp)),
            "accuracy": round(float(grp["correct"].mean()), 4) if len(grp) else 0.0,
            "mean_prob": round(float(grp["prob"].mean()), 4) if len(grp) else 0.0,
        }

    # Prefixed test evaluation (100% prefixed to test prefix invariance)
    rng_p = random.Random(SEED)
    prefixed_texts = [rng_p.choice(REPORTING_PREFIXES) + t for t in texts]
    p_probs = model.predict(tf.constant(prefixed_texts), batch_size=BATCH_SIZE, verbose=0).ravel()
    p_preds = (p_probs >= 0.50).astype(int)

    # Probability distribution bins (20 bins across [0, 1])
    bins = np.linspace(0.0, 1.0, 21)
    hist_fakta, _ = np.histogram(probs[y_true == 0], bins=bins)
    hist_hoaks, _ = np.histogram(probs[y_true == 1], bins=bins)

    # Sample errors for error analysis tab
    fp_df = eval_df[(eval_df["label"] == 0) & (eval_df["pred"] == 1)].sort_values("prob", ascending=False).head(12)
    fn_df = eval_df[(eval_df["label"] == 1) & (eval_df["pred"] == 0)].sort_values("prob", ascending=True).head(12)

    adversarial_cases = [
        ("HOAKS DENGAN PREFIKS", 1, "Beredar video di Facebook yang mengeklaim bahwa pemerintah membagikan bantuan saldo tunai 5 juta rupiah gratis melalui link pendaftaran berikut."),
        ("HOAKS TANPA PREFIKS", 1, "Pemerintah membagikan bantuan saldo tunai 5 juta rupiah gratis melalui link pendaftaran berikut."),
        ("HOAKS DENGAN PREFIKS", 1, "Beredar narasi di media sosial yang mengklaim Presiden menetapkan tanggal 30 September sebagai hari libur nasional."),
        ("HOAKS TANPA PREFIKS", 1, "Presiden menetapkan tanggal 30 September sebagai hari libur nasional."),
        ("FAKTA TANPA PREFIKS", 0, "Kementerian Kesehatan mengimbau masyarakat melengkapi dosis imunisasi polio anak sesuai jadwal di fasilitas kesehatan terdekat."),
        ("FAKTA DENGAN PREFIKS PANCINGAN", 0, "Beredar video di media sosial yang mengklaim bahwa Kementerian Kesehatan mengimbau masyarakat melengkapi dosis imunisasi polio anak sesuai jadwal di fasilitas kesehatan terdekat."),
        ("FAKTA TANPA PREFIKS", 0, "Menteri Sosial Saifullah menegaskan pembangunan Sekolah Rakyat dilakukan pada lahan yang posisinya berimpitan dengan wilayah DKI Jakarta."),
        ("FAKTA DENGAN PREFIKS PANCINGAN", 0, "Beredar unggahan di Facebook dengan narasi bahwa Menteri Sosial Saifullah menegaskan pembangunan Sekolah Rakyat dilakukan pada lahan yang posisinya berimpitan dengan wilayah DKI Jakarta."),
        ("FAKTA PENDEK (UJI LENGTH BIAS)", 0, "Bank Indonesia mempertahankan suku bunga acuan sebesar enam persen."),
        ("FAKTA PENDEK (UJI LENGTH BIAS)", 0, "BMKG memprakirakan potensi hujan lebat disertai angin kencang di sejumlah wilayah Indonesia."),
    ]
    adv_clean = [clean_text(t) for _, _, t in adversarial_cases]
    adv_probs = model.predict(tf.constant(adv_clean), verbose=0).ravel()
    adv_results = []
    for (cat, exp_lbl, raw_t), p in zip(adversarial_cases, adv_probs):
        p_val = float(p)
        pred_lbl = 1 if p_val >= 0.50 else 0
        conf = (p_val if pred_lbl == 1 else 1.0 - p_val) * 100.0
        adv_results.append({
            "kategori": cat,
            "expected_label": exp_lbl,
            "predicted_label": pred_lbl,
            "is_correct": pred_lbl == exp_lbl,
            "text": raw_t,
            "hoax_probability": round(p_val, 4),
            "confidence_percentage": round(conf, 2),
        })

    best_epoch = int(np.argmin(history_dict["val_loss"])) + 1
    report = classification_report(
        y_true,
        preds,
        target_names=["Fakta / Valid (0)", "Hoaks (1)"],
        output_dict=True,
        digits=4,
    )

    v1_baseline = None
    if os.path.exists(V1_BASELINE_PATH):
        with open(V1_BASELINE_PATH, encoding="utf-8") as f:
            v1_baseline = json.load(f)

    def split_summary(d: pd.DataFrame) -> dict:
        wc = d["text"].astype(str).str.split().str.len()
        return {
            "total": int(len(d)),
            "fakta_count": int((d["label"] == 0).sum()),
            "hoaks_count": int((d["label"] == 1).sum()),
            "fakta_mean_words": round(float(wc[d["label"] == 0].mean()), 2),
            "hoaks_mean_words": round(float(wc[d["label"] == 1].mean()), 2),
        }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_info": {
            "name": model.name,
            "keras_version": keras.__version__,
            "tensorflow_version": tf.__version__,
            "total_params": int(model.count_params()),
            "max_tokens": MAX_TOKENS,
            "max_seq_len": MAX_SEQ_LEN,
            "embed_dim": EMBED_DIM,
            "lstm_units": LSTM_UNITS,
            "best_epoch": best_epoch,
            "epochs_run": len(history_dict["loss"]),
            "training_seconds": round(train_seconds, 1),
        },
        "dataset_stats": {
            "train": split_summary(train_df),
            "val": split_summary(val_df),
            "test": split_summary(df_test),
        },
        "history": {
            k: [round(float(v), 6) for v in vals]
            for k, vals in history_dict.items()
        },
        "test_evaluation": {
            "accuracy": round(float(accuracy_score(y_true, preds)), 4),
            "precision": round(float(precision_score(y_true, preds)), 4),
            "recall": round(float(recall_score(y_true, preds)), 4),
            "f1": round(float(f1_score(y_true, preds)), 4),
            "roc_auc": round(roc_auc, 4),
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
            "roc_curve": {"fpr": fpr_sampled, "tpr": tpr_sampled},
            "prob_histogram": {
                "bin_edges": [round(float(x), 2) for x in bins],
                "fakta_counts": [int(x) for x in hist_fakta],
                "hoaks_counts": [int(x) for x in hist_hoaks],
            },
            "by_length": by_len,
            "false_positives": [
                {"text": r["text"], "wc": int(r["wc"]), "prob": round(float(r["prob"]), 4)}
                for _, r in fp_df.iterrows()
            ],
            "false_negatives": [
                {"text": r["text"], "wc": int(r["wc"]), "prob": round(float(r["prob"]), 4)}
                for _, r in fn_df.iterrows()
            ],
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


def main() -> None:
    set_reproducibility()
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("[1/5] Membaca dataset mentah:", RAW_CSV_PATH)
    df_raw = pd.read_csv(RAW_CSV_PATH)
    rdf = extract_all_candidates(df_raw)
    print(f"      Total kandidat unik: {len(rdf):,}")

    # Split berdasarkan article_idx agar 0% kebocoran antar-split
    rng = np.random.default_rng(SEED)
    articles = rdf["article_idx"].unique()
    rng.shuffle(articles)
    n_arts = len(articles)
    train_arts = set(articles[: int(0.80 * n_arts)])
    val_arts = set(articles[int(0.80 * n_arts) : int(0.90 * n_arts)])
    test_arts = set(articles[int(0.90 * n_arts) :])

    print("[2/5] Menyeimbangkan kelas per rentang panjang kata (anti length-bias)...")
    train_base = balance_split_by_length(rdf[rdf["article_idx"].isin(train_arts)])
    val_base = balance_split_by_length(rdf[rdf["article_idx"].isin(val_arts)])
    test_clean = balance_split_by_length(rdf[rdf["article_idx"].isin(test_arts)])

    train_aug = apply_symmetrical_prefix_augmentation(train_base, aug_ratio=AUG_RATIO)
    val_aug = apply_symmetrical_prefix_augmentation(val_base, aug_ratio=AUG_RATIO)

    train_aug.to_csv(os.path.join(PROCESSED_DIR, "train.csv"), index=False)
    val_aug.to_csv(os.path.join(PROCESSED_DIR, "val.csv"), index=False)
    test_clean[["text", "label"]].to_csv(os.path.join(PROCESSED_DIR, "test.csv"), index=False)
    print(f"      Train: {len(train_aug):,} | Val: {len(val_aug):,} | Test: {len(test_clean):,}")

    print("[3/5] Mengadaptasikan TextVectorization & membangun BiLSTM...")
    vectorizer = layers.TextVectorization(
        max_tokens=MAX_TOKENS,
        output_mode="int",
        output_sequence_length=MAX_SEQ_LEN,
        name="text_vectorizer",
    )
    adapt_ds = tf.data.Dataset.from_tensor_slices(train_aug["text"].values).batch(512)
    vectorizer.adapt(adapt_ds)
    model = build_bilstm_model(vectorizer)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=4e-4),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=0.02),
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )

    train_ds = (
        tf.data.Dataset.from_tensor_slices((train_aug["text"].values, train_aug["label"].values))
        .shuffle(buffer_size=20000, seed=SEED)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((val_aug["text"].values, val_aug["label"].values))
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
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

    print("[4/5] Melatih model BiLSTM...")
    t0 = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )
    train_seconds = time.perf_counter() - t0
    print(f"      Pelatihan selesai dalam {train_seconds:.1f} detik.")

    print("[5/5] Mengevaluasi model terbaik & menyimpan metrik dashboard...")
    best_model = keras.models.load_model(MODEL_PATH)
    metrics = evaluate_and_collect_metrics(
        best_model, test_clean, history.history, train_aug, val_aug, train_seconds
    )
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    te_eval = metrics["test_evaluation"]
    pr_eval = metrics["prefixed_test_evaluation"]
    print(
        f"[+] Selesai! Test Acc: {te_eval['accuracy']:.4f} | F1: {te_eval['f1']:.4f} | "
        f"AUC: {te_eval['roc_auc']:.4f} | Prefixed Acc: {pr_eval['accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
