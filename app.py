"""
VeriFakta Analytics — Dashboard Deteksi Berita Hoaks (Bidirectional LSTM)
Jalankan dengan: python -m streamlit run app.py
"""

from __future__ import annotations

import html
import json
import os
import re
import tempfile
import warnings
import zipfile
from collections import Counter

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", message=".*does not support masking.*")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import tensorflow as tf
from tensorflow import keras

from assets.icons import svg_icon
from text_utils import clean_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
BRAND_MARK_PATH = os.path.join(ASSETS_DIR, "brand_mark.svg")
BRAND_LOGO_PATH = os.path.join(ASSETS_DIR, "brand_logo.svg")
STYLE_PATH = os.path.join(ASSETS_DIR, "style.css")

MODEL_PATH = os.path.join(BASE_DIR, "models", "hoax_bilstm_model.keras")
METRICS_PATH = os.path.join(BASE_DIR, "models", "model_metrics.json")
RAW_CSV_PATH = os.path.join(BASE_DIR, "archive(2)", "komdigi_hoaks.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

# Palet 60-30-10 untuk Light & Dark Mode
LIGHT_THEME = {
    "mode": "light",
    "bg": "#F5F4F0",
    "surface": "#FFFFFF",
    "surface_alt": "#F9F8F5",
    "border": "#E2DFD7",
    "text": "#18181B",
    "text_soft": "#3F3F46",
    "muted": "#52525B",
    "grid": "#EFECE6",
    "accent": "#3730A3",
    "accent_soft": "rgba(55, 48, 163, 0.12)",
    "secondary_series": "#64748B",
    "hoax": "#DC2626",
    "hoax_bg": "#FEF2F2",
    "hoax_border": "#FECACA",
    "fact": "#059669",
    "fact_bg": "#ECFDF5",
    "fact_border": "#A7F3D0",
    "warn": "#D97706",
    "warn_bg": "#FFFBEB",
    "warn_border": "#FDE68A",
    "track_bg": "#F1F0EB",
    "tok_bg": "#F5F4F0",
    "tok_border": "#E2DFD7",
    "cm_scale": "Blues",
}

DARK_THEME = {
    "mode": "dark",
    "bg": "#0F1115",
    "surface": "#171A21",
    "surface_alt": "#1E222B",
    "border": "#262B36",
    "text": "#F4F4F5",
    "text_soft": "#D4D4D8",
    "muted": "#A1A1AA",
    "grid": "#232834",
    "accent": "#818CF8",
    "accent_soft": "rgba(99, 102, 241, 0.18)",
    "secondary_series": "#94A3B8",
    "hoax": "#F87171",
    "hoax_bg": "rgba(220, 38, 38, 0.14)",
    "hoax_border": "rgba(248, 113, 113, 0.35)",
    "fact": "#34D399",
    "fact_bg": "rgba(5, 150, 105, 0.14)",
    "fact_border": "rgba(52, 211, 153, 0.35)",
    "warn": "#FBBF24",
    "warn_bg": "rgba(217, 119, 6, 0.14)",
    "warn_border": "rgba(251, 191, 36, 0.35)",
    "track_bg": "#1E222B",
    "tok_bg": "#1E222B",
    "tok_border": "#303644",
    "cm_scale": [[0.0, "#171A21"], [0.5, "#312E81"], [1.0, "#6366F1"]],
}

ID_STOPWORDS = {
    "yang", "di", "dan", "tersebut", "bahwa", "tidak", "dengan", "untuk", "dari",
    "dalam", "pada", "adalah", "ini", "itu", "ke", "atau", "akan", "oleh", "juga",
    "sebagai", "ada", "bisa", "dapat", "telah", "sudah", "saat", "secara", "hal",
    "agar", "karena", "namun", "serta", "jika", "bila", "tentang", "atas", "para",
    "kepada", "mereka", "kami", "kita", "saya", "dia", "ia", "nya", "lebih", "masih",
    "hanya", "hingga", "sampai", "belum", "harus", "antara", "seperti", "melalui",
    "beredar", "mengklaim", "mengeklaim", "video", "media", "sosial", "narasi",
    "informasi", "unggahan", "kabar", "menyebutkan", "menyatakan", "mengabarkan",
    "facebook", "whatsapp", "tiktok", "berisi", "pesan", "tangkapan", "layar",
}

PRESET_SAMPLES = {
    "Klaim Bantuan Dana": (
        "Pemerintah membagikan bantuan saldo tunai 5 juta rupiah gratis melalui link pendaftaran berikut."
    ),
    "Fakta Berprefiks": (
        "Beredar video di media sosial yang mengklaim bahwa Kementerian Kesehatan mengimbau "
        "masyarakat melengkapi dosis imunisasi polio anak sesuai jadwal di fasilitas kesehatan terdekat."
    ),
    "Fakta Singkat": (
        "Kementerian Kesehatan mengimbau masyarakat untuk melengkapi vaksinasi polio sesuai jadwal di fasilitas kesehatan terdekat."
    ),
}

st.set_page_config(
    page_title="VeriFakta - Analitik Deteksi Hoaks",
    page_icon=BRAND_MARK_PATH,
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_theme_tokens() -> dict:
    theme_type = getattr(st.context.theme, "type", None)
    return DARK_THEME if theme_type == "dark" else LIGHT_THEME


def inject_styles() -> None:
    if os.path.exists(STYLE_PATH):
        with open(STYLE_PATH, encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    if os.path.exists(BRAND_LOGO_PATH):
        st.logo(BRAND_LOGO_PATH, size="medium", icon_image=BRAND_MARK_PATH)


def apply_editorial_layout(
    fig: go.Figure,
    t: dict,
    *,
    title: str | None = None,
    height: int = 310,
    show_legend: bool = True,
    legend_bottom: bool = False,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
) -> go.Figure:
    """Apply clean, theme-aware 60-30-10 styling across Plotly charts without title/legend overlap."""
    top_pad = 54 if (title and show_legend and not legend_bottom) else (38 if (title or show_legend) else 18)
    bot_pad = 52 if (show_legend and legend_bottom) else 20
    layout_kwargs: dict = {
        "height": height,
        "plot_bgcolor": "rgba(0,0,0,0)",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "font": dict(family="Inter, Segoe UI, sans-serif", size=12),
        "margin": dict(l=10, r=14, t=top_pad, b=bot_pad),
        "showlegend": show_legend,
    }
    if title:
        layout_kwargs["title"] = dict(text=title, font=dict(size=14), x=0, xanchor="left", y=0.98, yanchor="top")
    if show_legend:
        if legend_bottom:
            layout_kwargs["legend"] = dict(
                orientation="h",
                yanchor="top",
                y=-0.18,
                xanchor="center",
                x=0.5,
                title_text="",
                font=dict(size=11),
            )
        else:
            layout_kwargs["legend"] = dict(
                orientation="h",
                yanchor="bottom",
                y=1.03,
                xanchor="right",
                x=1.0,
                title_text="",
                font=dict(size=11),
            )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=False,
        linecolor="rgba(128, 128, 128, 0.25)",
        tickfont=dict(size=11),
        title_text=xaxis_title,
        title_font=dict(size=11),
    )
    fig.update_yaxes(
        gridcolor="rgba(128, 128, 128, 0.14)",
        zeroline=False,
        linecolor="rgba(128, 128, 128, 0.25)",
        tickfont=dict(size=11),
        title_text=yaxis_title,
        title_font=dict(size=11),
    )
    return fig


def section_heading(icon_name: str, title: str, subtitle: str | None = None) -> None:
    icon_html = svg_icon(icon_name, size=17, color="currentColor")
    st.markdown(
        f'<div class="vf-section-head">{icon_html}<span class="vf-section-title" role="heading" aria-level="2">{html.escape(title)}</span></div>',
        unsafe_allow_html=True,
    )
    if subtitle:
        st.markdown(f'<div class="vf-section-sub">{html.escape(subtitle)}</div>', unsafe_allow_html=True)

_COMPAT_NONE_KEYS = {"quantization_config", "input_axes", "output_axes"}

def _strip_unsupported_keras_keys(obj):
    if isinstance(obj, dict):
        return {
            k: _strip_unsupported_keras_keys(v)
            for k, v in obj.items()
            if not (k in _COMPAT_NONE_KEYS and v is None)
        }
    if isinstance(obj, list):
        return [_strip_unsupported_keras_keys(item) for item in obj]
    return obj


def _load_keras_model_compat(model_path: str):
    """Load .keras model, stripping newer Keras config keys if older Keras fails to deserialize."""
    try:
        return keras.models.load_model(model_path)
    except (TypeError, ValueError) as exc:
        msg = str(exc)
        if not any(key in msg for key in _COMPAT_NONE_KEYS):
            raise
        with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            with zipfile.ZipFile(model_path, "r") as zin, zipfile.ZipFile(
                tmp_path, "w", zipfile.ZIP_DEFLATED
            ) as zout:
                for item in zin.infolist():
                    data = zin.read(item.filename)
                    if item.filename == "config.json":
                        cfg = _strip_unsupported_keras_keys(json.loads(data.decode("utf-8")))
                        data = json.dumps(cfg).encode("utf-8")
                    zout.writestr(item, data)
            return keras.models.load_model(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


@st.cache_resource(show_spinner="Memuat model BiLSTM (.keras)...")
def load_model_and_vocab():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"File model tidak ditemukan di {MODEL_PATH}")
    model = _load_keras_model_compat(MODEL_PATH)
    vec_layer = model.get_layer("text_vectorizer")
    vocab_list = [str(v) for v in vec_layer.get_vocabulary()]
    vocab_set = set(vocab_list) - {"", "[UNK]"}
    return model, vocab_set


@st.cache_data(show_spinner=False)
def load_metrics() -> dict | None:
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_processed_split(split_name: str) -> pd.DataFrame | None:
    path = os.path.join(PROCESSED_DIR, f"{split_name}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["text"] = df["text"].astype(str)
    df["word_count"] = df["text"].str.split().str.len()
    return df


@st.cache_data(show_spinner="Memuat arsip Komdigi...")
def load_raw_komdigi() -> pd.DataFrame | None:
    if not os.path.exists(RAW_CSV_PATH):
        return None
    cols = ["id", "url", "title", "published_at", "view_count", "category", "tags", "topics"]
    df = pd.read_csv(RAW_CSV_PATH, usecols=cols)
    df["published_dt"] = pd.to_datetime(df["published_at"], errors="coerce")
    df["clean_title"] = df["title"].astype(str).str.replace(r"^\[[^\]]+\]\s*", "", regex=True)
    return df


def predict_texts(model: keras.Model, texts: list[str], use_clean: bool = True) -> np.ndarray:
    if not texts:
        return np.array([], dtype=float)
    prepared = tuple((clean_text(t) if use_clean else str(t).strip()) or "kosong" for t in texts)
    return _cached_predict_tuple(model, prepared)


@st.cache_data(show_spinner=False, max_entries=128)
def _cached_predict_tuple(_model: keras.Model, prepared_texts: tuple[str, ...]) -> np.ndarray:
    return _model.predict(tf.constant(list(prepared_texts)), batch_size=64, verbose=0).ravel()


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_token_sensitivity(
    _model: keras.Model,
    tokens_tuple: tuple[str, ...],
    base_prob: float,
    max_tokens_eval: int = 35,
) -> list[tuple[str, float]]:
    if len(tokens_tuple) < 2:
        return []
    seen: set[str] = set()
    unique_tokens: list[str] = []
    for tok in tokens_tuple[:120]:
        if tok not in seen:
            seen.add(tok)
            unique_tokens.append(tok)
        if len(unique_tokens) >= max_tokens_eval:
            break

    masked_texts, labels = [], []
    for tok in unique_tokens:
        without_tok = [t for t in tokens_tuple if t != tok]
        if without_tok:
            masked_texts.append(" ".join(without_tok))
            labels.append(tok)

    if not masked_texts:
        return []
    probs_without = _model.predict(tf.constant(masked_texts), batch_size=64, verbose=0).ravel()
    impacts = [(tok, float(base_prob - p_wo)) for tok, p_wo in zip(labels, probs_without)]
    impacts.sort(key=lambda x: abs(x[1]), reverse=True)
    return impacts[:10]

def compute_token_sensitivity(
    model: keras.Model,
    tokens: list[str],
    base_prob: float,
    max_tokens_eval: int = 35,
) -> list[tuple[str, float]]:
    return _cached_token_sensitivity(model, tuple(tokens), float(base_prob), max_tokens_eval)


def classify_verdict(prob: float, threshold: float, margin: float) -> dict[str, str]:
    low = max(0.0, threshold - margin)
    high = min(1.0, threshold + margin)
    if prob >= high:
        return {
            "title": "Terindikasi Hoaks",
            "advice": "Pola kalimat mengarah pada klaim disinformasi. Verifikasi melalui kanal resmi atau cekfakta.com sebelum disebarkan.",
            "variant": "hoax",
            "icon": "shield_alert",
        }
    if prob <= low:
        return {
            "title": "Fakta / Informasi Valid",
            "advice": "Klaim selaras dengan pola pernyataan faktual. Tetap pastikan sumber rujukan aslinya berasal dari instansi atau media resmi.",
            "variant": "fact",
            "icon": "shield_check",
        }
    tentative = "Cenderung Hoaks (Perlu Tinjauan)" if prob >= threshold else "Cenderung Fakta (Perlu Tinjauan)"
    return {
        "title": tentative,
        "advice": "Skor berada di dekat ambang batas keputusan. Periksa konteks lengkap dan sumber berita primer.",
        "variant": "warn",
        "icon": "alert_circle",
    }


def render_risk_meter_html(prob: float, threshold: float, margin: float) -> str:
    pct = max(0.0, min(100.0, prob * 100.0))
    thresh_pct = max(0.0, min(100.0, threshold * 100.0))
    low = max(0.0, threshold - margin)
    high = min(1.0, threshold + margin)
    variant = "hoax" if prob >= high else ("fact" if prob <= low else "warn")
    zone_txt = "Zona Hoaks" if variant == "hoax" else ("Zona Fakta" if variant == "fact" else "Zona Tinjauan")

    return (
        f'<div class="vf-risk-header">'
        f'<div><div class="vf-stat-k">Skor Risiko Hoaks</div>'
        f'<div class="vf-risk-number">{pct:.1f}%</div></div>'
        f'<span class="vf-risk-zone vf-risk-zone--{variant}">{zone_txt}</span>'
        f'</div>'
        f'<div class="vf-risk-track" role="progressbar" aria-valuenow="{pct:.1f}" '
        f'aria-valuemin="0" aria-valuemax="100" aria-label="Skor Risiko Hoaks {pct:.1f}% ({zone_txt})">'
        f'<div class="vf-risk-fill vf-risk-fill--{variant}" style="width:{pct:.1f}%;"></div>'
        f'<div class="vf-risk-thresh" style="left:calc({thresh_pct:.1f}% - 1px);" title="Threshold {thresh_pct:.0f}%"></div>'
        f'</div>'
        f'<div class="vf-risk-labels">'
        f'<span>0% Fakta</span>'
        f'<span>Batas {thresh_pct:.0f}%</span>'
        f'<span>100% Hoaks</span>'
        f'</div>'
    )


def render_token_badges(tokens: list[str], vocab_set: set[str]) -> str:
    spans = []
    for i, tok in enumerate(tokens):
        safe_tok = html.escape(tok)
        if i >= 120:
            cls_name, tip = "vf-token--trunc", "Melebihi batas 120 token"
        elif tok in vocab_set:
            cls_name, tip = "vf-token--known", "Dikenal model"
        else:
            cls_name, tip = "vf-token--unknown", "Tidak ada di kosakata ([UNK])"
        spans.append(f'<span class="vf-token {cls_name}" title="{tip}">{safe_tok}</span>')
    return f'<div class="vf-token-wrap">{"".join(spans)}</div>'


def render_topbar(metrics: dict | None) -> str:
    acc_str = f"{metrics['test_evaluation']['accuracy']*100:.2f}% Acc" if metrics else "Model Siap"
    df_raw = load_raw_komdigi()
    archive_str = f"{len(df_raw):,} Arsip" if df_raw is not None else "Arsip Komdigi"
    icon_html = svg_icon("shield_check", size=22, color="#FFFFFF")
    st.markdown(
        f"""
        <div class="vf-topbar">
            <div class="vf-brand">
                <div class="vf-brand-icon">{icon_html}</div>
                <div>
                    <div class="vf-eyebrow">Komdigi Fact-Check Intelligence</div>
                    <div class="vf-brand-title" role="heading" aria-level="1">VeriFakta Analytics</div>
                    <div class="vf-brand-sub">Deteksi Klaim Berita Hoaks Berbahasa Indonesia &middot; Bidirectional LSTM</div>
                </div>
            </div>
            <div class="vf-status-pill">
                <span class="vf-status-dot" aria-hidden="true"></span>
                <span>BiLSTM v2 &middot; {acc_str} &middot; {archive_str}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    active_page = st.segmented_control(
        "Navigasi Utama",
        options=["Verifikasi Berita", "Performa Model", "Eksplorasi Dataset"],
        default="Verifikasi Berita",
        label_visibility="collapsed",
        key="main_nav",
    )
    return active_page or "Verifikasi Berita"


def render_sidebar(metrics: dict | None, active_page: str = "Verifikasi Berita") -> tuple[float, float, bool]:
    st.sidebar.markdown(
        f'<div class="vf-section-head">{svg_icon("sliders", 16, "currentColor")}'
        '<span class="vf-section-title" role="heading" aria-level="2">Kalibrasi Deteksi</span></div>',
        unsafe_allow_html=True,
    )
    if active_page != "Verifikasi Berita":
        st.sidebar.caption("Pengaturan di bawah berlaku pada halaman **Verifikasi Berita**.")
    threshold = st.sidebar.slider(
        "Ambang Batas Hoaks",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Turunkan agar lebih ketat menyaring hoaks; naikkan untuk menekan alarm palsu.",
    )
    margin = st.sidebar.slider(
        "Zona Perlu Tinjauan (±)",
        min_value=0.00,
        max_value=0.25,
        value=0.10,
        step=0.05,
        help="Rentang skor di sekitar ambang batas yang ditandai perlu verifikasi manual.",
    )

    with st.sidebar.expander("Opsi Preprocessing", expanded=False):
        use_clean = st.checkbox(
            "Normalisasi Teks Otomatis",
            value=True,
            help="Menghapus URL, mention, nomor telepon, dan tanda baca sebelum inferensi.",
        )

    st.sidebar.markdown("<br>", unsafe_allow_html=True)
    st.sidebar.markdown(
        f'<div class="vf-section-head">{svg_icon("layers", 16, "currentColor")}'
        '<span class="vf-section-title" role="heading" aria-level="2">Spesifikasi Model</span></div>',
        unsafe_allow_html=True,
    )
    if metrics:
        info = metrics["model_info"]
        st.sidebar.markdown(
            f"""
            <table class="vf-spec-table" aria-label="Spesifikasi Model BiLSTM">
                <tr><th scope="row">Arsitektur</th><td>BiLSTM + Embedding</td></tr>
                <tr><th scope="row">Parameter</th><td>{info['total_params']:,}</td></tr>
                <tr><th scope="row">Kosakata</th><td>{info['max_tokens']:,} token</td></tr>
                <tr><th scope="row">Panjang Maks.</th><td>{info['max_seq_len']} token</td></tr>
                <tr><th scope="row">Best Epoch</th><td>Epoch {info['best_epoch']}</td></tr>
                <tr><th scope="row">ROC-AUC</th><td>{metrics['test_evaluation']['roc_auc']:.4f}</td></tr>
            </table>
            """,
            unsafe_allow_html=True,
        )

    st.sidebar.markdown(
        """
        <div class="vf-palette-wrap">
            Proporsi Warna 60-30-10
            <div class="vf-palette-bar" aria-hidden="true">
                <div class="vf-palette-60"></div>
                <div class="vf-palette-30"></div>
                <div class="vf-palette-10"></div>
            </div>
            Ubah tema lewat ikon <b>&vellip;</b> di kanan atas (System / Light / Dark).
        </div>
        """,
        unsafe_allow_html=True,
    )
    return threshold, margin, use_clean


def set_sample_text(text: str) -> None:
    st.session_state["input_news_text"] = text


def render_single_verification(
    model: keras.Model,
    vocab_set: set[str],
    threshold: float,
    margin: float,
    use_clean: bool,
    t: dict,
) -> None:
    if "input_news_text" not in st.session_state:
        st.session_state["input_news_text"] = PRESET_SAMPLES["Klaim Bantuan Dana"]

    with st.container(border=True):
        raw_input = st.text_area(
            "Masukkan judul atau narasi berita",
            key="input_news_text",
            height=105,
            placeholder="Tempel judul atau isi pesan yang ingin diverifikasi...",
        )
        act1, act2, _ = st.columns([1.2, 0.9, 3.5])
        act1.button("Periksa", type="primary", width="stretch", icon=":material/search:")
        act2.button("Bersihkan", width="stretch", on_click=set_sample_text, args=("",))

        st.markdown('<div class="vf-hint-label">Contoh Cepat</div>', unsafe_allow_html=True)
        ex_cols = st.columns([1.15, 1.15, 1.15, 2.0])
        for idx, (label, sample_txt) in enumerate(PRESET_SAMPLES.items()):
            ex_cols[idx].button(
                label,
                width="stretch",
                on_click=set_sample_text,
                args=(sample_txt,),
            )

    cleaned = clean_text(raw_input) if use_clean else raw_input.strip().lower()
    tokens = cleaned.split()
    if not tokens:
        st.info("Ketik teks berita atau pilih salah satu contoh cepat di atas untuk memulai analisis.")
        return

    prefix_str = "beredar video di media sosial yang mengklaim bahwa "
    if cleaned.startswith(("beredar ", "viral ", "tersebar ")):
        alt_text = re.sub(
            r"^(?:beredar|viral|tersebar).*?\b(?:bahwa|mengklaim|mengeklaim|menyatakan)\s+",
            "",
            cleaned,
        ).strip() or cleaned
        alt_label = "Tanpa prefiks medsos"
    else:
        alt_text = prefix_str + cleaned
        alt_label = "Dengan prefiks medsos"

    with st.spinner("Menganalisis teks..."):
        main_prepared = cleaned if use_clean else raw_input.strip()
        probs_pair = _cached_predict_tuple(model, (main_prepared or "kosong", alt_text))
    prob = float(probs_pair[0])
    alt_prob = float(probs_pair[1])
    conf = (prob if prob >= threshold else 1.0 - prob) * 100.0
    verdict = classify_verdict(prob, threshold, margin)
    eval_len = min(len(tokens), 120)
    known_cnt = sum(1 for tok in tokens[:120] if tok in vocab_set)
    vocab_cov = (known_cnt / eval_len * 100.0) if eval_len else 0.0

    col_left, col_right = st.columns([1.35, 1.0], gap="medium")

    with col_left:
        with st.container(border=True):
            v_icon = svg_icon(verdict["icon"], size=22, color="currentColor")
            st.markdown(
                f"""
                <div class="vf-verdict vf-verdict--{verdict['variant']}">
                    <div style="margin-top:2px;">{v_icon}</div>
                    <div>
                        <div class="vf-verdict-title">{verdict['title']}</div>
                        <div class="vf-verdict-meta">
                            Probabilitas Hoaks <b>{prob*100:.1f}%</b> &middot; Keyakinan <b>{conf:.1f}%</b>
                        </div>
                        <div class="vf-verdict-advice">{verdict['advice']}</div>
                    </div>
                </div>
                <div class="vf-stat-strip">
                    <div class="vf-stat-item">
                        <div class="vf-stat-k">Probabilitas</div>
                        <div class="vf-stat-v">{prob*100:.1f}%</div>
                        <div class="vf-stat-sub">Ambang {threshold*100:.0f}%</div>
                    </div>
                    <div class="vf-stat-item">
                        <div class="vf-stat-k">Kosakata Dikenal</div>
                        <div class="vf-stat-v">{vocab_cov:.0f}%</div>
                        <div class="vf-stat-sub">{known_cnt}/{eval_len} token</div>
                    </div>
                    <div class="vf-stat-item">
                        <div class="vf-stat-k">Panjang Teks</div>
                        <div class="vf-stat-v">{len(tokens)}</div>
                        <div class="vf-stat-sub">Maks. 120 token</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if len(tokens) < 5:
                st.caption("Catatan: Kalimat sangat pendek (< 5 kata) cenderung kurang stabil.")
            elif len(tokens) > 120:
                st.caption(f"Catatan: Hanya 120 kata pertama dari {len(tokens)} kata yang diproses model.")

    with col_right:
        with st.container(border=True):
            section_heading("activity", "Meter Risiko & Uji Prefiks")
            st.markdown(render_risk_meter_html(prob, threshold, margin), unsafe_allow_html=True)

            delta_p = (alt_prob - prob) * 100.0
            st.markdown(
                f"""
                <div class="vf-compare-row">
                    <span>Simulasi <b>{alt_label}</b></span>
                    <span class="vf-compare-val">{alt_prob*100:.1f}% ({delta_p:+.1f} pp)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption("Memeriksa konsistensi prediksi ketika awalan 'Beredar video...' ditambah atau dihapus.")

    with st.expander(f"Detail Kosakata & Kontribusi Kata ({known_cnt}/{eval_len} token dikenal)", expanded=False):
        c_tok, c_imp = st.columns([1.0, 1.2], gap="medium")
        with c_tok:
            st.markdown("**Tokenisasi Input** (netral = dikenal model, merah = tidak dikenal)")
            st.markdown(render_token_badges(tokens, vocab_set), unsafe_allow_html=True)
            if use_clean and cleaned != raw_input.strip().lower():
                st.caption(f"Teks ternormalisasi: {cleaned}")
        with c_imp:
            impacts = compute_token_sensitivity(model, tokens, prob)
            if impacts:
                imp_df = pd.DataFrame(impacts, columns=["Kata", "Pengaruh"]).iloc[::-1]
                bar_colors = [t["hoax"] if v > 0 else t["fact"] for v in imp_df["Pengaruh"]]
                fig_imp = go.Figure(
                    go.Bar(
                        x=imp_df["Pengaruh"],
                        y=imp_df["Kata"],
                        orientation="h",
                        marker_color=bar_colors,
                        hovertemplate="<b>%{y}</b>: %{x:+.4f}<extra></extra>",
                    )
                )
                apply_editorial_layout(
                    fig_imp,
                    t,
                    title="Kontribusi Kata (Leave-One-Out)",
                    height=max(240, len(imp_df) * 28 + 65),
                    show_legend=False,
                    xaxis_title="Perubahan skor jika kata dihapus (+ ke Hoaks, - ke Fakta)",
                )
                fig_imp.add_vline(x=0, line_color=t["border"], line_width=1.2)
                st.plotly_chart(fig_imp, width="stretch")
            else:
                st.info("Teks minimal membutuhkan 2 kata untuk analisis kontribusi Leave-One-Out.")


def _read_uploaded_csv(uploaded) -> pd.DataFrame:
    """Read uploaded CSV safely with delimiter and encoding fallbacks."""
    raw_bytes = uploaded.getvalue()
    if not raw_bytes.strip():
        raise ValueError("File CSV kosong.")
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(pd.io.common.BytesIO(raw_bytes), sep=None, engine="python", encoding=enc)
        except Exception as exc:
            last_err = exc
    raise ValueError(f"Format CSV tidak dapat dibaca ({last_err}).")


def render_batch_verification(
    model: keras.Model,
    threshold: float,
    margin: float,
    use_clean: bool,
    t: dict,
) -> None:
    with st.container(border=True):
        u_col, b_col, r_col = st.columns([2.4, 1.1, 0.7], vertical_alignment="bottom")
        uploaded = u_col.file_uploader("Unggah file CSV berisi daftar teks berita", type=["csv"])
        load_sample = b_col.button("Muat 30 Sampel Uji", width="stretch", icon=":material/table_view:")
        reset_batch = r_col.button("Reset", width="stretch")

    if reset_batch:
        st.session_state.pop("batch_demo_df", None)
    if load_sample:
        test_df = load_processed_split("test")
        if test_df is not None:
            demo = test_df.sample(min(30, len(test_df)), random_state=42).reset_index(drop=True)
            demo["label_aktual"] = demo["label"].map({0: "Fakta", 1: "Hoaks"})
            st.session_state["batch_demo_df"] = demo[["text", "label_aktual"]]

    batch_df: pd.DataFrame | None = None
    text_col = "text"
    if uploaded is not None:
        try:
            batch_df = _read_uploaded_csv(uploaded)
        except ValueError as exc:
            st.error(f"Gagal membaca file CSV: {exc} Pastikan file berformat CSV valid (pemisah koma atau titik koma) dan memiliki header kolom.")
            return
        if batch_df.empty or len(batch_df.columns) == 0:
            st.warning("File CSV tidak memiliki baris data atau kolom yang dapat diproses.")
            return
        text_col = st.selectbox("Kolom berisi teks berita", options=list(batch_df.columns))
    elif "batch_demo_df" in st.session_state:
        batch_df = st.session_state["batch_demo_df"]

    if batch_df is None or batch_df.empty:
        st.info("Unggah file CSV atau klik 'Muat 30 Sampel Uji' untuk melakukan verifikasi massal.")
        return

    raw_texts = batch_df[text_col].fillna("").astype(str).str.strip()
    valid_mask = raw_texts.str.len() > 0
    skipped_count = int((~valid_mask).sum())
    if not valid_mask.any():
        st.warning(f"Kolom `{text_col}` tidak memiliki teks yang dapat dianalisis (semua baris kosong).")
        return
    if skipped_count > 0:
        st.info(f"{skipped_count} baris kosong pada kolom `{text_col}` dilewati dari proses klasifikasi.")

    valid_df = batch_df.loc[valid_mask].copy()
    probs = predict_texts(model, raw_texts.loc[valid_mask].tolist(), use_clean=use_clean)
    low = max(0.0, threshold - margin)
    high = min(1.0, threshold + margin)
    res_df = valid_df.copy()
    res_df["probabilitas_hoaks"] = np.round(probs, 4)
    res_df["prediksi"] = np.where(
        probs >= high,
        "Hoaks",
        np.where(probs <= low, "Fakta", "Perlu Tinjauan"),
    )
    res_df["keyakinan"] = np.round(np.where(probs >= threshold, probs, 1.0 - probs) * 100.0, 1)

    n_total = len(res_df)
    n_hoax = int((res_df["prediksi"] == "Hoaks").sum())
    n_fact = int((res_df["prediksi"] == "Fakta").sum())
    n_warn = int((res_df["prediksi"] == "Perlu Tinjauan").sum())
    avg_conf = float(res_df["keyakinan"].mean())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Dianalisis", f"{n_total:,}", f"{n_warn:,} perlu tinjauan" if n_warn else None, delta_color="off", delta_arrow="off", border=True)
    k2.metric("Terindikasi Hoaks", f"{n_hoax:,}", f"{n_hoax/n_total*100:.1f}%", delta_color="off", delta_arrow="off", border=True)
    k3.metric("Valid / Fakta", f"{n_fact:,}", f"{n_fact/n_total*100:.1f}%", delta_color="off", delta_arrow="off", border=True)
    k4.metric("Rata-rata Keyakinan", f"{avg_conf:.1f}%", border=True)

    batch_color_map = {"Hoaks": t["hoax"], "Fakta": t["fact"], "Perlu Tinjauan": t["warn"]}
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            counts = res_df["prediksi"].value_counts().reset_index()
            counts.columns = ["Prediksi", "Jumlah"]
            fig_pie = px.pie(
                counts,
                names="Prediksi",
                values="Jumlah",
                hole=0.60,
                color="Prediksi",
                color_discrete_map=batch_color_map,
            )
            apply_editorial_layout(fig_pie, t, title="Proporsi Klasifikasi Batch", height=300)
            st.plotly_chart(fig_pie, width="stretch")

    with c2:
        with st.container(border=True):
            fig_hist = px.histogram(
                res_df,
                x="probabilitas_hoaks",
                color="prediksi",
                nbins=16,
                color_discrete_map=batch_color_map,
            )
            apply_editorial_layout(
                fig_hist,
                t,
                title="Sebaran Skor Probabilitas Batch",
                height=300,
                xaxis_title="Probabilitas Hoaks",
                yaxis_title="Jumlah Teks",
            )
            fig_hist.add_vline(x=threshold, line_dash="dash", line_color=t["text"])
            st.plotly_chart(fig_hist, width="stretch")

    with st.container(border=True):
        f_col, d_col = st.columns([2, 1], vertical_alignment="center")
        filter_pred = f_col.segmented_control(
            "Filter hasil",
            options=["Semua", "Hoaks", "Perlu Tinjauan", "Fakta"],
            default="Semua",
            label_visibility="collapsed",
        )
        view_df = res_df if filter_pred in (None, "Semua") else res_df[res_df["prediksi"] == filter_pred]
        d_col.download_button(
            "Unduh Hasil CSV",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name="hasil_verifikasi_hoaks.csv",
            mime="text/csv",
            width="stretch",
            icon=":material/download:",
        )
        st.dataframe(
            view_df,
            width="stretch",
            hide_index=True,
            height=300,
            column_config={
                "probabilitas_hoaks": st.column_config.ProgressColumn(
                    "Skor Hoaks",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
                "keyakinan": st.column_config.NumberColumn("Keyakinan (%)", format="%.1f%%"),
            },
        )


def render_page_verification(
    model: keras.Model,
    vocab_set: set[str],
    threshold: float,
    margin: float,
    use_clean: bool,
    t: dict,
) -> None:
    tab_single, tab_batch = st.tabs(["Teks Tunggal", "Batch CSV"])
    with tab_single:
        render_single_verification(model, vocab_set, threshold, margin, use_clean, t)
    with tab_batch:
        render_batch_verification(model, threshold, margin, use_clean, t)


def render_page_evaluation(metrics: dict | None, t: dict) -> None:
    if not metrics:
        st.warning("File models/model_metrics.json belum tersedia. Jalankan python train_model.py terlebih dahulu.")
        return

    te = metrics["test_evaluation"]
    pr = metrics["prefixed_test_evaluation"]
    v1 = metrics.get("v1_baseline_comparison")
    hist = metrics["history"]

    k1, k2, k3, k4 = st.columns(4)
    if v1:
        k1.metric(
            "Akurasi Uji (Clean)",
            f"{te['accuracy']*100:.2f}%",
            f"{(te['accuracy']-v1['accuracy'])*100:+.2f}% vs v1",
            border=True,
        )
        k2.metric("F1-Score", f"{te['f1']:.4f}", f"{te['f1']-v1['f1']:+.4f} vs v1", border=True)
        k3.metric("ROC-AUC", f"{te['roc_auc']:.4f}", f"{te['roc_auc']-v1['roc_auc']:+.4f} vs v1", border=True)
        k4.metric(
            "Ketahanan Prefiks",
            f"{pr['accuracy']*100:.2f}%",
            f"{(pr['accuracy']-v1['prefixed_accuracy'])*100:+.2f}% vs v1",
            border=True,
        )
    else:
        k1.metric("Akurasi Uji (Clean)", f"{te['accuracy']*100:.2f}%", border=True)
        k2.metric("F1-Score", f"{te['f1']:.4f}", border=True)
        k3.metric("ROC-AUC", f"{te['roc_auc']:.4f}", border=True)
        k4.metric("Ketahanan Prefiks", f"{pr['accuracy']*100:.2f}%", border=True)

    r1_c1, r1_c2 = st.columns(2, gap="medium")
    with r1_c1:
        with st.container(border=True):
            section_heading("activity", "Riwayat Pelatihan Model")
            epochs_x = list(range(1, len(hist["loss"]) + 1))
            best_ep = metrics["model_info"]["best_epoch"]
            fig_hist = make_subplots(rows=1, cols=2, subplot_titles=("Akurasi per Epoch", "Loss per Epoch"), horizontal_spacing=0.12)
            fig_hist.add_trace(go.Scatter(x=epochs_x, y=hist["accuracy"], mode="lines+markers", name="Train", line=dict(color=t["accent"], width=2.2)), row=1, col=1)
            fig_hist.add_trace(go.Scatter(x=epochs_x, y=hist["val_accuracy"], mode="lines+markers", name="Validation", line=dict(color=t["secondary_series"], width=2, dash="dot")), row=1, col=1)
            fig_hist.add_trace(go.Scatter(x=epochs_x, y=hist["loss"], mode="lines+markers", name="Train Loss", showlegend=False, line=dict(color=t["accent"], width=2.2)), row=1, col=2)
            fig_hist.add_trace(go.Scatter(x=epochs_x, y=hist["val_loss"], mode="lines+markers", name="Val Loss", showlegend=False, line=dict(color=t["secondary_series"], width=2, dash="dot")), row=1, col=2)
            fig_hist.add_vline(x=best_ep, line_dash="dash", line_color=t["fact"], row=1, col=1)
            fig_hist.add_vline(x=best_ep, line_dash="dash", line_color=t["fact"], annotation_text=f"Best Ep {best_ep}", row=1, col=2)
            apply_editorial_layout(fig_hist, t, height=320, legend_bottom=True)
            st.plotly_chart(fig_hist, width="stretch")

    with r1_c2:
        with st.container(border=True):
            section_heading("layers", "Akurasi per Panjang Kalimat (v1 vs v2)")
            len_bins = ["4-10", "11-15", "16-25", "26-40", "41+"]
            v2_by_len = te["by_length"]
            rows_len = []
            for b in len_bins:
                rows_len.append({"Rentang Kata": b, "Seri": "v2 Fakta", "Akurasi (%)": v2_by_len[f"label_0_{b}"]["accuracy"] * 100})
                rows_len.append({"Rentang Kata": b, "Seri": "v2 Hoaks", "Akurasi (%)": v2_by_len[f"label_1_{b}"]["accuracy"] * 100})
                if v1 and f"label_0_{b}" in v1["by_length"]:
                    rows_len.append({"Rentang Kata": b, "Seri": "v1 Lama (Fakta)", "Akurasi (%)": v1["by_length"][f"label_0_{b}"]["accuracy"] * 100})
            fig_len = px.bar(
                pd.DataFrame(rows_len),
                x="Rentang Kata",
                y="Akurasi (%)",
                color="Seri",
                barmode="group",
                color_discrete_map={
                    "v2 Fakta": t["fact"],
                    "v2 Hoaks": t["hoax"],
                    "v1 Lama (Fakta)": t["muted"],
                },
            )
            apply_editorial_layout(fig_len, t, height=320, legend_bottom=True, yaxis_title="Akurasi (%)")
            fig_len.update_yaxes(range=[0, 105])
            st.plotly_chart(fig_len, width="stretch")

    r2_c1, r2_c2 = st.columns([1, 1.25], gap="medium")
    with r2_c1:
        with st.container(border=True):
            cm = np.array(te["confusion_matrix"])
            cm_labels = ["Fakta (0)", "Hoaks (1)"]
            fig_cm = px.imshow(
                cm,
                x=cm_labels,
                y=cm_labels,
                text_auto=True,
                color_continuous_scale=t["cm_scale"],
                labels={"x": "Prediksi Model", "y": "Label Aktual"},
            )
            apply_editorial_layout(fig_cm, t, title="Confusion Matrix (Test Set)", height=340, show_legend=False)
            fig_cm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_cm, width="stretch")

    with r2_c2:
        with st.container(border=True):
            sub_chart = st.segmented_control(
                "Grafik Diagnostik",
                options=["Kurva ROC-AUC", "Distribusi Skor Test Set"],
                default="Kurva ROC-AUC",
                label_visibility="collapsed",
            )
            if sub_chart == "Distribusi Skor Test Set":
                ph = te["prob_histogram"]
                centers = [(ph["bin_edges"][i] + ph["bin_edges"][i + 1]) / 2 for i in range(len(ph["fakta_counts"]))]
                fig_ph = go.Figure()
                fig_ph.add_trace(go.Bar(x=centers, y=ph["fakta_counts"], name="Fakta Aktual", marker_color=t["fact"], opacity=0.78))
                fig_ph.add_trace(go.Bar(x=centers, y=ph["hoaks_counts"], name="Hoaks Aktual", marker_color=t["hoax"], opacity=0.78))
                apply_editorial_layout(
                    fig_ph,
                    t,
                    title="Sebaran Probabilitas pada Test Set",
                    height=290,
                    xaxis_title="Skor Probabilitas Hoaks",
                    yaxis_title="Jumlah Sampel",
                )
                fig_ph.update_layout(barmode="overlay")
                st.plotly_chart(fig_ph, width="stretch")
            else:
                roc = te["roc_curve"]
                fig_roc = go.Figure()
                fig_roc.add_trace(
                    go.Scatter(
                        x=roc["fpr"],
                        y=roc["tpr"],
                        mode="lines",
                        name=f"BiLSTM v2 (AUC = {te['roc_auc']:.4f})",
                        line=dict(color=t["accent"], width=2.5),
                    )
                )
                fig_roc.add_trace(
                    go.Scatter(
                        x=[0, 1],
                        y=[0, 1],
                        mode="lines",
                        name="Random Baseline",
                        line=dict(color=t["border"], dash="dash"),
                    )
                )
                apply_editorial_layout(
                    fig_roc,
                    t,
                    title="Receiver Operating Characteristic (ROC)",
                    height=290,
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                )
                st.plotly_chart(fig_roc, width="stretch")

    with st.container(border=True):
        detail_tab = st.segmented_control(
            "Detail Evaluasi",
            options=["Uji Adversarial Prefiks", "Inspeksi Kesalahan"],
            default="Uji Adversarial Prefiks",
            label_visibility="collapsed",
        )
        if detail_tab == "Inspeksi Kesalahan":
            err_kind = st.radio(
                "Jenis kesalahan",
                options=["False Positive (Fakta diprediksi Hoaks)", "False Negative (Hoaks diprediksi Fakta)"],
                horizontal=True,
                label_visibility="collapsed",
            )
            err_key = "false_positives" if err_kind.startswith("False Positive") else "false_negatives"
            err_df = pd.DataFrame(te[err_key]).rename(
                columns={"text": "Teks Sampel", "wc": "Jumlah Kata", "prob": "Skor Hoaks"}
            )
            st.dataframe(
                err_df,
                width="stretch",
                hide_index=True,
                column_config={"Skor Hoaks": st.column_config.ProgressColumn("Skor Hoaks", min_value=0.0, max_value=1.0, format="%.2f")},
            )
        else:
            adv_df = pd.DataFrame(metrics["adversarial_stress_test"])
            adv_df["Target"] = adv_df["expected_label"].map({0: "Fakta", 1: "Hoaks"})
            adv_df["Prediksi"] = adv_df["predicted_label"].map({0: "Fakta", 1: "Hoaks"})
            adv_df["Status"] = adv_df["is_correct"].map({True: "Sesuai", False: "Melenceng"})
            st.dataframe(
                adv_df[["kategori", "Status", "Target", "Prediksi", "hoax_probability", "text"]].rename(
                    columns={"kategori": "Skenario Uji", "hoax_probability": "Skor Hoaks", "text": "Teks Uji"}
                ),
                width="stretch",
                hide_index=True,
                column_config={"Skor Hoaks": st.column_config.ProgressColumn("Skor Hoaks", min_value=0.0, max_value=1.0, format="%.2f")},
            )


def render_page_eda(t: dict) -> None:
    df_raw = load_raw_komdigi()
    df_train = load_processed_split("train")
    if df_raw is None or df_train is None:
        st.warning("Dataset Komdigi atau data latih olahan tidak ditemukan.")
        return

    valid_dates = df_raw.dropna(subset=["published_dt"]).copy()
    if valid_dates.empty:
        st.warning("Tidak ada data tanggal publikasi yang valid pada arsip Komdigi.")
        return

    min_year = int(valid_dates["published_dt"].dt.year.min())
    max_year = int(valid_dates["published_dt"].dt.year.max())
    all_topics = sorted(valid_dates["topics"].fillna("Tidak Diketahui").unique().tolist())

    with st.container(border=True):
        f1, f2 = st.columns([1.2, 1.5], gap="large")
        if min_year < max_year:
            yr_range = f1.slider("Rentang Tahun Publikasi", min_year, max_year, (min_year, max_year))
        else:
            yr_range = (min_year, max_year)
            f1.text_input("Tahun Publikasi", value=str(min_year), disabled=True)
        sel_topics = f2.multiselect(
            "Filter Topik",
            options=all_topics,
            default=[],
            placeholder="Semua topik (pilih untuk menyaring)",
        )

    filtered = valid_dates[
        (valid_dates["published_dt"].dt.year >= yr_range[0])
        & (valid_dates["published_dt"].dt.year <= yr_range[1])
        & (valid_dates["topics"].fillna("Tidak Diketahui").isin(sel_topics or all_topics))
    ].copy()
    if filtered.empty:
        st.info("Tidak ada artikel Komdigi yang cocok dengan kombinasi rentang tahun dan topik tersebut. Ubah atau kosongkan filter untuk melihat data.")
        return

    monthly = (
        filtered.assign(bulan=filtered["published_dt"].dt.to_period("M").dt.to_timestamp())
        .groupby("bulan")
        .size()
        .reset_index(name="Artikel")
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Artikel Komdigi", f"{len(filtered):,}", f"dari {len(df_raw):,} total", delta_color="off", delta_arrow="off", border=True)
    k2.metric("Sampel Data Latih", f"{len(df_train):,}", "Seimbang 50:50", delta_color="off", delta_arrow="off", border=True)
    k3.metric("Rata-rata Kata (Fakta)", f"{df_train[df_train['label']==0]['word_count'].mean():.1f}", "kata / sampel", delta_color="off", delta_arrow="off", border=True)
    k4.metric("Rata-rata Kata (Hoaks)", f"{df_train[df_train['label']==1]['word_count'].mean():.1f}", "kata / sampel", delta_color="off", delta_arrow="off", border=True)

    c1, c2 = st.columns([1.4, 1], gap="medium")
    with c1:
        with st.container(border=True):
            fig_trend = px.area(monthly, x="bulan", y="Artikel", color_discrete_sequence=[t["accent"]])
            fig_trend.update_traces(fillcolor=t["accent_soft"], line=dict(width=2))
            apply_editorial_layout(fig_trend, t, title="Tren Klarifikasi Hoaks per Bulan", height=330, xaxis_title="Bulan", yaxis_title="Jumlah Artikel", show_legend=False)
            st.plotly_chart(fig_trend, width="stretch")

    with c2:
        with st.container(border=True):
            topics_df = filtered["topics"].fillna("Tidak Diketahui").value_counts().reset_index()
            topics_df.columns = ["Topik", "Jumlah"]
            fig_top = px.bar(
                topics_df,
                x="Jumlah",
                y="Topik",
                orientation="h",
                text="Jumlah",
                color_discrete_sequence=[t["secondary_series"]],
            )
            fig_top.update_traces(textposition="outside", cliponaxis=False)
            apply_editorial_layout(fig_top, t, title="Distribusi Topik Komdigi", height=330, show_legend=False)
            fig_top.update_yaxes(autorange="reversed")
            if not topics_df.empty:
                fig_top.update_xaxes(range=[0, float(topics_df["Jumlah"].max()) * 1.18])
            st.plotly_chart(fig_top, width="stretch")

    section_heading(
        "layers",
        "Distribusi Data Latih Olahan (Keseluruhan)",
        "Statistik korpus latih seimbang; tidak dipengaruhi oleh filter tahun dan topik arsip Komdigi di atas.",
    )
    c3, c4 = st.columns(2, gap="medium")
    with c3:
        with st.container(border=True):
            train_plot = df_train[df_train["word_count"] <= 120].copy()
            train_plot["Kelas"] = train_plot["label"].map({0: "Fakta (0)", 1: "Hoaks (1)"})
            fig_wc = px.histogram(
                train_plot,
                x="word_count",
                color="Kelas",
                nbins=30,
                barmode="overlay",
                opacity=0.68,
                color_discrete_map={"Hoaks (1)": t["hoax"], "Fakta (0)": t["fact"]},
            )
            apply_editorial_layout(fig_wc, t, title="Distribusi Panjang Kata Data Latih", height=340, xaxis_title="Jumlah Kata", yaxis_title="Frekuensi")
            st.plotly_chart(fig_wc, width="stretch")

    with c4:
        with st.container(border=True):
            w_ctrl1, w_ctrl2 = st.columns([1.2, 1], vertical_alignment="center")
            cls_choice = w_ctrl1.segmented_control(
                "Pilih kelas kata",
                options=["Hoaks (1)", "Fakta (0)"],
                default="Hoaks (1)",
                label_visibility="collapsed",
            )
            filter_sw = w_ctrl2.checkbox("Saring stopwords", value=True)
            lbl = 1 if cls_choice != "Fakta (0)" else 0
            bar_color = t["hoax"] if lbl == 1 else t["fact"]

            counter = Counter()
            sample_series = df_train.loc[df_train["label"] == lbl, "text"]
            for txt in sample_series.sample(min(8000, len(sample_series)), random_state=42):
                for tok in txt.split():
                    if len(tok) < 3 or tok.isdigit():
                        continue
                    if filter_sw and tok in ID_STOPWORDS:
                        continue
                    counter[tok] += 1
            words_df = pd.DataFrame(counter.most_common(12), columns=["Kata", "Frekuensi"])
            fig_words = px.bar(
                words_df,
                x="Frekuensi",
                y="Kata",
                orientation="h",
                text="Frekuensi",
                color_discrete_sequence=[bar_color],
            )
            fig_words.update_traces(textposition="outside", cliponaxis=False)
            apply_editorial_layout(fig_words, t, title=f"Kata Dominan pada Kelas {cls_choice or 'Hoaks (1)'}", height=300, show_legend=False)
            fig_words.update_yaxes(autorange="reversed")
            if not words_df.empty:
                fig_words.update_xaxes(range=[0, float(words_df["Frekuensi"].max()) * 1.18])
            st.plotly_chart(fig_words, width="stretch")

    with st.container(border=True):
        section_heading("file_text", "Artikel Klarifikasi Paling Banyak Dilihat", "Berdasarkan data terfilter pada arsip Komdigi.")
        top_viewed = (
            filtered.sort_values("view_count", ascending=False)
            .head(10)[["clean_title", "topics", "published_at", "view_count", "url"]]
            .rename(
                columns={
                    "clean_title": "Judul Artikel",
                    "topics": "Topik",
                    "published_at": "Tanggal Terbit",
                    "view_count": "Dilihat",
                    "url": "Tautan",
                }
            )
        )
        st.dataframe(
            top_viewed,
            width="stretch",
            hide_index=True,
            column_config={
                "Dilihat": st.column_config.NumberColumn("Dilihat", format="%d"),
                "Tautan": st.column_config.LinkColumn("Tautan", display_text="Buka"),
            },
        )


def main() -> None:
    t = get_theme_tokens()
    inject_styles()

    metrics = load_metrics()
    try:
        model, vocab_set = load_model_and_vocab()
    except Exception as exc:
        render_topbar(metrics)
        st.error(
            f"Gagal memuat model BiLSTM (`models/hoax_bilstm_model.keras`): {exc}. "
            "Pastikan file model tersedia dan versi TensorFlow/Keras sesuai."
        )
        st.stop()

    active_page = render_topbar(metrics)
    threshold, margin, use_clean = render_sidebar(metrics, active_page)

    if active_page == "Performa Model":
        render_page_evaluation(metrics, t)
    elif active_page == "Eksplorasi Dataset":
        render_page_eda(t)
    else:
        render_page_verification(model, vocab_set, threshold, margin, use_clean, t)


if __name__ == "__main__":
    main()
