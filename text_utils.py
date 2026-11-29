"""Shared text normalization and claim/fact extraction helpers for HoaxDetection."""

from __future__ import annotations

import re

# Regex untuk menghapus frasa pembuka template pelaporan Komdigi
REPORTING_PREFIX_REGEX = re.compile(
    r"^(?:kategori\s*[:\-]?\s*(?:disinformasi|hoaks|misinformasi)\s*)?"
    r"(?:penjelasan\s*[:\-]?\s*)?"
    r"(?:telah\s+)?(?:beredar|muncul|tersebar|viral|ditemukan|beredarnya).*?"
    r"(?:(?:yang\s+)?(?:mengeklaim|mengklaim|menyatakan|menyebutkan|menarasikan|"
    r"memperlihatkan|mengabarkan|menginformasikan|mengatasnamakan|"
    r"berisi\s+narasi|dengan\s+narasi|bernarasikan)|isu\s+bahwa|bahwa)\s*"
    r"(?:bahwa|adanya|:\s*“|:\s*\"|:\s*)?\s*",
    re.IGNORECASE | re.DOTALL,
)

# Kata kunci meta-debunking agar kalimat Fakta berisi pernyataan faktual murni
DEBUNKING_KEYWORDS = (
    "klaim tersebut",
    "klaim ini",
    "adalah hoaks",
    "merupakan hoaks",
    "adalah tidak benar",
    "tidak benar",
    "turnbackhoax",
    "cek fakta",
    "mafindo",
    "dilansir dari",
    "dikutip dari",
    "tim pemeriksa",
    "informasi tersebut palsu",
    "kabar tersebut hoaks",
    "kabar bohong",
    "disinformasi",
    "misinformasi",
    "klarifikasi tersebut",
    "tidak terbukti benar",
    "hasil rekayasa",
    "hasil suntingan",
    "hasil editan",
    "proses editing",
    "penyuntingan",
    "karangan fiktif",
    "fiktif belaka",
    "manipulasi",
    "tangkapan layar tersebut",
    "unggahan tersebut",
    "video tersebut",
    "foto tersebut",
    "narasi tersebut",
    "postingan tersebut",
    "link counter",
    "adalah palsu",
    "hoaks",
    "keliru",
    "palsu",
)

# Singkatan umum Bahasa Indonesia agar pemecah kalimat tidak memotong tengah kalimat
_ABBREV_PATTERN = re.compile(
    r"\b(Dr|Drs|Dra|Prof|Ir|H|Hj|Mohd|Muh|Mhd|No|Jl|Ds|Kec|Kab|Prov|"
    r"dkk|dll|dsb|dst|yth|Tbk|PT|CV|UD|RSUD|KPK|RI|S\.H|M\.H|M\.Si|S\.Pd|M\.Pd)\.",
    re.IGNORECASE,
)

_FACT_SPLIT_REGEX = re.compile(
    r"\b(?:faktanya|fakanya|setelah ditelusuri|hasil penelusuran|berdasarkan penelusuran)\b",
    re.IGNORECASE,
)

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


def clean_text(text: str) -> str:
    """Normalize raw Indonesian news text consistently for training and inference."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\[.*?\]", " ", text)
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\+?\d[\d\-\s]{7,}\d", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences_id(text: str) -> list[str]:
    """Split Indonesian paragraph into sentences while protecting abbreviations and initials."""
    if not isinstance(text, str) or not text.strip():
        return []
    placeholder = "<DOT>"
    protected = _ABBREV_PATTERN.sub(lambda m: m.group(0)[:-1] + placeholder, text)
    # Protect single-letter initials like "Johnny G. Plate" or "A. Yani"
    protected = re.sub(r"\b([A-Z])\.", rf"\1{placeholder}", protected)
    # Protect decimal / thousand dots inside digits like "1.063" or "99.8"
    protected = re.sub(r"(\d)\.(\d)", rf"\1{placeholder}\2", protected)

    parts = re.split(r"(?<=[.!?])\s+", protected)
    return [p.replace(placeholder, ".").strip().lstrip(",. ") for p in parts if p.strip()]


def extract_pure_claim(body_text: str) -> str | None:
    """Extract core hoax claim without Komdigi reporting boilerplate."""
    if not isinstance(body_text, str):
        return None
    parts = _FACT_SPLIT_REGEX.split(body_text)
    if len(parts) < 2:
        return None
    raw_claim = parts[0].strip()
    pure_claim = REPORTING_PREFIX_REGEX.sub("", raw_claim).strip()
    pure_claim = re.sub(
        r"^(?:yang\s+)?(?:mengeklaim|mengklaim|menyatakan|menyebutkan|bahwa)\s+",
        "",
        pure_claim,
        flags=re.IGNORECASE,
    ).strip("“”\"' ")
    if len(pure_claim.split()) >= 5:
        return pure_claim
    return None


def extract_pure_facts(body_text: str, excerpt_text: str | None = None) -> list[str]:
    """Extract clean single factual sentences and long factual paragraphs without debunking boilerplate."""
    collected: list[str] = []

    if isinstance(excerpt_text, str):
        ex = excerpt_text.strip()
        if len(ex.split()) >= 6 and not any(kw in ex.lower() for kw in DEBUNKING_KEYWORDS):
            collected.append(ex)

    if isinstance(body_text, str):
        parts = _FACT_SPLIT_REGEX.split(body_text)
        if len(parts) >= 2:
            raw_fact = re.sub(r"link counter.*", "", parts[1], flags=re.IGNORECASE | re.DOTALL).strip()
            kept_sents: list[str] = []
            for sent in split_sentences_id(raw_fact):
                low = sent.lower()
                if any(kw in low for kw in DEBUNKING_KEYWORDS):
                    continue
                if len(sent.split()) >= 5:
                    kept_sents.append(sent)
                    collected.append(sent)
            if len(kept_sents) >= 2:
                joined = " ".join(kept_sents)
                if len(joined.split()) >= 41:
                    collected.append(joined)

    return collected
