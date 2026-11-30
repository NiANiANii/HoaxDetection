"""Kumpulan ikon SVG kustom bergaya editorial (mudah diganti/dikustomisasi)."""

from __future__ import annotations

SVG_ICONS: dict[str, str] = {
    "shield_check": (
        '<path d="M12 2.5L19 5.5V11.5C19 16.3 15.9 20.3 12 21.8C8.1 20.3 5 16.3 5 11.5V5.5L12 2.5Z" '
        'stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/>'
        '<path d="M8.8 12.2L11 14.4L15.4 10" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "shield_alert": (
        '<path d="M12 2.5L19 5.5V11.5C19 16.3 15.9 20.3 12 21.8C8.1 20.3 5 16.3 5 11.5V5.5L12 2.5Z" '
        'stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/>'
        '<path d="M12 8.2V13" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>'
        '<circle cx="12" cy="16.3" r="1" fill="currentColor"/>'
    ),
    "alert_circle": (
        '<circle cx="12" cy="12" r="9" stroke="currentColor" stroke-width="1.8"/>'
        '<path d="M12 8V12.5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>'
        '<circle cx="12" cy="15.8" r="1" fill="currentColor"/>'
    ),
    "activity": (
        '<path d="M3 12H7L9.8 5.5L14.2 18.5L17 12H21" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "layers": (
        '<path d="M12 3L3 7.5L12 12L21 7.5L12 3Z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/>'
        '<path d="M3 12L12 16.5L21 12" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M3 16.5L12 21L21 16.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "file_text": (
        '<path d="M14 3H7C5.9 3 5 3.9 5 5V19C5 20.1 5.9 21 7 21H17C18.1 21 19 20.1 19 19V8L14 3Z" '
        'stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/>'
        '<path d="M14 3V8H19" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/>'
        '<path d="M8.5 13H15.5M8.5 16.5H13.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "sliders": (
        '<path d="M4 7H20M4 17H20" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>'
        '<circle cx="9" cy="7" r="2.2" fill="var(--vf-bg, #FFFFFF)" stroke="currentColor" stroke-width="1.8"/>'
        '<circle cx="15" cy="17" r="2.2" fill="var(--vf-bg, #FFFFFF)" stroke="currentColor" stroke-width="1.8"/>'
    ),
}


def svg_icon(name: str, size: int = 18, color: str = "currentColor") -> str:
    """Return an inline SVG element from the local custom icon set."""
    body = SVG_ICONS.get(name, SVG_ICONS["activity"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" aria-hidden="true" focusable="false" '
        f'style="color:{color};flex-shrink:0;display:inline-block;vertical-align:middle;">'
        f"{body}</svg>"
    )
