"""License plate text normalization, multi-line merging, and Turkish plate validation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

TURKISH_PROVINCES: dict[str, str] = {
    "01": "Adana", "02": "Adıyaman", "03": "Afyonkarahisar", "04": "Ağrı",
    "05": "Amasya", "06": "Ankara", "07": "Antalya", "08": "Artvin",
    "09": "Aydın", "10": "Balıkesir", "11": "Bilecik", "12": "Bingöl",
    "13": "Bitlis", "14": "Bolu", "15": "Burdur", "16": "Bursa",
    "17": "Çanakkale", "18": "Çankırı", "19": "Çorum", "20": "Denizli",
    "21": "Diyarbakır", "22": "Edirne", "23": "Elazığ", "24": "Erzincan",
    "25": "Erzurum", "26": "Eskişehir", "27": "Gaziantep", "28": "Giresun",
    "29": "Gümüşhane", "30": "Hakkari", "31": "Hatay", "32": "Isparta",
    "33": "Mersin", "34": "İstanbul", "35": "İzmir", "36": "Kars",
    "37": "Kastamonu", "38": "Kayseri", "39": "Kırklareli", "40": "Kırşehir",
    "41": "Kocaeli", "42": "Konya", "43": "Kütahya", "44": "Malatya",
    "45": "Manisa", "46": "Kahramanmaraş", "47": "Mardin", "48": "Muğla",
    "49": "Muş", "50": "Nevşehir", "51": "Niğde", "52": "Ordu",
    "53": "Rize", "54": "Sakarya", "55": "Samsun", "56": "Siirt",
    "57": "Sinop", "58": "Sivas", "59": "Tekirdağ", "60": "Tokat",
    "61": "Trabzon", "62": "Tunceli", "63": "Şanlıurfa", "64": "Uşak",
    "65": "Van", "66": "Yozgat", "67": "Zonguldak", "68": "Aksaray",
    "69": "Bayburt", "70": "Karaman", "71": "Kırıkkale", "72": "Batman",
    "73": "Şırnak", "74": "Bartın", "75": "Ardahan", "76": "Iğdır",
    "77": "Yalova", "78": "Karabük", "79": "Kilis", "80": "Osmaniye",
    "81": "Düzce",
}

# Standard Turkish plate formats:
#   2 digits (01-81) + 1..3 letters + 2..5 digits (covers civil, police 'A', official 'TC', etc.)
TR_PLATE_RE = re.compile(r"^(\d{2})\s*([A-Z]{1,3})\s*(\d{2,5})$")

_CHAR_TO_DIGIT = str.maketrans({
    "O": "0", "Q": "0", "D": "0",
    "I": "1", "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
})

_DIGIT_TO_CHAR = str.maketrans({
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
})


@dataclass
class ParsedPlate:
    raw: str
    normalized: str
    is_turkish: bool
    province_code: Optional[str] = None
    province_name: Optional[str] = None


def clean_ocr_token(text: str) -> str:
    """Keep uppercase alphanumerics and hyphens, collapse whitespace."""
    cleaned = re.sub(r"[^A-Za-z0-9\-\s]", " ", text.upper())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def strip_tr_badge(text: str) -> str:
    """Remove leading 'TR' country strip artifact if followed by a Turkish province code."""
    s = clean_ocr_token(text)
    if re.match(r"^TR\s*\d{2}", s):
        s = re.sub(r"^TR\s*", "", s, count=1)
    return s.strip()


def merge_ocr_boxes(ocr_results: Sequence[Tuple[Sequence[Sequence[float]], str, float]]) -> Tuple[str, float]:
    """
    Merge EasyOCR (bbox, text, conf) items into reading order (handles two-line plates).
    Sorts lines top-to-bottom by box center Y, grouping boxes on the same horizontal line.
    """
    valid = []
    for bbox, text, conf in ocr_results:
        txt = clean_ocr_token(text)
        if not txt:
            continue
        ys = [pt[1] for pt in bbox]
        xs = [pt[0] for pt in bbox]
        h = max(ys) - min(ys)
        cy = (min(ys) + max(ys)) / 2.0
        cx = (min(xs) + max(xs)) / 2.0
        valid.append((cy, cx, min(xs), max(1.0, h), txt, float(conf)))

    if not valid:
        return "", 0.0

    # Filter out tiny isolated 'TR' badge token if there are real plate tokens
    if len(valid) > 1:
        filtered = [item for item in valid if item[4] not in {"TR", "T", "R", "TOGG"}]
        if filtered:
            valid = filtered

    valid.sort(key=lambda item: item[0])

    # Cluster into horizontal text lines using half of median token height as tolerance
    heights = sorted(item[3] for item in valid)
    median_h = heights[len(heights) // 2]
    line_tol = median_h * 0.55

    lines: List[List[Tuple[float, float, float, float, str, float]]] = []
    for item in valid:
        if not lines or abs(item[0] - lines[-1][0][0]) > line_tol:
            lines.append([item])
        else:
            lines[-1].append(item)

    merged_parts: List[str] = []
    confs: List[float] = []
    for line in lines:
        line.sort(key=lambda item: item[2])  # left-to-right within line
        for item in line:
            merged_parts.append(item[4])
            confs.append(item[5])

    merged_text = " ".join(merged_parts)
    avg_conf = sum(confs) / len(confs) if confs else 0.0
    return merged_text, avg_conf


def _try_turkish_correction(compact: str) -> Optional[str]:
    """Attempt positional O/0, I/1, B/8 disambiguation for Turkish plates."""
    if len(compact) < 5 or len(compact) > 9:
        return None
    # Province code (first 2 chars) must be digits 01..81
    prov = compact[:2].translate(_CHAR_TO_DIGIT)
    if not prov.isdigit() or prov not in TURKISH_PROVINCES:
        return None

    rest = compact[2:]
    # Find split between 1..3 letters and 2..5 digits
    best = None
    for letter_len in (2, 3, 1):
        if len(rest) <= letter_len:
            continue
        letters_raw = rest[:letter_len]
        digits_raw = rest[letter_len:]
        if not (2 <= len(digits_raw) <= 5):
            continue
        letters = letters_raw.translate(_DIGIT_TO_CHAR)
        digits = digits_raw.translate(_CHAR_TO_DIGIT)
        if letters.isalpha() and digits.isdigit():
            # Prefer matches requiring fewer character substitutions
            edits = sum(a != b for a, b in zip(compact[:2], prov))
            edits += sum(a != b for a, b in zip(letters_raw, letters))
            edits += sum(a != b for a, b in zip(digits_raw, digits))
            cand = f"{prov} {letters} {digits}"
            if best is None or edits < best[0]:
                best = (edits, cand)
    return best[1] if best is not None else None


def normalize_plate_text(text: str) -> str:
    """Normalize OCR string and apply Turkish format disambiguation when applicable."""
    cleaned = strip_tr_badge(text)
    if not cleaned:
        return ""

    # Remove spaces around hyphens like 'UGH - IDK' -> 'UGH-IDK'
    cleaned = re.sub(r"\s*-\s*", "-", cleaned)

    # If OCR preserved 3 space-separated groups, try token-aware Turkish disambiguation first
    tokens = cleaned.split()
    if len(tokens) == 3 and all("-" not in t for t in tokens):
        t0, t1, t2 = tokens
        prov = t0.translate(_CHAR_TO_DIGIT)
        letters = t1.translate(_DIGIT_TO_CHAR)
        digits = t2.translate(_CHAR_TO_DIGIT)
        if (
            len(prov) == 2
            and prov in TURKISH_PROVINCES
            and 1 <= len(letters) <= 3
            and letters.isalpha()
            and 2 <= len(digits) <= 5
            and digits.isdigit()
        ):
            return f"{prov} {letters} {digits}"

    compact = re.sub(r"[\s-]+", "", cleaned)

    # Direct Turkish match first
    m = TR_PLATE_RE.match(compact)
    if m and m.group(1) in TURKISH_PROVINCES:
        return f"{m.group(1)} {m.group(2)} {m.group(3)}"

    # Positional Turkish disambiguation only if string looks close to TR format (starts with 2 digits or 1 digit+ambiguous)
    if re.match(r"^[0-9OQDI]{2}[A-Z0-9]{3,7}$", compact):
        corrected = _try_turkish_correction(compact)
        if corrected:
            return corrected

    return re.sub(r"\s+", " ", cleaned).strip()


def parse_turkish_plate(text: str) -> ParsedPlate:
    """Parse normalized plate text into structured Turkish province metadata if valid."""
    norm = normalize_plate_text(text)
    m = TR_PLATE_RE.match(norm.replace(" ", ""))
    if m and m.group(1) in TURKISH_PROVINCES:
        code = m.group(1)
        return ParsedPlate(
            raw=text,
            normalized=f"{code} {m.group(2)} {m.group(3)}",
            is_turkish=True,
            province_code=code,
            province_name=TURKISH_PROVINCES[code],
        )
    return ParsedPlate(raw=text, normalized=norm, is_turkish=False)


def score_plate_candidate(text: str, ocr_conf: float) -> float:
    """Rank competing preprocessing candidates by OCR confidence and plate-like structure."""
    norm = normalize_plate_text(text)
    if not norm:
        return -1.0

    compact = re.sub(r"[\s-]+", "", norm)
    if len(compact) < 3 or len(compact) > 10:
        return ocr_conf * 0.2

    has_digit = any(ch.isdigit() for ch in compact)
    has_alpha = any(ch.isalpha() for ch in compact)
    score = ocr_conf

    parsed = parse_turkish_plate(norm)
    if parsed.is_turkish:
        score += 0.35
    elif has_digit and has_alpha:
        score += 0.15
    elif has_alpha and not has_digit:
        # Vanity plates like UGH-IDK are possible, but slightly lower prior than mixed alphanumeric
        score += 0.05

    return score
