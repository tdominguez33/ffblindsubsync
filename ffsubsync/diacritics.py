# -*- coding: utf-8 -*-
"""Extensible, data-driven language detection and diacritic integrity checks.

Detects broken subtitle encodings where diacritic/accented letters were either
stripped (``Dólares`` -> ``Dolares``) or deleted/replaced (``Dólares`` ->
``Dlares`` / ``D?lares``) without any third-party NLP dependencies, so it works
identically across CLI, desktop, and WebAssembly/Pyodide builds.

Language data lives in ``ffsubsync/language_profiles/`` (one file per language);
adding or enabling another language requires no changes here.
"""
import re
import unicodedata
from typing import Mapping, Optional, Sequence, Set, Tuple

from ffsubsync.language_profiles import LANGUAGE_PROFILES, LanguageProfile

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_LATIN_LETTER_RE = re.compile(r"[A-Za-z\u00c0-\u024f]")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
# ASCII '?' replacing a deleted accented letter inside a word (e.g. "D?lares").
_MIDWORD_QMARK_RE = re.compile(r"\b[A-Za-z]+\?[A-Za-z]+\b")

_MIN_WORDS = 60
_MIN_LETTERS = 250
_MIN_LATIN_RATIO = 0.85
_MAX_FOREIGN_DIACRITIC_RATE = 0.005


def _piecewise(x: float, anchors: Sequence[Tuple[float, float]]) -> float:
    if not anchors:
        return 0.0
    if x <= anchors[0][0]:
        return float(anchors[0][1])
    for i in range(1, len(anchors)):
        x0, y0 = anchors[i - 1]
        x1, y1 = anchors[i]
        if x <= x1:
            if x1 == x0:
                return float(y1)
            t = (x - x0) / float(x1 - x0)
            return float(y0 + t * (y1 - y0))
    return float(anchors[-1][1])


def detect_language(
    words: Sequence[str],
    full_text: str,
    total_letters: int,
    *,
    profiles: Optional[Mapping[str, LanguageProfile]] = None,
) -> Optional[LanguageProfile]:
    """Identify the dominant language profile for ``full_text``, or ``None``.

    Detection relies only on ASCII-safe stopwords (so it still succeeds when
    diacritic characters have been stripped or deleted) while checking
    ``foreign_diacritics`` to avoid cross-language confusion.
    """
    n_words = len(words)
    if n_words < _MIN_WORDS or total_letters < _MIN_LETTERS:
        return None

    full_text = unicodedata.normalize("NFC", full_text)
    latin_letters = len(_LATIN_LETTER_RE.findall(full_text))
    if float(latin_letters) / float(total_letters) < _MIN_LATIN_RATIO:
        return None

    active_profiles = profiles if profiles is not None else LANGUAGE_PROFILES
    if not active_profiles:
        return None

    inv_n = 1.0 / float(n_words)
    scored: list = []

    for profile in active_profiles.values():
        if profile.foreign_diacritics:
            foreign_set = frozenset(profile.foreign_diacritics)
            foreign_count = sum(1 for ch in full_text if ch in foreign_set)
            if (
                float(foreign_count) / float(total_letters)
                >= _MAX_FOREIGN_DIACRITIC_RATE
            ):
                continue

        dist_count = 0
        comm_count = 0
        dist_set = profile.distinctive_words
        comm_set = profile.common_words
        for w in words:
            if w in dist_set:
                dist_count += 1
                comm_count += 1
            elif w in comm_set:
                comm_count += 1

        scored.append(
            (
                float(dist_count) * inv_n,
                float(comm_count) * inv_n,
                dist_count,
                profile,
            )
        )

    if not scored:
        return None

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_dist, best_comm, best_dist_count, best_profile = scored[0]
    runner_dist = scored[1][0] if len(scored) > 1 else 0.0
    runner_comm = scored[1][1] if len(scored) > 1 else 0.0

    if (
        best_dist_count < 5
        or best_dist < 0.04
        or best_comm < 0.16
        or best_dist <= runner_dist
        or best_comm < runner_comm * 1.35
    ):
        return None

    return best_profile


def compute_diacritic_penalty(
    clean_texts: Sequence[str],
    *,
    profiles: Optional[Mapping[str, LanguageProfile]] = None,
) -> float:
    """Return a 0-85 penalty when a diacritic-bearing language is missing accents.

    Automatically detects the subtitle language using ``profiles`` (defaulting
    to :data:`LANGUAGE_PROFILES`). If the detected language defines
    ``diacritics`` and ``min_diacritic_rate > 0``, applies a two-tier penalty:

    - **Stripped diacritics** (letters kept, e.g. ``Dolares``): moderate-to-high
      penalty (gentler on all-caps tracks).
    - **Deleted/corrupted accented letters** (e.g. ``Dlares``, ``accin``,
      ``D?lares``): severe penalty matching encoding corruption.
    """
    if not clean_texts:
        return 0.0

    # Normalize to NFC so decomposed Unicode (e.g. macOS NFD 'o' + '\u0301')
    # matches precomposed diacritic sets like 'ó' instead of looking stripped.
    full_text = unicodedata.normalize("NFC", " ".join(clean_texts))
    total_letters = sum(1 for ch in full_text if ch.isalpha())
    if total_letters < _MIN_LETTERS:
        return 0.0

    words = _WORD_RE.findall(full_text.lower())
    profile = detect_language(words, full_text, total_letters, profiles=profiles)
    if profile is None or not profile.diacritics or profile.min_diacritic_rate <= 0.0:
        return 0.0

    diacritic_set = frozenset(profile.diacritics)
    diacritic_count = sum(1 for ch in full_text if ch in diacritic_set)
    diacritic_rate = float(diacritic_count) / float(total_letters)
    floor = float(profile.min_diacritic_rate)

    mangled_words = 0
    distinct_mangled: Set[str] = set()
    if profile.mangled_words or profile.mangled_suffix_patterns:
        for w in words:
            if w in profile.mangled_words or any(
                pat.match(w) is not None for pat in profile.mangled_suffix_patterns
            ):
                mangled_words += 1
                distinct_mangled.add(w)
    text_no_urls = _URL_RE.sub(" ", full_text)
    midword_qmarks = len(_MIDWORD_QMARK_RE.findall(text_no_urls))
    mangled_total = mangled_words + midword_qmarks
    mangled_frac = float(mangled_total) / float(len(words))

    if diacritic_rate >= floor:
        # Healthy overall diacritic rate; still catch partially corrupted files
        # where several distinct words clearly lost accented letters (requiring
        # multiple distinct types avoids false positives on a repeated name).
        if (
            mangled_total >= 5
            and mangled_frac >= 0.015
            and (len(distinct_mangled) >= 3 or midword_qmarks >= 3)
        ):
            return _piecewise(
                mangled_frac,
                [(0.015, 20.0), (0.030, 40.0), (0.050, 55.0)],
            )
        return 0.0

    upper_letters = sum(1 for ch in full_text if ch.isupper())
    is_all_caps = (float(upper_letters) / float(total_letters)) >= 0.85

    if is_all_caps:
        base_pen = _piecewise(
            diacritic_rate,
            [
                (0.0, 25.0),
                (0.25 * floor, 15.0),
                (0.75 * floor, 5.0),
                (floor, 0.0),
            ],
        )
    else:
        base_pen = _piecewise(
            diacritic_rate,
            [
                (0.0, 55.0),
                (0.125 * floor, 46.0),
                (0.375 * floor, 28.0),
                (0.75 * floor, 10.0),
                (floor, 0.0),
            ],
        )

    deleted_pen = 0.0
    if mangled_total >= 3 and (len(distinct_mangled) >= 2 or midword_qmarks >= 2):
        deleted_pen = _piecewise(
            mangled_frac,
            [(0.005, 15.0), (0.015, 30.0), (0.030, 45.0), (0.050, 55.0)],
        )

    return min(85.0, base_pen + deleted_pen)


__all__ = [
    "LanguageProfile",
    "LANGUAGE_PROFILES",
    "detect_language",
    "compute_diacritic_penalty",
]
