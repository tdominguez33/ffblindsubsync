# -*- coding: utf-8 -*-
"""Base schema for declarative language detection and diacritic profiles."""
from dataclasses import dataclass
from typing import FrozenSet, Pattern, Tuple


@dataclass(frozen=True)
class LanguageProfile:
    """Declarative profile describing a language for detection & diacritic checks.

    Attributes:
        code: ISO 639-1 language code (e.g. ``"es"``, ``"en"``, ``"fr"``).
        distinctive_words: Purely ASCII high-frequency words specific to this
            language (surviving even when all non-ASCII characters are deleted).
        common_words: Broader ASCII stopword set (superset of ``distinctive_words``).
        diacritics: Expected diacritic/special letters (both cases) for this
            language. Leave empty to participate in language disambiguation
            without applying a missing-diacritic penalty.
        min_diacritic_rate: Minimum healthy ratio of ``diacritics`` among all
            alphabetic characters. Rates below this ramp smoothly into a penalty;
            ``0.0`` disables diacritic checking for this language.
        foreign_diacritics: Diacritic letters that do not belong to this
            language and strongly disqualify it when present.
        mangled_words: High-frequency non-words produced specifically when
            accented letters are deleted (e.g. ``"dlares"``, ``"seor"``).
        mangled_suffix_patterns: Regexes matching mangled word endings produced
            by deleting accented letters (e.g. ``-ción`` -> ``-cin``).
    """

    code: str
    distinctive_words: FrozenSet[str]
    common_words: FrozenSet[str]
    diacritics: str = ""
    min_diacritic_rate: float = 0.0
    foreign_diacritics: str = ""
    mangled_words: FrozenSet[str] = frozenset()
    mangled_suffix_patterns: Tuple[Pattern[str], ...] = ()
