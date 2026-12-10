# -*- coding: utf-8 -*-
"""Per-language profile registry for subtitle language & diacritic checks.

To add a new language, create ``ffsubsync/language_profiles/<code>.py`` defining
a ``PROFILE = LanguageProfile(...)`` and register it in ``_BUILTIN_PROFILES``
below.
"""
from typing import Dict, Tuple

from . import de, en, es, fr, it, pt
from .base import LanguageProfile

_BUILTIN_PROFILES: Tuple[LanguageProfile, ...] = (
    es.PROFILE,
    en.PROFILE,
    pt.PROFILE,
    fr.PROFILE,
    it.PROFILE,
    de.PROFILE,
)

LANGUAGE_PROFILES: Dict[str, LanguageProfile] = {
    profile.code: profile for profile in _BUILTIN_PROFILES
}

__all__ = ["LanguageProfile", "LANGUAGE_PROFILES"]
