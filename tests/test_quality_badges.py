# -*- coding: utf-8 -*-
"""Tests for post-sync confidence and subtitle quality scoring (0-100)."""
from datetime import timedelta
import logging
import os

import numpy as np
import pysubs2
import srt

from ffsubsync.aligners import FFTAligner
from ffsubsync.constants import SAMPLE_RATE
from ffsubsync.ffsubsync import make_parser, run
from ffsubsync.generic_subtitles import GenericSubtitle
from ffsubsync.quality import compute_quality_metrics


def _make_irregular_timeline(n: int = 48, seed: int = 42):
    """Build irregular dialogue (start_s, end_s) intervals + binary reference signal."""
    rng = np.random.default_rng(seed)
    intervals = []
    t = 2.0
    for _ in range(n):
        dur = float(rng.uniform(1.2, 2.8))
        gap = float(rng.uniform(1.0, 4.0))
        intervals.append((t, t + dur))
        t += dur + gap
    total_samples = int((t + 5.0) * SAMPLE_RATE)
    ref = np.zeros(total_samples, dtype=np.float64)
    for a, b in intervals:
        ref[int(round(a * SAMPLE_RATE)) : int(round(b * SAMPLE_RATE))] = 1.0
    return ref, intervals


def _cues_from_intervals(intervals, text_fn=None, shift_fn=None):
    cues = []
    for i, (a, b) in enumerate(intervals):
        shift = shift_fn(i, len(intervals)) if shift_fn else 0.0
        dur = max(0.1, b - a)
        # ~12 CPS default comfortable English dialogue
        if text_fn:
            text = text_fn(i, dur)
        else:
            n_chars = max(8, int(round(dur * 12)))
            text = ("Hello there, line %d. " % (i + 1) * 4)[:n_chars].strip()
        sub = srt.Subtitle(
            index=i + 1,
            start=timedelta(seconds=max(0.0, a + shift)),
            end=timedelta(seconds=max(0.05, b + shift)),
            content=text,
        )
        cues.append(GenericSubtitle.wrap_inner_subtitle(sub))
    return cues


def test_perfect_sync_and_clean_subtitles_score_high():
    ref, intervals = _make_irregular_timeline(n=48)
    cues = _cues_from_intervals(intervals)

    q = compute_quality_metrics(
        ref,
        cues,
        sample_rate=SAMPLE_RATE,
        best_peak_snr=18.0,
        best_peak_margin=9.0,
        sync_was_successful=True,
    )

    assert set(q.keys()) == {"reference_kind", "sync", "subtitle"}
    assert q["reference_kind"] == "audio"
    assert set(q["sync"].keys()) == {"score", "metrics"}
    assert set(q["subtitle"].keys()) == {"score", "metrics"}
    assert set(q["sync"]["metrics"].keys()) == {
        "temporal_consistency",
        "overlap_lift",
        "peak_confidence",
        "sync_integrity",
    }
    assert set(q["subtitle"]["metrics"].keys()) == {
        "timeline_coverage",
        "reading_speed",
        "timing_hygiene",
        "text_integrity",
        "line_wrapping",
    }
    assert q["sync"]["score"] >= 90
    assert q["sync"]["metrics"]["temporal_consistency"] >= 95
    assert q["sync"]["metrics"]["overlap_lift"] >= 85
    assert q["subtitle"]["score"] >= 90
    assert q["subtitle"]["metrics"]["timeline_coverage"] >= 95
    assert q["subtitle"]["metrics"]["reading_speed"] >= 90
    assert q["subtitle"]["metrics"]["timing_hygiene"] == 100
    assert q["subtitle"]["metrics"]["text_integrity"] == 100
    assert q["subtitle"]["metrics"]["line_wrapping"] == 100


def test_temporal_inconsistency_and_drift_lower_consistency_score():
    ref, intervals = _make_irregular_timeline(n=48)

    # User's scenario: starts at +0.00s, drifts to +0.20s mid-video, ends at -0.10s.
    def _wobble(i, n):
        frac = i / float(max(1, n - 1))
        if frac < 0.33:
            return 0.0
        if frac < 0.67:
            return 0.20
        return -0.10

    # Stronger linear drift: 0.00s -> +0.80s across the video.
    def _linear_drift(i, n):
        return 0.80 * (i / float(max(1, n - 1)))

    q_perfect = compute_quality_metrics(
        ref,
        _cues_from_intervals(intervals),
        best_peak_snr=15.0,
        best_peak_margin=7.0,
    )
    q_wobble = compute_quality_metrics(
        ref,
        _cues_from_intervals(intervals, shift_fn=_wobble),
        best_peak_snr=15.0,
        best_peak_margin=7.0,
    )
    q_drift = compute_quality_metrics(
        ref,
        _cues_from_intervals(intervals, shift_fn=_linear_drift),
        best_peak_snr=15.0,
        best_peak_margin=7.0,
    )

    c_perf = q_perfect["sync"]["metrics"]["temporal_consistency"]
    c_wobble = q_wobble["sync"]["metrics"]["temporal_consistency"]
    c_drift = q_drift["sync"]["metrics"]["temporal_consistency"]

    assert c_perf >= 95
    assert c_wobble < 75
    assert c_drift <= 45
    assert c_perf > c_wobble > c_drift
    # Bottleneck cap: temporal_consistency < 50 prevents a green (>= 75) sync badge.
    assert q_drift["sync"]["score"] <= 69


def test_bottleneck_cap_prevents_green_badge_when_any_submetric_below_50():
    ref, intervals = _make_irregular_timeline(n=48)

    # Sync: strong overlap & consistency, but weak peak_confidence (< 50) -> capped <= 69.
    q_sync_cap = compute_quality_metrics(
        ref,
        _cues_from_intervals(intervals),
        best_peak_snr=2.5,
        best_peak_margin=0.4,
        sync_was_successful=True,
    )
    assert q_sync_cap["sync"]["metrics"]["peak_confidence"] < 50
    assert q_sync_cap["sync"]["score"] <= 69

    # Subtitle: clean coverage/timing/text, but terrible reading speed (< 50) -> capped <= 69.
    fast_cues = _cues_from_intervals(
        intervals,
        text_fn=lambda i, dur: "A" * max(80, int(dur * 50)),
    )
    q_sub_cap = compute_quality_metrics(ref, fast_cues, best_peak_snr=15.0)
    assert q_sub_cap["subtitle"]["metrics"]["reading_speed"] < 50
    assert q_sub_cap["subtitle"]["score"] <= 69


def test_sparse_audio_vad_plateau_tolerated_while_real_drift_still_caught():
    """Wider subtitle cues over narrower VAD bursts shouldn't false-alarm, but real drift should."""
    _, intervals = _make_irregular_timeline(n=64, seed=99)
    total_samples = int((intervals[-1][1] + 10.0) * SAMPLE_RATE)
    sparse_ref = np.zeros(total_samples, dtype=np.float64)
    rng = np.random.default_rng(123)
    for a, b in intervals:
        # Spoken burst is ~45% of subtitle duration with small natural timing jitter (+/-0.18s)
        dur = b - a
        jitter = float(rng.uniform(-0.18, 0.18))
        va = max(0.0, a + 0.10 * dur + jitter)
        vb = min(total_samples / float(SAMPLE_RATE), va + 0.45 * dur)
        sparse_ref[int(round(va * SAMPLE_RATE)) : int(round(vb * SAMPLE_RATE))] = 1.0

    aligned_cues = _cues_from_intervals(intervals)
    drifting_cues = _cues_from_intervals(
        intervals, shift_fn=lambda i, n: 0.90 * (i / float(max(1, n - 1)))
    )

    q_aligned = compute_quality_metrics(
        sparse_ref, aligned_cues, best_peak_snr=10.0, best_peak_margin=5.0
    )
    q_drifting = compute_quality_metrics(
        sparse_ref, drifting_cues, best_peak_snr=10.0, best_peak_margin=5.0
    )

    assert q_aligned["sync"]["metrics"]["temporal_consistency"] >= 75
    assert q_drifting["sync"]["metrics"]["temporal_consistency"] <= 45


def test_misaligned_and_failed_sync_is_capped():
    ref, intervals = _make_irregular_timeline(n=48)
    # Shift all cues far off-target (+15s).
    bad_cues = _cues_from_intervals(intervals, shift_fn=lambda _i, _n: 15.0)

    q = compute_quality_metrics(
        ref,
        bad_cues,
        best_peak_snr=2.0,
        best_peak_margin=0.3,
        sync_was_successful=False,
    )
    assert q["sync"]["score"] <= 35
    assert q["sync"]["metrics"]["overlap_lift"] <= 20


def test_peak_margin_distinguishes_unique_vs_ambiguous_correlation():
    rng = np.random.default_rng(7)
    unique_ref = (rng.random(4000) > 0.7).astype(float)
    unique_sub = unique_ref[500:3500]
    aligner_u = FFTAligner(max_offset_samples=1000).fit(unique_ref, unique_sub)
    assert aligner_u.best_peak_snr_ is not None and aligner_u.best_peak_snr_ > 10.0
    assert aligner_u.best_peak_margin_ is not None and aligner_u.best_peak_margin_ > 5.0

    # Strictly periodic signal repeats every 400 samples -> competing identical peaks!
    unit = np.zeros(400, dtype=float)
    unit[:100] = 1.0
    periodic = np.tile(unit, 10)
    aligner_p = FFTAligner(max_offset_samples=1200).fit(periodic, periodic[400:3600])
    assert aligner_p.best_peak_margin_ is not None
    assert aligner_p.best_peak_margin_ < aligner_u.best_peak_margin_


def test_subtitle_intrinsic_defects_lower_specific_metrics():
    ref, intervals = _make_irregular_timeline(n=48)

    # 1. Partial coverage (only first 30% of the video).
    partial_cues = _cues_from_intervals(intervals[:14])
    q_partial = compute_quality_metrics(ref, partial_cues, best_peak_snr=12.0)
    assert q_partial["subtitle"]["metrics"]["timeline_coverage"] <= 40
    assert q_partial["subtitle"]["score"] <= 65

    # 2. Extremely fast reading speed (>45 CPS).
    fast_cues = _cues_from_intervals(
        intervals,
        text_fn=lambda i, dur: "A" * max(80, int(dur * 50)),
    )
    q_fast = compute_quality_metrics(ref, fast_cues, best_peak_snr=12.0)
    assert q_fast["subtitle"]["metrics"]["reading_speed"] <= 25

    # 3. Broken encoding / mojibake + empty cues.
    corrupt_cues = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: "Caf\ufffd Ã©l â€œholaâ€" if i % 2 == 0 else "",
    )
    q_corrupt = compute_quality_metrics(ref, corrupt_cues, best_peak_snr=12.0)
    assert q_corrupt["subtitle"]["metrics"]["text_integrity"] <= 30
    assert q_corrupt["subtitle"]["score"] <= 55

    # 4. Overlapping SRT cues + flash durations.
    overlapping = []
    for i, (a, b) in enumerate(intervals):
        sub = srt.Subtitle(
            index=i + 1,
            start=timedelta(seconds=a),
            end=timedelta(seconds=b + 5.0 if i % 2 == 0 else a + 0.15),
            content="Sample subtitle line",
        )
        overlapping.append(GenericSubtitle.wrap_inner_subtitle(sub))
    q_timing = compute_quality_metrics(ref, overlapping, best_peak_snr=12.0)
    assert q_timing["subtitle"]["metrics"]["timing_hygiene"] <= 50


def test_ass_multilayer_simultaneous_events_not_penalized_as_overlaps():
    ref, intervals = _make_irregular_timeline(n=24)
    cues = []
    for i, (a, b) in enumerate(intervals):
        ev_dlg = pysubs2.SSAEvent(
            start=int(a * 1000),
            end=int(b * 1000),
            text="Dialogue line %d" % i,
            style="Default",
            layer=0,
        )
        ev_sign = pysubs2.SSAEvent(
            start=int(a * 1000),
            end=int(b * 1000),
            text="{\\an8}Sign %d" % i,
            style="Signs",
            layer=1,
        )
        cues.append(GenericSubtitle.wrap_inner_subtitle(ev_dlg))
        cues.append(GenericSubtitle.wrap_inner_subtitle(ev_sign))

    q = compute_quality_metrics(ref, cues, sub_format="ass", best_peak_snr=14.0)
    assert q["subtitle"]["metrics"]["timing_hygiene"] == 100


def test_end_to_end_cli_run_populates_quality_and_logs(tmp_path, caplog):
    _, intervals = _make_irregular_timeline(n=36)
    ref_cues = [
        srt.Subtitle(
            index=i + 1,
            start=timedelta(seconds=a),
            end=timedelta(seconds=b),
            content="Reference dialogue number %d." % (i + 1),
        )
        for i, (a, b) in enumerate(intervals)
    ]
    in_cues = [
        srt.Subtitle(
            index=i + 1,
            start=timedelta(seconds=a + 4.5),
            end=timedelta(seconds=b + 4.5),
            content="Input dialogue number %d." % (i + 1),
        )
        for i, (a, b) in enumerate(intervals)
    ]

    ref_path = tmp_path / "ref.srt"
    in_path = tmp_path / "in.srt"
    out_path = tmp_path / "out.srt"
    ref_path.write_text(srt.compose(ref_cues), encoding="utf-8")
    in_path.write_text(srt.compose(in_cues), encoding="utf-8")

    args = make_parser().parse_args(
        [str(ref_path), "-i", str(in_path), "-o", str(out_path)]
    )
    with caplog.at_level(logging.INFO, logger="ffsubsync.ffsubsync"):
        result = run(args)

    assert result["sync_was_successful"] is True
    assert os.path.isfile(out_path)
    q = result["quality"]
    assert q is not None
    assert q["reference_kind"] == "subtitles"
    assert q["sync"]["score"] >= 85
    assert q["subtitle"]["score"] >= 85
    assert any("sync confidence:" in rec.message for rec in caplog.records)
    assert any("subtitle quality:" in rec.message for rec in caplog.records)


_SPANISH_SAMPLE_LINES = [
    "¿Qué pasó con los dólares que teníamos en la caja?",
    "No sé, señor, pero la policía llegó muy rápido anoche.",
    "También me dijo que mañana vamos a tener más información.",
    "Siempre pensé que esta situación iba a ser difícil para todos.",
    "¿Dónde está el teléfono? Quiero llamar a mi compañero ahora.",
    "Hace muchos años que vivimos aquí y nunca vimos algo así.",
    "La verdad es que no tengo ninguna razón para dudar de ella.",
    "Después de la reunión, hablaremos con calma sobre la decisión.",
    "Perdón por llegar tarde, había muchísimo tráfico en la estación.",
    "¿Quién podría creer una historia tan extraña como esa?",
    "Necesitamos un plan mejor antes de que termine la noche.",
    "El último número de la película fue fantástico, ¿no crees?",
]


def _delete_spanish_diacritics(text: str) -> str:
    return "".join(ch for ch in text if ch not in "áéíóúüñÁÉÍÓÚÜÑ¿¡")


def _strip_spanish_accents(text: str) -> str:
    table = str.maketrans(
        "áéíóúüñÁÉÍÓÚÜÑ¿¡",
        "aeiouunAEIOUUN  ",
    )
    return text.translate(table).strip()


def _qmark_spanish_diacritics(text: str) -> str:
    return "".join("?" if ch in "áéíóúüñÁÉÍÓÚÜÑ" else ch for ch in text)


def test_spanish_diacritics_integrity_detects_deleted_and_stripped_accents():
    from ffsubsync.quality import compute_overall_score

    ref, intervals = _make_irregular_timeline(n=36, seed=11)
    clean_cues = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: _SPANISH_SAMPLE_LINES[i % len(_SPANISH_SAMPLE_LINES)],
    )
    deleted_cues = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: _delete_spanish_diacritics(
            _SPANISH_SAMPLE_LINES[i % len(_SPANISH_SAMPLE_LINES)]
        ),
    )
    stripped_cues = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: _strip_spanish_accents(
            _SPANISH_SAMPLE_LINES[i % len(_SPANISH_SAMPLE_LINES)]
        ),
    )
    qmark_cues = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: _qmark_spanish_diacritics(
            _SPANISH_SAMPLE_LINES[i % len(_SPANISH_SAMPLE_LINES)]
        ),
    )

    q_clean = compute_quality_metrics(ref, clean_cues, best_peak_snr=18.0, best_peak_margin=9.0)
    q_deleted = compute_quality_metrics(ref, deleted_cues, best_peak_snr=18.0, best_peak_margin=9.0)
    q_stripped = compute_quality_metrics(ref, stripped_cues, best_peak_snr=18.0, best_peak_margin=9.0)
    q_qmark = compute_quality_metrics(ref, qmark_cues, best_peak_snr=18.0, best_peak_margin=9.0)

    # Clean Spanish keeps full text_integrity and high subtitle quality.
    assert q_clean["subtitle"]["metrics"]["text_integrity"] == 100
    assert q_clean["subtitle"]["score"] >= 85

    # Deleted accented letters ("Dólares" -> "Dlares") are severely penalized.
    assert q_deleted["subtitle"]["metrics"]["text_integrity"] <= 25
    assert q_deleted["subtitle"]["score"] <= 45

    # Mid-word '?' replacements ("D?lares") are also severely penalized.
    assert q_qmark["subtitle"]["metrics"]["text_integrity"] <= 25
    assert q_qmark["subtitle"]["score"] <= 45

    # Plain accent-stripped Spanish ("Dolares") is visibly penalized, less than deletion.
    assert q_stripped["subtitle"]["metrics"]["text_integrity"] <= 50
    assert q_stripped["subtitle"]["score"] <= 72
    assert (
        q_deleted["subtitle"]["metrics"]["text_integrity"]
        < q_stripped["subtitle"]["metrics"]["text_integrity"]
        < q_clean["subtitle"]["metrics"]["text_integrity"]
    )

    # Ranking prefers clean Spanish over stripped or deleted-letter Spanish.
    assert compute_overall_score(q_clean) > compute_overall_score(q_stripped)
    assert compute_overall_score(q_stripped) > compute_overall_score(q_deleted)


def test_spanish_diacritics_all_caps_intact_vs_deleted():
    ref, intervals = _make_irregular_timeline(n=36, seed=13)
    caps_stripped = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: _strip_spanish_accents(
            _SPANISH_SAMPLE_LINES[i % len(_SPANISH_SAMPLE_LINES)]
        ).upper(),
    )
    caps_deleted = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: _delete_spanish_diacritics(
            _SPANISH_SAMPLE_LINES[i % len(_SPANISH_SAMPLE_LINES)]
        ).upper(),
    )

    q_caps_stripped = compute_quality_metrics(ref, caps_stripped, best_peak_snr=16.0)
    q_caps_deleted = compute_quality_metrics(ref, caps_deleted, best_peak_snr=16.0)

    # All-caps with intact letters gets a gentler penalty than mixed-case or deleted letters.
    assert 65 <= q_caps_stripped["subtitle"]["metrics"]["text_integrity"] <= 85
    assert q_caps_deleted["subtitle"]["metrics"]["text_integrity"] <= 35


def test_spanish_diacritics_no_false_positives_on_other_languages_or_short_tracks():
    ref, intervals = _make_irregular_timeline(n=36, seed=17)

    language_samples = {
        "english": [
            "What happened to the dollars we left in the safe last night?",
            "I do not know, sir, but the police arrived very quickly.",
            "We always thought this situation would be difficult for everyone.",
            "Where is the phone? I want to call my partner right now.",
        ],
        "portuguese_ascii": [
            "O que aconteceu com o dinheiro que nos deixamos na caixa ontem?",
            "Eu nao sei, mas voce precisa falar com ele agora mesmo.",
            "Nos sempre achamos que isso seria muito dificil para todos nos.",
            "Obrigado por tudo, vamos fazer uma coisa melhor depois da noite.",
        ],
        "french_ascii": [
            "Qu'est-ce qui s'est passe avec l'argent que nous avons laisse ici?",
            "Je ne sais pas, mais vous devez parler avec lui maintenant.",
            "Nous avons toujours pense que cette situation serait tres difficile.",
            "Merci pour tout, nous allons faire quelque chose de bien ce soir.",
        ],
        "italian_ascii": [
            "Che cosa e successo con i soldi che abbiamo lasciato qui ieri?",
            "Non lo so, ma adesso dobbiamo parlare con loro prima di sera.",
            "Abbiamo sempre pensato che questo momento sarebbe molto difficile.",
            "Grazie mille per tutto, voglio fare qualcosa di buono stasera.",
        ],
        "german_ascii": [
            "Was ist mit dem Geld passiert, das wir gestern hier gelassen haben?",
            "Ich weiss es nicht, aber wir muessen jetzt sofort mit ihm sprechen.",
            "Wir haben immer gedacht, dass diese Situation sehr schwer wird.",
            "Danke fuer alles, wir machen heute Nacht noch etwas Gutes.",
        ],
    }

    for lang, lines in language_samples.items():
        cues = _cues_from_intervals(
            intervals, text_fn=lambda i, _d, _l=lines: _l[i % len(_l)]
        )
        q = compute_quality_metrics(ref, cues, best_peak_snr=16.0)
        assert q["subtitle"]["metrics"]["text_integrity"] == 100, (
            "unexpected diacritic penalty on %s" % lang
        )

    # Short forced/signs Spanish track (< 60 words) should not be penalized.
    short_cues = _cues_from_intervals(
        intervals[:4],
        text_fn=lambda i, _d: ["NUEVA YORK", "TRES DIAS DESPUES", "LA ESTACION", "FIN"][i],
    )
    q_short = compute_quality_metrics(ref, short_cues, best_peak_snr=16.0)
    assert q_short["subtitle"]["metrics"]["text_integrity"] == 100


def test_diacritic_profile_registry_is_extensible_to_other_languages():
    from dataclasses import replace
    from ffsubsync.diacritics import (
        LANGUAGE_PROFILES,
        compute_diacritic_penalty,
    )

    french_clean = [
        "Qu'est-ce qui s'est passé avec l'argent que nous avons laissé ici?",
        "Je ne sais pas, mais vous devez parler avec lui maintenant, très vite.",
        "Nous avons toujours pensé que cette situation serait vraiment difficile.",
        "Merci beaucoup pour tout, nous allons faire quelque chose de génial ce soir.",
    ] * 8
    french_stripped = [
        "Qu'est-ce qui s'est passe avec l'argent que nous avons laisse ici?",
        "Je ne sais pas, mais vous devez parler avec lui maintenant, tres vite.",
        "Nous avons toujours pense que cette situation serait vraiment difficile.",
        "Merci beaucoup pour tout, nous allons faire quelque chose de genial ce soir.",
    ] * 8

    # By default, French profile has diacritic checks disabled (0 penalty).
    assert compute_diacritic_penalty(french_stripped) == 0.0

    # Enabling French only requires populating its LanguageProfile — zero engine changes.
    custom_profiles = dict(LANGUAGE_PROFILES)
    custom_profiles["fr"] = replace(
        LANGUAGE_PROFILES["fr"],
        diacritics="éèêëàâçùûôîïœÉÈÊËÀÂÇÙÛÔÎÏŒ",
        min_diacritic_rate=0.008,
    )
    assert compute_diacritic_penalty(french_clean, profiles=custom_profiles) == 0.0
    assert compute_diacritic_penalty(french_stripped, profiles=custom_profiles) >= 45.0


def test_diacritic_check_handles_nfd_unicode_repeated_names_and_urls():
    import unicodedata
    from ffsubsync.diacritics import compute_diacritic_penalty

    # 1. NFD-decomposed clean Spanish (e.g. macOS exports) must not be penalized.
    nfd_lines = [
        unicodedata.normalize("NFD", line) for line in _SPANISH_SAMPLE_LINES * 3
    ]
    assert compute_diacritic_penalty(nfd_lines) == 0.0

    # 2. A single repeated character name colliding with mangled_words ("Sera" / "Nico")
    #    inside otherwise clean Spanish must not trigger partial-corruption penalty.
    repeated_name_lines = [
        "¡Sera! ¿Dónde estás, Sera? Tenemos que hablar ahora mismo.",
        "Sera me dijo que venía mañana con más información para todos.",
        "¿Alguien vio a Sera? La policía preguntó por ella hace diez minutos.",
        "Sera siempre llega tarde, pero esta vez es una situación muy difícil.",
        "Tranquila, Sera sabe exactamente qué hacer cuando hay problemas así.",
        "Gracias por ayudar a Sera, de verdad te lo agradezco muchísimo.",
    ] * 4
    assert compute_diacritic_penalty(repeated_name_lines) == 0.0

    # 3. URL query strings ("watch?v=1") must not be mistaken for mid-word '?' corruption.
    url_lines = [
        line + " https://example.com/watch?v=123" for line in _SPANISH_SAMPLE_LINES * 3
    ]
    assert compute_diacritic_penalty(url_lines) == 0.0


def test_line_wrapping_penalizes_three_and_four_line_cues():
    from ffsubsync.quality import compute_overall_score

    ref, intervals = _make_irregular_timeline(n=200, seed=31)

    # Clean 1-2 line subtitle scores 100 on line_wrapping.
    clean_cues = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: (
            "Primera línea del diálogo.\nSegunda línea normal."
            if i % 3 == 0
            else "Diálogo normal en una línea."
        ),
    )
    q_clean = compute_quality_metrics(ref, clean_cues, best_peak_snr=18.0, best_peak_margin=9.0)
    assert q_clean["subtitle"]["metrics"]["line_wrapping"] == 100
    assert q_clean["subtitle"]["score"] >= 90

    # Isolated 3-line cue (1/200 = 0.5%) is tolerated without false positives.
    isolated_cues = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: (
            "- Línea uno\n- Línea dos\n- Línea tres"
            if i == 10
            else "Diálogo normal en una línea."
        ),
    )
    q_iso = compute_quality_metrics(ref, isolated_cues, best_peak_snr=18.0, best_peak_margin=9.0)
    assert q_iso["subtitle"]["metrics"]["line_wrapping"] == 100

    # ~6% 3-line awkward cues (e.g. 32-char hard-wrap with short orphan lines) + a couple of 4-line cues.
    def _wrapped_text(i, _d):
        if i % 17 == 0:
            return "Lo juro. Todo lo que dicen que\nhice,\nno recuerdo nada."
        if i == 50:
            return "Diez minutos después,\nun guardia lo escoltó a la\npuerta\nprincipal."
        return "Diálogo normal en una línea."

    wrapped_cues = _cues_from_intervals(intervals, text_fn=_wrapped_text)
    q_wrapped = compute_quality_metrics(
        ref, wrapped_cues, best_peak_snr=18.0, best_peak_margin=9.0
    )
    assert q_wrapped["subtitle"]["metrics"]["line_wrapping"] < 50
    assert q_wrapped["subtitle"]["score"] <= 69
    assert compute_overall_score(q_clean) > compute_overall_score(q_wrapped)

    # Heavy 4-line cues are penalized even more severely than 3-line cues.
    four_line_cues = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: (
            "Línea uno\nLínea dos\nLínea tres\nLínea cuatro"
            if i % 10 == 0
            else "Diálogo normal en una línea."
        ),
    )
    q_four = compute_quality_metrics(
        ref, four_line_cues, best_peak_snr=18.0, best_peak_margin=9.0
    )
    assert q_four["subtitle"]["metrics"]["line_wrapping"] <= 20
    assert q_four["subtitle"]["score"] <= 45


def test_line_wrapping_handles_html_br_ass_breaks_and_ignores_tags():
    ref, intervals = _make_irregular_timeline(n=60, seed=37)

    # HTML <br> and ASS \N count as line breaks; {\an8} / <i> tags and drawings do not add lines.
    html_three_lines = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: (
            "<i>Primera línea</i><br>segunda<br/>tercera"
            if i % 5 == 0
            else "<i>Una línea limpia</i>"
        ),
    )
    q_html = compute_quality_metrics(ref, html_three_lines, best_peak_snr=16.0)
    assert q_html["subtitle"]["metrics"]["line_wrapping"] <= 20

    ass_three_lines = []
    for i, (a, b) in enumerate(intervals):
        ev = pysubs2.SSAEvent(
            start=int(a * 1000),
            end=int(b * 1000),
            text=(
                "{\\an8}Primera línea\\Nsegunda\\Ntercera"
                if i % 5 == 0
                else "{\\an8}Primera línea\\Nsegunda línea"
            ),
            style="Default",
        )
        ass_three_lines.append(GenericSubtitle.wrap_inner_subtitle(ev))
    q_ass = compute_quality_metrics(
        ref, ass_three_lines, sub_format="ass", best_peak_snr=16.0
    )
    assert q_ass["subtitle"]["metrics"]["line_wrapping"] <= 20


def test_line_wrapping_ass_drawings_three_speakers_cjk_and_empty_cues():
    ref, intervals = _make_irregular_timeline(n=100, seed=41)

    # Standard {\p1}...{\p0} and {\an7\p1}...{\p0} ASS vector drawings must NOT be penalized
    # as 3-line cues, while {\p0} alone is still treated as normal dialogue.
    ass_drawings = []
    for i, (a, b) in enumerate(intervals):
        if i % 4 == 0:
            text = "{\\p1}m 0 0\\Nl 100 0\\Nl 100 100{\\p0}"
        elif i % 4 == 1:
            text = "{\\an7\\p1}m 0 0\\Nl 100 0\\Nl 100 100\\Nl 0 100{\\p0}"
        else:
            text = "{\\p0}Diálogo limpio\\Nen dos líneas"
        ev = pysubs2.SSAEvent(
            start=int(a * 1000), end=int(b * 1000), text=text, style="Default"
        )
        ass_drawings.append(GenericSubtitle.wrap_inner_subtitle(ev))
    q_draw = compute_quality_metrics(
        ref, ass_drawings, sub_format="ass", best_peak_snr=18.0
    )
    assert q_draw["subtitle"]["metrics"]["line_wrapping"] == 100
    assert q_draw["subtitle"]["metrics"]["text_integrity"] == 100

    # Three-speaker 3-line cues receive lighter penalty than awkward short-orphan 3-line cues.
    three_speakers = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: (
            "- Primera persona habla bastante.\n- Segunda persona responde aquí.\n- Tercera persona interviene."
            if i % 20 == 0
            else "Diálogo normal."
        ),
    )
    awkward_orphan = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: (
            "Todo lo que dicen que pasó ayer\nhice,\nno recuerdo nada."
            if i % 20 == 0
            else "Diálogo normal."
        ),
    )
    q_spk = compute_quality_metrics(ref, three_speakers, best_peak_snr=18.0)
    q_orp = compute_quality_metrics(ref, awkward_orphan, best_peak_snr=18.0)
    assert (
        q_spk["subtitle"]["metrics"]["line_wrapping"]
        > q_orp["subtitle"]["metrics"]["line_wrapping"]
    )

    # Long 3-line CJK cues (>84 effective chars, no short orphan) get lighter penalty than
    # short-orphan 3-line CJK cues.
    cjk_long = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: (
            "これは非常に長い日本語の字幕行一\nこれは非常に長い日本語の字幕行二\nこれは非常に長い日本語の字幕行三"
            if i % 20 == 0
            else "普通の日本語の字幕です。"
        ),
    )
    cjk_orphan = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: (
            "これは非常に長い日本語の字幕行一\nはい\nこれは非常に長い日本語の字幕行三"
            if i % 20 == 0
            else "普通の日本語の字幕です。"
        ),
    )
    q_cjk_long = compute_quality_metrics(ref, cjk_long, best_peak_snr=18.0)
    q_cjk_orp = compute_quality_metrics(ref, cjk_orphan, best_peak_snr=18.0)
    assert (
        q_cjk_long["subtitle"]["metrics"]["line_wrapping"]
        > q_cjk_orp["subtitle"]["metrics"]["line_wrapping"]
    )

    # Empty cue list scores 0; cues whose visible lines are all empty/drawings score 100.
    q_empty = compute_quality_metrics(ref, [], best_peak_snr=18.0)
    assert q_empty["subtitle"]["metrics"]["line_wrapping"] == 0
    only_drawings = _cues_from_intervals(
        intervals[:10],
        text_fn=lambda _i, _d: "{\\p1}m 0 0 l 50 50{\\p0}",
    )
    q_only_draw = compute_quality_metrics(ref, only_drawings, best_peak_snr=18.0)
    assert q_only_draw["subtitle"]["metrics"]["line_wrapping"] == 100

    # Literal '<' on line 1 and '>' on line 3 must NOT collapse intervening lines as an HTML tag.
    angle_bracket_cues = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: (
            "x < 2\nMiddle line\ny > 1" if i % 5 == 0 else "Clean single line."
        ),
    )
    q_angles = compute_quality_metrics(ref, angle_bracket_cues, best_peak_snr=18.0)
    assert q_angles["subtitle"]["metrics"]["line_wrapping"] <= 20

    # ASS tags ending in 'p' + digit (e.g. {\fsp2}) must NOT be misclassified as vector drawings.
    fsp_cues = []
    for i, (a, b) in enumerate(intervals):
        text = (
            "{\\fsp2}Primera línea\\Nsegunda\\Ntercera"
            if i % 5 == 0
            else "{\\fsp2}Una línea limpia"
        )
        ev = pysubs2.SSAEvent(
            start=int(a * 1000), end=int(b * 1000), text=text, style="Default"
        )
        fsp_cues.append(GenericSubtitle.wrap_inner_subtitle(ev))
    q_fsp = compute_quality_metrics(ref, fsp_cues, sub_format="ass", best_peak_snr=18.0)
    assert q_fsp["subtitle"]["metrics"]["line_wrapping"] <= 20

    # 3-line non-speech cues (bracketed SDH sound descriptions filtered by is_speech)
    # are excluded when speech dialogue cues exist.
    dlg_plus_non_speech = _cues_from_intervals(
        intervals,
        text_fn=lambda i, _d: (
            "[música dramática\nsube lentamente\ncon intensidad]"
            if i % 4 == 0
            else "Diálogo limpio en una línea."
        ),
    )
    q_non_speech = compute_quality_metrics(
        ref, dlg_plus_non_speech, best_peak_snr=18.0
    )
    assert q_non_speech["subtitle"]["metrics"]["line_wrapping"] == 100
