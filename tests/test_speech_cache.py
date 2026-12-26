# -*- coding: utf-8 -*-
"""Tests for configurable --speech-output serialization and .npz cache reuse."""
from datetime import timedelta
import logging
import os

import numpy as np
import pytest
import srt

from ffsubsync import ffsubsync
from ffsubsync.constants import SAMPLE_RATE
from ffsubsync.speech_transformers import (
    DeserializeSpeechTransformer,
    VideoSpeechTransformer,
)


def _make_speech_and_srt(
    tmp_path,
    *,
    name: str = "sub.srt",
    start_s: float = 10.0,
    n_cues: int = 40,
    true_offset_s: float = 3.5,
    extra_cues_after_s: float = 0.0,
    seed: int = 7,
):
    rng = np.random.default_rng(seed)
    intervals = []
    t = start_s
    for _ in range(n_cues):
        dur = float(rng.uniform(1.2, 2.4))
        gap = float(rng.uniform(1.0, 3.0))
        intervals.append((t, t + dur))
        t += dur + gap

    cues = []
    for idx, (a, b) in enumerate(intervals, start=1):
        cues.append(
            srt.Subtitle(
                index=idx,
                start=timedelta(seconds=a - true_offset_s),
                end=timedelta(seconds=b - true_offset_s),
                content="Dialogue cue number %d here." % idx,
            )
        )
    if extra_cues_after_s > 0.0:
        t_extra = extra_cues_after_s
        for k in range(20):
            cues.append(
                srt.Subtitle(
                    index=len(cues) + 1,
                    start=timedelta(seconds=t_extra - true_offset_s),
                    end=timedelta(seconds=t_extra + 2.0 - true_offset_s),
                    content="Later movie cue %d." % k,
                )
            )
            t_extra += 5.0

    sub_path = tmp_path / name
    sub_path.write_text(srt.compose(cues), encoding="utf-8")
    return sub_path, intervals


def _build_signal_for_window(intervals, *, window_start_s: float = 0.0, pad_s: float = 5.0):
    max_t = max(b for _, b in intervals)
    length = int(round((max_t - window_start_s + pad_s) * SAMPLE_RATE))
    sig = np.zeros(max(100, length), dtype=np.float64)
    for a, b in intervals:
        ia = max(0, int(round((a - window_start_s) * SAMPLE_RATE)))
        ib = min(length, int(round((b - window_start_s) * SAMPLE_RATE)))
        if ib > ia:
            sig[ia:ib] = 1.0
    return sig


def test_speech_output_from_remote_url_and_reuse_without_reextract(tmp_path, monkeypatch):
    sub1, intervals = _make_speech_and_srt(
        tmp_path,
        name="cand1.srt",
        start_s=15.0,
        n_cues=42,
        true_offset_s=4.2,
        extra_cues_after_s=400.0,
    )
    sub2, _ = _make_speech_and_srt(
        tmp_path,
        name="cand2.srt",
        start_s=15.0,
        n_cues=42,
        true_offset_s=-2.5,
        extra_cues_after_s=400.0,
    )
    signal = _build_signal_for_window(intervals, window_start_s=0.0)
    fit_calls = []

    def _fake_video_fit(self, fname, *_):
        fit_calls.append(fname)
        self.video_speech_results_ = signal.copy()
        self.alt_video_speech_results_ = []
        self.used_embedded_subs_ = False
        self.reference_source_ = "audio"
        return self

    monkeypatch.setattr(VideoSpeechTransformer, "fit", _fake_video_fit)

    cache_path = tmp_path / "nested" / "cache" / "speech_window.npz"
    out1 = tmp_path / "out1.srt"
    out2 = tmp_path / "out2.srt"

    # Batch 1: remote HTTP reference + --speech-output writes cache to nested dir.
    args1 = ffsubsync.make_parser().parse_args(
        [
            "http://127.0.0.1:8080/internal/stream/abc",
            "-i",
            str(sub1),
            "-o",
            str(out1),
            "--max-duration-seconds",
            "300",
            "--no-fix-framerate",
            "--speech-output",
            str(cache_path),
        ]
    )
    res1 = ffsubsync.run(args1)
    assert res1["retval"] == 0
    assert res1["sync_was_successful"] is True
    assert res1["reference_source"] == "audio"
    assert res1["offset_seconds"] == pytest.approx(4.2, abs=0.1)
    assert res1["quality"]["subtitle"]["metrics"]["timeline_coverage"] >= 90
    assert cache_path.is_file()
    assert len(fit_calls) == 1

    # Batch 2: reuse cached .npz without passing --max-duration-seconds; must NOT invoke VideoSpeechTransformer.
    args2 = ffsubsync.make_parser().parse_args(
        [
            str(cache_path),
            "-i",
            str(sub2),
            "-o",
            str(out2),
            "--no-fix-framerate",
        ]
    )
    res2 = ffsubsync.run(args2)
    assert len(fit_calls) == 1, "expected cached .npz run to skip VideoSpeechTransformer"
    assert res2["retval"] == 0
    assert res2["sync_was_successful"] is True
    assert res2["reference_source"] == "audio"
    assert res2["quality"]["reference_kind"] == "audio"
    assert res2["offset_seconds"] == pytest.approx(-2.5, abs=0.1)
    # partial_reference metadata must preserve high coverage even with cues past 300s.
    assert res2["quality"]["subtitle"]["metrics"]["timeline_coverage"] >= 90
    assert res2["quality"]["sync"]["score"] >= 85


def test_speech_output_preserves_start_seconds_and_embedded_metadata(tmp_path, monkeypatch, caplog):
    start_s = 600
    sub1, intervals = _make_speech_and_srt(
        tmp_path,
        name="resume1.srt",
        start_s=float(start_s) + 12.0,
        n_cues=36,
        true_offset_s=3.0,
    )
    sub2, _ = _make_speech_and_srt(
        tmp_path,
        name="resume2.srt",
        start_s=float(start_s) + 12.0,
        n_cues=36,
        true_offset_s=3.0,
    )
    signal = _build_signal_for_window(intervals, window_start_s=float(start_s))

    def _fake_embedded_fit(self, fname, *_):
        self.video_speech_results_ = signal.copy()
        self.alt_video_speech_results_ = []
        self.used_embedded_subs_ = True
        self.reference_source_ = "embedded_text"
        return self

    monkeypatch.setattr(VideoSpeechTransformer, "fit", _fake_embedded_fit)

    cache_path = tmp_path / "resume_s600.npz"
    out1 = tmp_path / "r1.srt"
    out2 = tmp_path / "r2.srt"
    out3 = tmp_path / "r3.srt"

    args1 = ffsubsync.make_parser().parse_args(
        [
            "http://127.0.0.1:8080/stream",
            "-i",
            str(sub1),
            "-o",
            str(out1),
            "--start-seconds",
            str(start_s),
            "--max-duration-seconds",
            "300",
            "--no-fix-framerate",
            "--speech-output",
            str(cache_path),
        ]
    )
    res1 = ffsubsync.run(args1)
    assert res1["sync_was_successful"] is True
    assert res1["reference_source"] == "embedded_text"
    assert res1["quality"]["reference_kind"] == "subtitles"
    assert res1["offset_seconds"] == pytest.approx(3.0, abs=0.1)

    # Reuse WITHOUT passing --start-seconds: DeserializeSpeechTransformer restores start_seconds=600.
    args2 = ffsubsync.make_parser().parse_args(
        [str(cache_path), "-i", str(sub2), "-o", str(out2), "--no-fix-framerate"]
    )
    res2 = ffsubsync.run(args2)
    assert res2["sync_was_successful"] is True
    assert res2["reference_source"] == "embedded_text"
    assert res2["quality"]["reference_kind"] == "subtitles"
    assert res2["offset_seconds"] == pytest.approx(3.0, abs=0.1)

    # Reuse WITH mismatched --start-seconds: warns and keeps cached start_seconds=600.
    args3 = ffsubsync.make_parser().parse_args(
        [
            str(cache_path),
            "-i",
            str(sub2),
            "-o",
            str(out3),
            "--start-seconds",
            "120",
            "--no-fix-framerate",
        ]
    )
    with caplog.at_level(logging.WARNING, logger="ffsubsync.ffsubsync"):
        res3 = ffsubsync.run(args3)
    assert res3["sync_was_successful"] is True
    assert res3["offset_seconds"] == pytest.approx(3.0, abs=0.1)
    assert any("ignoring --start-seconds=120" in r.message for r in caplog.records)


def test_speech_output_persists_alt_fc_and_audio_fallback(tmp_path, monkeypatch):
    sub_path, intervals = _make_speech_and_srt(
        tmp_path, name="fc.srt", start_s=10.0, n_cues=40, true_offset_s=5.0
    )
    clean_signal = _build_signal_for_window(intervals, window_start_s=0.0)
    rng = np.random.default_rng(99)
    noisy_signal = (rng.random(len(clean_signal)) < 0.1).astype(np.float64)

    def _fake_fit_with_fc(self, fname, *_):
        self.video_speech_results_ = noisy_signal.copy()
        self.alt_video_speech_results_ = [("center channel (FC)", clean_signal.copy())]
        self.used_embedded_subs_ = False
        self.reference_source_ = "audio"
        return self

    monkeypatch.setattr(VideoSpeechTransformer, "fit", _fake_fit_with_fc)

    cache_path = tmp_path / "surround.npz"
    out1 = tmp_path / "fc1.srt"
    out2 = tmp_path / "fc2.srt"

    res1 = ffsubsync.run(
        ffsubsync.make_parser().parse_args(
            [
                "http://127.0.0.1:8080/surround",
                "-i",
                str(sub_path),
                "-o",
                str(out1),
                "--no-fix-framerate",
                "--speech-output",
                str(cache_path),
            ]
        )
    )
    assert res1["sync_was_successful"] is True
    assert res1["offset_seconds"] == pytest.approx(5.0, abs=0.1)

    with np.load(cache_path, allow_pickle=False) as data:
        assert "alt_fc_speech" in data.files

    res2 = ffsubsync.run(
        ffsubsync.make_parser().parse_args(
            [str(cache_path), "-i", str(sub_path), "-o", str(out2), "--no-fix-framerate"]
        )
    )
    assert res2["sync_was_successful"] is True
    assert res2["offset_seconds"] == pytest.approx(5.0, abs=0.1)


def test_speech_output_write_failure_does_not_fail_completed_sync(tmp_path, monkeypatch, caplog):
    sub_path, intervals = _make_speech_and_srt(
        tmp_path, name="ok.srt", start_s=10.0, n_cues=32, true_offset_s=2.0
    )
    signal = _build_signal_for_window(intervals, window_start_s=0.0)

    def _fake_fit(self, fname, *_):
        self.video_speech_results_ = signal.copy()
        self.alt_video_speech_results_ = []
        self.used_embedded_subs_ = False
        self.reference_source_ = "audio"
        return self

    monkeypatch.setattr(VideoSpeechTransformer, "fit", _fake_fit)
    monkeypatch.setattr(
        ffsubsync,
        "_serialize_reference_speech",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("simulated disk full")),
    )

    out_path = tmp_path / "out.srt"
    args = ffsubsync.make_parser().parse_args(
        [
            "http://127.0.0.1:8080/video",
            "-i",
            str(sub_path),
            "-o",
            str(out_path),
            "--no-fix-framerate",
            "--speech-output",
            str(tmp_path / "cache.npz"),
        ]
    )
    with caplog.at_level(logging.WARNING, logger="ffsubsync.ffsubsync"):
        res = ffsubsync.run(args)

    assert res["retval"] == 0
    assert res["sync_was_successful"] is True
    assert out_path.is_file()
    assert any("failed to serialize speech" in r.message for r in caplog.records)


def test_speech_output_validation_conflicts(tmp_path):
    ref_path = tmp_path / "ref.srt"
    ref_path.write_text("1\n00:00:01,000 --> 00:00:02,000\nRef\n", encoding="utf-8")
    sub_path = tmp_path / "a.srt"
    sub_path.write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n", encoding="utf-8")
    out_path = tmp_path / "out.srt"

    # --make-test-case + --speech-output is rejected.
    args_conflict = ffsubsync.make_parser().parse_args(
        [
            str(ref_path),
            "-i",
            str(sub_path),
            "-o",
            str(out_path),
            "--make-test-case",
            "--speech-output",
            str(tmp_path / "cache.npz"),
        ]
    )
    res_conflict = ffsubsync.run(args_conflict)
    assert res_conflict["retval"] != 0

    # --serialize-speech on a remote URL without --speech-output is rejected.
    args_url = ffsubsync.make_parser().parse_args(
        [
            "http://127.0.0.1:8080/video",
            "-i",
            str(sub_path),
            "-o",
            str(out_path),
            "--serialize-speech",
        ]
    )
    res_url = ffsubsync.run(args_url)
    assert res_url["retval"] != 0

    # Existing directory passed as --speech-output is rejected in validate_file_permissions.
    out_dir = tmp_path / "dir_target"
    out_dir.mkdir()
    args_dir = ffsubsync.make_parser().parse_args(
        [
            str(ref_path),
            "-i",
            str(sub_path),
            "-o",
            str(out_path),
            "--speech-output",
            str(out_dir),
        ]
    )
    res_dir = ffsubsync.run(args_dir)
    assert res_dir["retval"] != 0

    # Non-existent path ending in a directory separator is also rejected as a directory.
    args_trailing_sep = ffsubsync.make_parser().parse_args(
        [
            str(ref_path),
            "-i",
            str(sub_path),
            "-o",
            str(out_path),
            "--speech-output",
            str(tmp_path / "nonexistent_dir") + os.sep,
        ]
    )
    assert ffsubsync.run(args_trailing_sep)["retval"] != 0

    # --make-test-case with a remote URL reference is rejected.
    args_tc_url = ffsubsync.make_parser().parse_args(
        [
            "http://127.0.0.1:8080/video",
            "-i",
            str(sub_path),
            "-o",
            str(out_path),
            "--make-test-case",
        ]
    )
    assert ffsubsync.run(args_tc_url)["retval"] != 0

    # Empty / whitespace-only --speech-output is rejected.
    for bad_out in ("", "   "):
        args_empty = ffsubsync.make_parser().parse_args(
            [
                str(ref_path),
                "-i",
                str(sub_path),
                "-o",
                str(out_path),
                "--speech-output",
                bad_out,
            ]
        )
        assert ffsubsync.run(args_empty)["retval"] != 0

    # --speech-output / --serialize-speech without a reference (offset-only mode) is rejected.
    for extra in (["--serialize-speech"], ["--speech-output", str(tmp_path / "c.npz")]):
        args_no_ref = ffsubsync.make_parser().parse_args(
            [
                "-i",
                str(sub_path),
                "-o",
                str(out_path),
                "--apply-offset-seconds",
                "1.5",
                *extra,
            ]
        )
        assert ffsubsync.run(args_no_ref)["retval"] != 0

    # Positional offset-only mode and self-reference mode with --speech-output / --serialize-speech are rejected.
    for extra in (["--serialize-speech"], ["--speech-output", str(tmp_path / "c.npz")]):
        args_pos_offset = ffsubsync.make_parser().parse_args(
            [
                str(sub_path),
                "--apply-offset-seconds",
                "1.5",
                "-o",
                str(out_path),
                *extra,
            ]
        )
        assert ffsubsync.run(args_pos_offset)["retval"] != 0

        args_self_ref = ffsubsync.make_parser().parse_args(
            [
                str(sub_path),
                "-i",
                str(sub_path),
                "-o",
                str(out_path),
                *extra,
            ]
        )
        assert ffsubsync.run(args_self_ref)["retval"] != 0

    # --speech-output / --serialize-speech combined with --extract-subs-from-stream is rejected.
    for extra in (["--serialize-speech"], ["--speech-output", str(tmp_path / "c.npz")]):
        args_extract = ffsubsync.make_parser().parse_args(
            [
                str(ref_path),
                "--extract-subs-from-stream",
                "0",
                *extra,
            ]
        )
        assert ffsubsync.run(args_extract)["retval"] != 0


def test_speech_output_captures_audio_fallback_from_bad_embedded_sub(tmp_path, monkeypatch):
    sub_path, intervals = _make_speech_and_srt(
        tmp_path, name="fb.srt", start_s=10.0, n_cues=40, true_offset_s=6.0
    )
    clean_audio = _build_signal_for_window(intervals, window_start_s=0.0)
    rng = np.random.default_rng(55)
    garbage_embedded = (rng.random(len(clean_audio)) < 0.08).astype(np.float64)

    def _fake_fit_embedded(self, fname, *_):
        self.video_speech_results_ = garbage_embedded.copy()
        self.alt_video_speech_results_ = []
        self.used_embedded_subs_ = True
        self.reference_source_ = "embedded_text"
        self._audio_fallback_cache_ = None
        return self

    def _fake_fallback_to_audio(self, fname):
        self._audio_fallback_cache_ = (fname, clean_audio.copy(), [])
        return clean_audio.copy(), []

    monkeypatch.setattr(VideoSpeechTransformer, "fit", _fake_fit_embedded)
    monkeypatch.setattr(
        VideoSpeechTransformer, "fallback_to_audio", _fake_fallback_to_audio
    )

    cache_path = tmp_path / "with_fallback.npz"
    out1 = tmp_path / "fb1.srt"
    out2 = tmp_path / "fb2.srt"

    res1 = ffsubsync.run(
        ffsubsync.make_parser().parse_args(
            [
                "http://127.0.0.1:8080/video",
                "-i",
                str(sub_path),
                "-o",
                str(out1),
                "--no-fix-framerate",
                "--speech-output",
                str(cache_path),
            ]
        )
    )
    assert res1["sync_was_successful"] is True
    assert res1["reference_source"] == "audio"
    assert res1["offset_seconds"] == pytest.approx(6.0, abs=0.1)

    with np.load(cache_path, allow_pickle=False) as data:
        assert "alt_audio_speech" in data.files

    # Second run from .npz reuses the captured audio fallback without video access!
    res2 = ffsubsync.run(
        ffsubsync.make_parser().parse_args(
            [str(cache_path), "-i", str(sub_path), "-o", str(out2), "--no-fix-framerate"]
        )
    )
    assert res2["sync_was_successful"] is True
    assert res2["reference_source"] == "audio"
    assert res2["quality"]["reference_kind"] == "audio"
    assert res2["offset_seconds"] == pytest.approx(6.0, abs=0.1)


def test_speech_output_extract_only_and_json(tmp_path, monkeypatch, capsys):
    sub_path, intervals = _make_speech_and_srt(
        tmp_path, name="only.srt", start_s=10.0, n_cues=36, true_offset_s=2.5
    )
    signal = _build_signal_for_window(intervals, window_start_s=0.0)

    def _fake_fit(self, fname, *_):
        self.video_speech_results_ = signal.copy()
        self.alt_video_speech_results_ = []
        self.used_embedded_subs_ = False
        self.reference_source_ = "audio"
        return self

    monkeypatch.setattr(VideoSpeechTransformer, "fit", _fake_fit)

    cache_path = tmp_path / "extract_only.npz"
    args_extract = ffsubsync.make_parser().parse_args(
        [
            "http://127.0.0.1:8080/video",
            "--speech-output",
            str(cache_path),
            "--json",
        ]
    )
    res = ffsubsync.run(args_extract)
    assert res["retval"] == 0
    assert res["sync_was_successful"] is False
    assert res["reference_source"] == "audio"
    assert cache_path.is_file()
    stdout = capsys.readouterr().out.strip()
    assert '"reference_source": "audio"' in stdout

    # Reuse the extract-only cache for sync.
    out_path = tmp_path / "synced.srt"
    res_sync = ffsubsync.run(
        ffsubsync.make_parser().parse_args(
            [str(cache_path), "-i", str(sub_path), "-o", str(out_path), "--no-fix-framerate"]
        )
    )
    assert res_sync["retval"] == 0
    assert res_sync["sync_was_successful"] is True
    assert res_sync["offset_seconds"] == pytest.approx(2.5, abs=0.1)


def test_speech_output_skips_self_overwrite_case_insensitive(tmp_path, caplog):
    sub_path, intervals = _make_speech_and_srt(
        tmp_path, name="self.srt", start_s=10.0, n_cues=32, true_offset_s=1.0
    )
    signal = _build_signal_for_window(intervals, window_start_s=0.0)
    npz_path = tmp_path / "REF.NPZ"
    with open(npz_path, "wb") as fh:
        np.savez_compressed(fh, speech=signal, reference_source=np.array("audio"))
    orig_bytes = npz_path.read_bytes()

    # On Windows (case-insensitive), --serialize-speech derives REF.npz which refers to REF.NPZ.
    out_path = tmp_path / "self_out.srt"
    with caplog.at_level(logging.INFO, logger="ffsubsync.ffsubsync"):
        res = ffsubsync.run(
            ffsubsync.make_parser().parse_args(
                [
                    str(npz_path),
                    "-i",
                    str(sub_path),
                    "-o",
                    str(out_path),
                    "--no-fix-framerate",
                    "--serialize-speech",
                ]
            )
        )
    assert res["retval"] == 0
    assert res["sync_was_successful"] is True
    if os.name == "nt":
        assert any("skipping speech serialization" in r.message for r in caplog.records)
        assert npz_path.read_bytes() == orig_bytes

    # Explicit --speech-output pointing at the exact same path skips on all platforms.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="ffsubsync.ffsubsync"):
        res2 = ffsubsync.run(
            ffsubsync.make_parser().parse_args(
                [
                    str(npz_path),
                    "-i",
                    str(sub_path),
                    "-o",
                    str(out_path),
                    "--no-fix-framerate",
                    "--speech-output",
                    str(npz_path),
                ]
            )
        )
    assert res2["retval"] == 0
    assert any("skipping speech serialization" in r.message for r in caplog.records)
    assert npz_path.read_bytes() == orig_bytes


def test_speech_output_reserializes_alt_audio_fc_and_window_precedence(tmp_path, caplog):
    sub_path, intervals = _make_speech_and_srt(
        tmp_path,
        name="reserial.srt",
        start_s=10.0,
        n_cues=36,
        true_offset_s=2.0,
        extra_cues_after_s=450.0,
    )
    signal = _build_signal_for_window(intervals, window_start_s=0.0)
    rng = np.random.default_rng(13)
    alt_audio = (rng.random(len(signal)) < 0.1).astype(np.float64)
    alt_audio_fc = signal.copy()

    # 1) Partial .npz (300s) with embedded_text + alt_audio_speech + alt_audio_fc_speech.
    src_partial = tmp_path / "partial.npz"
    np.savez_compressed(
        src_partial,
        speech=signal,
        alt_audio_speech=alt_audio,
        alt_audio_fc_speech=alt_audio_fc,
        reference_source=np.array("embedded_text"),
        used_embedded_subs=np.array(True),
        start_seconds=np.array(0, dtype=np.int64),
        max_duration_seconds=np.array(300.0, dtype=np.float64),
        partial_reference=np.array(True),
    )
    dst_partial = tmp_path / "partial_copy.npz"
    out1 = tmp_path / "out1.srt"
    with caplog.at_level(logging.WARNING, logger="ffsubsync.ffsubsync"):
        res1 = ffsubsync.run(
            ffsubsync.make_parser().parse_args(
                [
                    str(src_partial),
                    "-i",
                    str(sub_path),
                    "-o",
                    str(out1),
                    "--no-fix-framerate",
                    "--max-duration-seconds",
                    "900",
                    "--speech-output",
                    str(dst_partial),
                ]
            )
        )
    assert res1["retval"] == 0
    assert any("ignoring --max-duration-seconds=900.0" in r.message for r in caplog.records)
    with np.load(dst_partial, allow_pickle=False) as data:
        assert "alt_audio_speech" in data.files
        assert "alt_audio_fc_speech" in data.files
        assert "alt_fc_speech" not in data.files
        assert float(data["max_duration_seconds"].item()) == pytest.approx(300.0)
        assert bool(data["partial_reference"].item()) is True

    # 2) Also verify non-embedded .npz with alt_audio_fc_speech does not mislabel into alt_fc_speech.
    src_non_emb = tmp_path / "non_emb.npz"
    np.savez_compressed(
        src_non_emb,
        speech=signal,
        alt_audio_speech=alt_audio,
        alt_audio_fc_speech=alt_audio_fc,
        reference_source=np.array("audio"),
        used_embedded_subs=np.array(False),
        partial_reference=np.array(False),
    )
    dst_non_emb = tmp_path / "non_emb_copy.npz"
    out2 = tmp_path / "out2.srt"
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ffsubsync.ffsubsync"):
        res2 = ffsubsync.run(
            ffsubsync.make_parser().parse_args(
                [
                    str(src_non_emb),
                    "-i",
                    str(sub_path),
                    "-o",
                    str(out2),
                    "--no-fix-framerate",
                    "--max-duration-seconds",
                    "300",
                    "--speech-output",
                    str(dst_non_emb),
                ]
            )
        )
    assert res2["retval"] == 0
    assert any(
        "ignoring --max-duration-seconds=300.0" in r.message
        and "without duration limit" in r.message
        for r in caplog.records
    )
    # Full-length .npz must NOT be treated as partial even when --max-duration-seconds is passed.
    assert res2["quality"]["subtitle"]["metrics"]["timeline_coverage"] < 90
    with np.load(dst_non_emb, allow_pickle=False) as data:
        assert "alt_audio_fc_speech" in data.files
        assert "alt_fc_speech" not in data.files
        assert bool(data["partial_reference"].item()) is False
        assert "max_duration_seconds" not in data.files


def test_deserialize_embedded_audio_fallback_only_triggers_on_poor_alignment(tmp_path):
    sub_good, intervals = _make_speech_and_srt(
        tmp_path, name="good.srt", start_s=10.0, n_cues=40, true_offset_s=3.0
    )
    sub_bad, other_intervals = _make_speech_and_srt(
        tmp_path, name="other.srt", start_s=15.0, n_cues=40, true_offset_s=4.5, seed=999
    )
    emb_signal = _build_signal_for_window(intervals, window_start_s=0.0)
    audio_signal = _build_signal_for_window(other_intervals, window_start_s=0.0)

    npz_path = tmp_path / "emb_with_fallback.npz"
    np.savez_compressed(
        npz_path,
        speech=emb_signal,
        alt_audio_speech=audio_signal,
        reference_source=np.array("embedded_text"),
        used_embedded_subs=np.array(True),
    )

    # Candidate matching embedded subs stays on embedded_text (no unnecessary fallback).
    res_good = ffsubsync.run(
        ffsubsync.make_parser().parse_args(
            [
                str(npz_path),
                "-i",
                str(sub_good),
                "-o",
                str(tmp_path / "good_out.srt"),
                "--no-fix-framerate",
            ]
        )
    )
    assert res_good["sync_was_successful"] is True
    assert res_good["reference_source"] == "embedded_text"
    assert res_good["offset_seconds"] == pytest.approx(3.0, abs=0.1)

    # Candidate that fails embedded alignment triggers fallback_to_audio and aligns via audio.
    res_bad = ffsubsync.run(
        ffsubsync.make_parser().parse_args(
            [
                str(npz_path),
                "-i",
                str(sub_bad),
                "-o",
                str(tmp_path / "bad_out.srt"),
                "--no-fix-framerate",
            ]
        )
    )
    assert res_bad["sync_was_successful"] is True
    assert res_bad["reference_source"] == "audio"
    assert res_bad["offset_seconds"] == pytest.approx(4.5, abs=0.1)


def test_deserialize_resilient_to_malformed_metadata_bytes_and_legacy_npy(tmp_path):
    # Legacy .npy with uint8 dtype and negative non_speech_label must not wrap/corrupt.
    legacy_npy = tmp_path / "legacy.npy"
    raw = np.array([0, 1, 0, 1, 0], dtype=np.uint8)
    np.save(legacy_npy, raw)
    tr_npy = DeserializeSpeechTransformer(non_speech_label=-1.0).fit(str(legacy_npy))
    arr = tr_npy.transform()
    assert arr.dtype == np.float64
    assert np.allclose(arr, [-1.0, 1.0, -1.0, 1.0, -1.0])

    # Bytes reference_source + string boolean "false" are decoded accurately.
    bytes_npz = tmp_path / "bytes_meta.npz"
    np.savez_compressed(
        bytes_npz,
        speech=np.array([0.0, 1.0, 0.0]),
        reference_source=np.array(b"embedded_text"),
        used_embedded_subs=np.array("false"),
        partial_reference=np.array("0"),
    )
    tr_bytes = DeserializeSpeechTransformer(non_speech_label=-1.0).fit(str(bytes_npz))
    assert tr_bytes.reference_source_ == "embedded_text"
    assert tr_bytes.used_embedded_subs_ is False
    assert tr_bytes.partial_reference_ is False

    # Malformed optional metadata arrays (non-scalar, non-numeric, NaN) never crash fit().
    bad_meta_npz = tmp_path / "bad_meta.npz"
    np.savez_compressed(
        bad_meta_npz,
        speech=np.array([0, 1, 1, 0], dtype=bool),
        reference_source=np.array(["a", "b"]),
        used_embedded_subs=np.array([True, False]),
        start_seconds=np.array("not_a_number"),
        max_duration_seconds=np.array(float("nan")),
        partial_reference=np.array("maybe"),
    )
    tr_bad = DeserializeSpeechTransformer(non_speech_label=-1.0).fit(str(bad_meta_npz))
    assert np.allclose(tr_bad.transform(), [-1.0, 1.0, 1.0, -1.0])
    assert tr_bad.reference_source_ is None
    assert tr_bad.used_embedded_subs_ is False
    assert tr_bad.start_seconds_ is None
    assert tr_bad.max_duration_seconds_ is None
    assert tr_bad.partial_reference_ is None


def test_speech_output_multi_subtitle_batch_logs_once_and_reuses_cache(
    tmp_path, monkeypatch, caplog
):
    start_s = 300
    sub1, intervals = _make_speech_and_srt(
        tmp_path, name="b1.srt", start_s=float(start_s) + 10.0, n_cues=36, true_offset_s=2.0
    )
    sub2, _ = _make_speech_and_srt(
        tmp_path, name="b2.srt", start_s=float(start_s) + 10.0, n_cues=36, true_offset_s=-3.0
    )
    signal = _build_signal_for_window(intervals, window_start_s=float(start_s))

    def _fake_fit(self, fname, *_):
        self.video_speech_results_ = signal.copy()
        self.alt_video_speech_results_ = []
        self.used_embedded_subs_ = False
        self.reference_source_ = "audio"
        return self

    monkeypatch.setattr(VideoSpeechTransformer, "fit", _fake_fit)

    cache_path = tmp_path / "batch.npz"
    res1 = ffsubsync.run(
        ffsubsync.make_parser().parse_args(
            [
                "http://127.0.0.1:8080/video",
                "-i",
                str(sub1),
                str(sub2),
                "--rank-only",
                "--start-seconds",
                str(start_s),
                "--no-fix-framerate",
                "--speech-output",
                str(cache_path),
            ]
        )
    )
    assert res1["retval"] == 0
    assert cache_path.is_file()
    assert len(res1["candidates"]) == 2

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="ffsubsync.ffsubsync"):
        res2 = ffsubsync.run(
            ffsubsync.make_parser().parse_args(
                [
                    str(cache_path),
                    "-i",
                    str(sub1),
                    str(sub2),
                    "--rank-only",
                    "--no-fix-framerate",
                ]
            )
        )
    assert res2["retval"] == 0
    assert len(res2["candidates"]) == 2
    assert all(c["sync_was_successful"] for c in res2["candidates"])
    start_logs = [
        r.message for r in caplog.records if "using start_seconds=300" in r.message
    ]
    assert len(start_logs) == 1


def test_speech_output_subtitle_reference_ignores_max_duration_metadata(tmp_path):
    ref_sub, _ = _make_speech_and_srt(
        tmp_path, name="ref.srt", start_s=10.0, n_cues=30, true_offset_s=0.0
    )
    in_sub, _ = _make_speech_and_srt(
        tmp_path, name="in.srt", start_s=10.0, n_cues=30, true_offset_s=2.0
    )
    cache_path = tmp_path / "from_sub.npz"
    out_path = tmp_path / "out.srt"

    res = ffsubsync.run(
        ffsubsync.make_parser().parse_args(
            [
                str(ref_sub),
                "-i",
                str(in_sub),
                "-o",
                str(out_path),
                "--max-duration-seconds",
                "120",
                "--no-fix-framerate",
                "--speech-output",
                str(cache_path),
            ]
        )
    )
    assert res["retval"] == 0
    assert cache_path.is_file()
    with np.load(cache_path, allow_pickle=False) as data:
        assert bool(data["partial_reference"].item()) is False
        assert "max_duration_seconds" not in data.files


def test_speech_output_extract_only_local_video_ignores_sibling_srt_in_tty(
    tmp_path, monkeypatch
):
    media_dir = tmp_path / "readonly_media"
    media_dir.mkdir()
    video_path = media_dir / "movie.mkv"
    video_path.write_bytes(b"fake")
    sibling_srt, intervals = _make_speech_and_srt(
        media_dir, name="movie.srt", start_s=10.0, n_cues=30, true_offset_s=2.0
    )
    signal = _build_signal_for_window(intervals, window_start_s=0.0)

    def _fake_fit(self, fname, *_):
        self.video_speech_results_ = signal.copy()
        self.alt_video_speech_results_ = []
        self.used_embedded_subs_ = False
        self.reference_source_ = "audio"
        return self

    monkeypatch.setattr(VideoSpeechTransformer, "fit", _fake_fit)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    cache_path = tmp_path / "out_cache" / "movie.npz"
    res = ffsubsync.run(
        ffsubsync.make_parser().parse_args(
            [str(video_path), "--speech-output", str(cache_path)]
        )
    )
    assert res["retval"] == 0
    assert res["sync_was_successful"] is False
    assert cache_path.is_file()
    assert sibling_srt.is_file()
    assert not (media_dir / "movie.synced.srt").exists()


def test_deserialize_rejects_non_1d_primary_and_ignores_malformed_alt_arrays_and_warns_ranges(
    tmp_path, caplog
):
    sub_path, intervals = _make_speech_and_srt(
        tmp_path, name="alt_malformed.srt", start_s=10.0, n_cues=32, true_offset_s=1.5
    )
    signal = _build_signal_for_window(intervals, window_start_s=0.0)

    # Non-1D primary speech array must raise ValueError cleanly.
    bad_primary = tmp_path / "bad_primary.npz"
    np.savez_compressed(bad_primary, speech=np.zeros((2, 100), dtype=np.float64))
    with pytest.raises(ValueError, match="1-D"):
        DeserializeSpeechTransformer(non_speech_label=-1.0).fit(str(bad_primary))

    bad_complex = tmp_path / "bad_complex.npz"
    np.savez_compressed(bad_complex, speech=np.array([1 + 0j, 0 + 1j]))
    with pytest.raises(ValueError, match="complex"):
        DeserializeSpeechTransformer(non_speech_label=-1.0).fit(str(bad_complex))

    # 0-D, 2-D, and empty optional alt_* arrays + out-of-range numeric metadata are warned & ignored;
    # syncing against the valid primary speech succeeds without crashing FFTAligner.
    bad_alts = tmp_path / "bad_alts.npz"
    np.savez_compressed(
        bad_alts,
        speech=signal,
        alt_fc_speech=np.array(1.0),
        alt_audio_speech=np.zeros((2, 500), dtype=np.float64),
        alt_audio_fc_speech=np.array([], dtype=np.float64),
        start_seconds=np.array(-5, dtype=np.int64),
        max_duration_seconds=np.array(0.0, dtype=np.float64),
    )
    with caplog.at_level(logging.WARNING, logger="ffsubsync.speech_transformers"):
        tr = DeserializeSpeechTransformer(non_speech_label=-1.0).fit(str(bad_alts))
    assert tr.alt_video_speech_results_ == []
    assert tr._audio_fallback_cache_ is None
    assert tr.start_seconds_ is None
    assert tr.max_duration_seconds_ is None
    assert any("out-of-range 'start_seconds'" in r.message for r in caplog.records)
    assert any("out-of-range 'max_duration_seconds'" in r.message for r in caplog.records)

    out_path = tmp_path / "ok_out.srt"
    res = ffsubsync.run(
        ffsubsync.make_parser().parse_args(
            [str(bad_alts), "-i", str(sub_path), "-o", str(out_path), "--no-fix-framerate"]
        )
    )
    assert res["retval"] == 0
    assert res["sync_was_successful"] is True
    assert res["offset_seconds"] == pytest.approx(1.5, abs=0.1)

    # Non-finite values in primary speech fail cleanly; in optional alt_* they are warned & ignored.
    bad_nan_primary = tmp_path / "bad_nan_primary.npz"
    np.savez_compressed(bad_nan_primary, speech=np.array([0.0, float("nan"), 1.0]))
    with pytest.raises(ValueError, match="non-finite"):
        DeserializeSpeechTransformer(non_speech_label=-1.0).fit(str(bad_nan_primary))

    # Object-dtype optional metadata (e.g. None saved in .npz), NaN alt_fc_speech, and huge start/max_dur
    # must NOT crash fit() when allow_pickle=False.
    obj_and_nan = tmp_path / "obj_and_nan.npz"
    np.savez_compressed(
        obj_and_nan,
        speech=signal,
        reference_source=np.array(None, dtype=object),
        used_embedded_subs=np.array(None, dtype=object),
        start_seconds=np.array(1e30, dtype=np.float64),
        max_duration_seconds=np.array(1e30, dtype=np.float64),
        partial_reference=np.array(None, dtype=object),
        alt_fc_speech=np.array([0.0, float("inf"), 1.0]),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ffsubsync.speech_transformers"):
        tr_obj = DeserializeSpeechTransformer(non_speech_label=-1.0).fit(str(obj_and_nan))
    assert tr_obj.reference_source_ is None
    assert tr_obj.used_embedded_subs_ is False
    assert tr_obj.start_seconds_ is None
    assert tr_obj.max_duration_seconds_ is None
    assert tr_obj.partial_reference_ is None
    assert tr_obj.alt_video_speech_results_ == []
    assert any("unreadable 'reference_source'" in r.message for r in caplog.records)
    assert any("out-of-range 'start_seconds'" in r.message for r in caplog.records)
    assert any("out-of-range 'max_duration_seconds'" in r.message for r in caplog.records)
    assert any("malformed 'alt_fc_speech'" in r.message for r in caplog.records)


def test_speech_output_preserves_continuous_silero_and_fused_probabilities(
    tmp_path, monkeypatch
):
    sub_path, intervals = _make_speech_and_srt(
        tmp_path, name="silero.srt", start_s=10.0, n_cues=40, true_offset_s=3.0
    )
    binary = _build_signal_for_window(intervals, window_start_s=0.0)
    # Simulate Silero / fused continuous probabilities strictly < 1.0 (0.02 bg, 0.92 speech).
    silero_probs = np.where(binary >= 1.0, 0.92, 0.02).astype(np.float64)

    def _fake_silero_fit(self, fname, *_):
        nsl = self._non_speech_label
        self.video_speech_results_ = 1.0 - (1.0 - silero_probs) * (1.0 - nsl)
        self.alt_video_speech_results_ = []
        self.used_embedded_subs_ = False
        self.reference_source_ = "audio"
        return self

    monkeypatch.setattr(VideoSpeechTransformer, "fit", _fake_silero_fit)

    cache_path = tmp_path / "silero.npz"
    out_live = tmp_path / "live.srt"
    res_live = ffsubsync.run(
        ffsubsync.make_parser().parse_args(
            [
                "http://127.0.0.1:8080/silero",
                "-i",
                str(sub_path),
                "-o",
                str(out_live),
                "--no-fix-framerate",
                "--speech-output",
                str(cache_path),
            ]
        )
    )
    assert res_live["sync_was_successful"] is True
    assert res_live["offset_seconds"] == pytest.approx(3.0, abs=0.1)

    # Reuse with default non_speech_label=0.0 preserves continuous probabilities verbatim.
    tr_zero = DeserializeSpeechTransformer(non_speech_label=0.0).fit(str(cache_path))
    assert np.allclose(tr_zero.transform(), silero_probs)

    out_cached = tmp_path / "cached.srt"
    res_cached = ffsubsync.run(
        ffsubsync.make_parser().parse_args(
            [
                str(cache_path),
                "-i",
                str(sub_path),
                "-o",
                str(out_cached),
                "--no-fix-framerate",
            ]
        )
    )
    assert res_cached["sync_was_successful"] is True
    assert res_cached["offset_seconds"] == pytest.approx(3.0, abs=0.1)

    # Reuse with custom --non-speech-label -1.0 linearly rescales continuous probabilities
    # identically to live Silero, and re-serializing + reloading at 0.0 round-trips cleanly.
    expected_neg1 = 1.0 - (1.0 - silero_probs) * 2.0
    tr_neg1 = DeserializeSpeechTransformer(non_speech_label=-1.0).fit(str(cache_path))
    assert np.allclose(tr_neg1.transform(), expected_neg1)

    reserial_path = tmp_path / "silero_neg1.npz"
    out_neg1 = tmp_path / "cached_neg1.srt"
    res_neg1 = ffsubsync.run(
        ffsubsync.make_parser().parse_args(
            [
                str(cache_path),
                "-i",
                str(sub_path),
                "-o",
                str(out_neg1),
                "--no-fix-framerate",
                "--non-speech-label",
                "-1.0",
                "--speech-output",
                str(reserial_path),
            ]
        )
    )
    assert res_neg1["sync_was_successful"] is True
    assert res_neg1["offset_seconds"] == pytest.approx(3.0, abs=0.1)

    tr_roundtrip = DeserializeSpeechTransformer(non_speech_label=0.0).fit(
        str(reserial_path)
    )
    assert np.allclose(tr_roundtrip.transform(), silero_probs)

    # Legacy continuous .npz without non_speech_label metadata also preserves probabilities.
    legacy_silero = tmp_path / "legacy_silero.npz"
    np.savez_compressed(legacy_silero, speech=silero_probs)
    tr_legacy = DeserializeSpeechTransformer(non_speech_label=0.0).fit(
        str(legacy_silero)
    )
    assert np.allclose(tr_legacy.transform(), silero_probs)
    tr_legacy_neg1 = DeserializeSpeechTransformer(non_speech_label=-1.0).fit(
        str(legacy_silero)
    )
    assert np.allclose(tr_legacy_neg1.transform(), expected_neg1)


def test_deserialize_embedded_with_only_alt_audio_fc_stays_fallback_only(tmp_path):
    _, intervals = _make_speech_and_srt(
        tmp_path, name="emb_fc.srt", start_s=10.0, n_cues=32, true_offset_s=2.0
    )
    sig = _build_signal_for_window(intervals, window_start_s=0.0)
    npz_path = tmp_path / "emb_only_audio_fc.npz"
    np.savez_compressed(
        npz_path,
        speech=sig,
        alt_audio_fc_speech=sig,
        reference_source=np.array("embedded_text"),
        used_embedded_subs=np.array(True),
    )
    tr = DeserializeSpeechTransformer(non_speech_label=0.0).fit(str(npz_path))
    assert tr.alt_video_speech_results_ == []
    assert tr.can_fallback_to_audio is True
    fb_speech, fb_alts = tr.fallback_to_audio(str(npz_path))
    assert np.allclose(fb_speech, sig)
    assert fb_alts == []
