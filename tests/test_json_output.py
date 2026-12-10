# -*- coding: utf-8 -*-
from datetime import timedelta
import json

import numpy as np
import srt

from ffsubsync.constants import SAMPLE_RATE
from ffsubsync.ffsubsync import make_parser, run, serialize_result_json


def _make_ref_and_srts(tmp_path):
    rng = np.random.default_rng(99)
    intervals = []
    t = 2.0
    for _ in range(40):
        dur = float(rng.uniform(1.2, 2.5))
        gap = float(rng.uniform(1.5, 4.0))
        intervals.append((t, t + dur))
        t += dur + gap

    ref = np.zeros(int((t + 10.0) * SAMPLE_RATE), dtype=np.float64)
    for a, b in intervals:
        ref[int(round(a * SAMPLE_RATE)) : int(round(b * SAMPLE_RATE))] = 1.0
    ref_path = tmp_path / "ref.npz"
    np.savez_compressed(ref_path, speech=ref)

    good_subs = [
        srt.Subtitle(
            index=i + 1,
            start=timedelta(seconds=a + 2.5),
            end=timedelta(seconds=b + 2.5),
            content="Good dialogue line %d." % (i + 1),
        )
        for i, (a, b) in enumerate(intervals)
    ]
    bad_subs = [
        srt.Subtitle(
            index=i + 1,
            start=timedelta(seconds=float(i * 11 + 1)),
            end=timedelta(seconds=float(i * 11 + 2)),
            content="Unrelated line %d." % (i + 1),
        )
        for i in range(15)
    ]
    good_path = tmp_path / "good.srt"
    bad_path = tmp_path / "bad.srt"
    good_path.write_text(srt.compose(good_subs), encoding="utf-8")
    bad_path.write_text(srt.compose(bad_subs), encoding="utf-8")
    return ref_path, good_path, bad_path


def test_json_stdout_single_subtitle(tmp_path, capsys):
    ref_path, good_path, _ = _make_ref_and_srts(tmp_path)
    out_path = tmp_path / "out.srt"

    args = make_parser().parse_args(
        [str(ref_path), "-i", str(good_path), "-o", str(out_path), "--json"]
    )
    res = run(args)
    assert res["retval"] == 0
    assert res["sync_was_successful"] is True

    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["sync_was_successful"] is True
    assert data["output_path"] == str(out_path)
    assert data["reference_source"] == "serialized"
    assert abs(data["offset_seconds"] - (-2.5)) < 0.25
    assert data["overall_score"] >= 70
    assert isinstance(data["quality"], dict)


def test_json_stdout_multi_rank_only_suppresses_ascii_table(tmp_path, capsys):
    ref_path, good_path, bad_path = _make_ref_and_srts(tmp_path)

    args = make_parser().parse_args(
        [
            str(ref_path),
            "-i",
            str(bad_path),
            str(good_path),
            "--rank-only",
            "--json",
        ]
    )
    res = run(args)
    assert res["retval"] == 0

    captured = capsys.readouterr()
    # Must parse cleanly as JSON without any ASCII ranking table prepended.
    data = json.loads(captured.out)
    assert data["multi_mode"] is True
    assert data["best_candidate"]["input_name"] == "good.srt"
    assert len(data["candidates"]) == 2
    assert data["candidates"][0]["rank"] == 1
    assert data["candidates"][0]["input_name"] == "good.srt"


def test_json_output_file_in_multi_mode(tmp_path, capsys):
    ref_path, good_path, bad_path = _make_ref_and_srts(tmp_path)
    out_srt = tmp_path / "winner.srt"
    json_path = tmp_path / "nested" / "result.json"

    args = make_parser().parse_args(
        [
            str(ref_path),
            "-i",
            str(bad_path),
            str(good_path),
            "-o",
            str(out_srt),
            "--json-output",
            str(json_path),
        ]
    )
    res = run(args)
    assert res["retval"] == 0
    assert out_srt.exists()
    assert json_path.exists()
    assert capsys.readouterr().out == ""

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["output_path"] == str(out_srt)
    assert data["best_candidate"]["input_name"] == "good.srt"


def test_json_stdout_rejected_when_subtitles_written_to_stdout(tmp_path):
    ref_path, good_path, _ = _make_ref_and_srts(tmp_path)
    args = make_parser().parse_args([str(ref_path), "-i", str(good_path), "--json"])
    res = run(args)
    assert res["retval"] == 1


def test_serialize_result_json_handles_numpy_and_non_finite():
    raw = {
        "retval": np.int64(0),
        "offset_seconds": np.float64(1.25),
        "bad_float": float("nan"),
        "flag": np.bool_(True),
        "reference_pipe": object(),
        "candidates": [{"score": np.float32(99.5), "output_subs": object()}],
    }
    parsed = json.loads(serialize_result_json(raw))
    assert parsed["retval"] == 0
    assert parsed["offset_seconds"] == 1.25
    assert parsed["bad_float"] is None
    assert parsed["flag"] is True
    assert "reference_pipe" not in parsed
    assert "output_subs" not in parsed["candidates"][0]


def test_json_stdout_rejected_for_single_subtitle_with_save_all(tmp_path):
    ref_path, good_path, _ = _make_ref_and_srts(tmp_path)
    args = make_parser().parse_args(
        [str(ref_path), "-i", str(good_path), "--save-all", "--json"]
    )
    res = run(args)
    assert res["retval"] == 1


def test_json_stdout_rejected_with_extract_gui_and_vlc_modes(tmp_path):
    ref_path, good_path, _ = _make_ref_and_srts(tmp_path)
    out_path = tmp_path / "out.srt"

    for extra_args in (
        ["--extract-subs-from-stream", "s:0", "-o", str(out_path), "--json"],
        ["-i", str(good_path), "-o", str(out_path), "--gui-mode", "--json"],
        ["-i", str(good_path), "-o", str(out_path), "--vlc-mode", "--json"],
    ):
        args = make_parser().parse_args([str(ref_path)] + extra_args)
        res = run(args)
        assert res["retval"] == 1


def test_json_output_directory_rejected_before_sync(tmp_path):
    ref_path, good_path, _ = _make_ref_and_srts(tmp_path)
    out_path = tmp_path / "out.srt"
    args = make_parser().parse_args(
        [
            str(ref_path),
            "-i",
            str(good_path),
            "-o",
            str(out_path),
            "--json-output",
            str(tmp_path),
        ]
    )
    res = run(args)
    assert res["retval"] == 1
    assert not out_path.exists()


def test_json_stdout_is_ascii_safe_for_unicode_paths(tmp_path, capsys):
    ref_path, good_path, _ = _make_ref_and_srts(tmp_path)
    uni_in = tmp_path / "映画_input.srt"
    uni_out = tmp_path / "映画_output.srt"
    uni_in.write_text(good_path.read_text(encoding="utf-8"), encoding="utf-8")

    args = make_parser().parse_args(
        [str(ref_path), "-i", str(uni_in), "-o", str(uni_out), "--json"]
    )
    res = run(args)
    assert res["retval"] == 0

    raw_stdout = capsys.readouterr().out
    # Pure ASCII ensures Windows cp1252 / ASCII pipes never raise UnicodeEncodeError.
    raw_stdout.encode("ascii")
    data = json.loads(raw_stdout)
    assert data["output_path"] == str(uni_out)


def test_json_reference_source_updates_when_audio_fallback_wins(tmp_path, capsys):
    from unittest.mock import patch
    from ffsubsync.sklearn_shim import Pipeline

    ref_path, good_path, _ = _make_ref_and_srts(tmp_path)
    out_path = tmp_path / "out.srt"
    loaded = np.load(ref_path)
    good_speech = np.array(loaded["speech"], copy=True)
    loaded.close()

    # Fake reference transformer that initially succeeded with poor embedded subs,
    # then falls back to audio speech that matches good_path cleanly.
    class _FakeEmbeddedWithAudioFallback:
        used_embedded_subs_ = True
        can_fallback_to_audio = True
        reference_source_ = "embedded_text"
        alt_video_speech_results_ = []
        num_frames = None

        def fit(self, *_):
            return self

        def transform(self, *_):
            # Unrelated sparse signal -> low SNR -> triggers fallback_to_audio
            bad = np.zeros_like(good_speech)
            bad[10:20] = 1.0
            return bad

        def fallback_to_audio(self, _fname):
            return good_speech, []

    fake_pipe = Pipeline([("speech_extract", _FakeEmbeddedWithAudioFallback())])
    args = make_parser().parse_args(
        [str(ref_path), "-i", str(good_path), "-o", str(out_path), "--json"]
    )
    res = run(args, reference_pipe=fake_pipe)
    assert res["retval"] == 0
    assert res["sync_was_successful"] is True
    assert res["reference_source"] == "audio"

    data = json.loads(capsys.readouterr().out)
    assert data["reference_source"] == "audio"

    # Also verify PGSSpeechTransformer sets reference_source_ accurately by codec.
    from ffsubsync.speech_transformers import PGSSpeechTransformer

    for codec, expected in (
        ("hdmv_pgs_subtitle", "pgs"),
        ("dvd_subtitle", "vobsub"),
        ("dvb_subtitle", "dvb"),
    ):
        pgs = PGSSpeechTransformer(sample_rate=SAMPLE_RATE, ref_stream="0:s:0")
        with patch(
            "ffsubsync.speech_transformers._probe_stream_codec", return_value=codec
        ), patch(
            "ffsubsync.speech_transformers._get_dvd_timings_via_ffprobe",
            return_value=[(1.0, 2.0)],
        ), patch(
            "ffsubsync.speech_transformers._get_pgs_timings_via_ffprobe",
            return_value=[(1.0, 2.0)],
        ):
            pgs.fit("movie.mkv")
        assert pgs.reference_source_ == expected


def test_json_single_mode_reports_output_path_and_reasons_on_low_quality(
    tmp_path, capsys
):
    ref_path, good_path, _ = _make_ref_and_srts(tmp_path)
    out_path = tmp_path / "unmodified.srt"

    args = make_parser().parse_args(
        [
            str(ref_path),
            "-i",
            str(good_path),
            "-o",
            str(out_path),
            "--skip-sync-on-low-quality",
            "--quality-max-offset-seconds",
            "0.5",
            "--json",
        ]
    )
    res = run(args)
    assert res["retval"] == 0
    assert res["sync_was_successful"] is False
    assert res["output_path"] == str(out_path)
    assert res["low_quality_reasons"]
    assert out_path.exists()

    data = json.loads(capsys.readouterr().out)
    assert data["output_path"] == str(out_path)
    assert data["low_quality_reasons"]
