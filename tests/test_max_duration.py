# -*- coding: utf-8 -*-
from datetime import timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import srt

from ffsubsync.constants import DEFAULT_FRAME_RATE, DEFAULT_VAD, SAMPLE_RATE
from ffsubsync.ffsubsync import make_parser, make_reference_pipe, run
from ffsubsync.generic_subtitles import GenericSubtitle
from ffsubsync.quality import compute_quality_metrics
from ffsubsync.speech_transformers import (
    PGSSpeechTransformer,
    VideoSpeechTransformer,
    _get_dvd_timings_via_ffprobe,
    _get_pgs_timings_via_ffprobe,
)


def _transformer(**overrides):
    kwargs = dict(
        vad="webrtc",
        sample_rate=SAMPLE_RATE,
        frame_rate=DEFAULT_FRAME_RATE,
        non_speech_label=0.0,
    )
    kwargs.update(overrides)
    return VideoSpeechTransformer(**kwargs)


def test_no_max_duration_omits_t_flag():
    args = _transformer()._build_ffmpeg_args("movie.mkv")
    assert "-t" not in args


def test_max_duration_adds_input_side_t_flag():
    args = _transformer(max_duration_seconds=600)._build_ffmpeg_args("movie.mkv")
    # -t must precede -i so ffmpeg limits how much input it reads/downloads
    assert "-t" in args
    t_idx = args.index("-t")
    i_idx = args.index("-i")
    assert t_idx < i_idx
    assert args[t_idx + 1] == str(timedelta(seconds=600))


def test_max_duration_t_value_is_formatted_like_start_seconds():
    # both -ss and -t use timedelta formatting, so fractional seconds survive
    args = _transformer(
        start_seconds=5, max_duration_seconds=12.5
    )._build_ffmpeg_args("movie.mkv")
    assert args[args.index("-t") + 1] == str(timedelta(seconds=12.5))
    assert args[args.index("-ss") + 1] == str(timedelta(seconds=5))


def test_cli_parses_max_duration_seconds():
    args = make_parser().parse_args(
        ["movie.mkv", "--max-duration-seconds", "600"]
    )
    assert args.max_duration_seconds == 600.0
    # default is None (process the whole reference)
    assert make_parser().parse_args(["movie.mkv"]).max_duration_seconds is None


def test_make_reference_pipe_threads_max_duration_into_transformer():
    args = make_parser().parse_args(
        ["movie.mkv", "--vad", DEFAULT_VAD, "--max-duration-seconds", "120"]
    )
    pipe = make_reference_pipe(args)
    transformer = pipe.named_steps["speech_extract"]
    assert isinstance(transformer, VideoSpeechTransformer)
    assert transformer.max_duration_seconds == 120.0


def test_make_reference_pipe_threads_max_duration_into_pgs_transformer():
    args = make_parser().parse_args(
        ["movie.mkv", "--pgs-ref-stream", "s:0", "--max-duration-seconds", "900"]
    )
    pipe = make_reference_pipe(args)
    transformer = pipe.named_steps["speech_extract"]
    assert isinstance(transformer, PGSSpeechTransformer)
    assert transformer.max_duration_seconds == 900.0


def test_embedded_subs_extraction_passes_input_side_t_when_max_duration_set():
    captured_cmds = []

    def fake_popen(cmd, **kwargs):
        captured_cmds.append(cmd)
        proc = MagicMock()
        proc.returncode = 0
        proc.communicate.return_value = (b"", b"")
        return proc

    t = _transformer(vad="subs_then_webrtc", start_seconds=10, max_duration_seconds=900)
    with patch("ffsubsync.speech_transformers.subprocess.Popen", side_effect=fake_popen):
        t._extract_embedded_subs_single_pass("http://localhost/movie.mkv", ["0:s:0"])
        t._extract_embedded_subs_per_stream("http://localhost/movie.mkv", ["0:s:0"])

    assert len(captured_cmds) == 2
    expected_t = str(timedelta(seconds=910))
    for cmd in captured_cmds:
        assert "-t" in cmd
        assert cmd.index("-t") < cmd.index("-i")
        assert cmd[cmd.index("-t") + 1] == expected_t


def test_pgs_and_dvd_ffprobe_pass_read_intervals_and_clip_timings():
    with patch("ffsubsync.speech_transformers.ffmpeg.probe") as mock_probe:
        mock_probe.return_value = {
            "packets": [
                {"pts_time": "10.0", "duration_time": "2.0", "size": "200"},
                {"pts_time": "899.0", "duration_time": "3.0", "size": "200"},
                {"pts_time": "950.0", "duration_time": "2.0", "size": "200"},
            ]
        }
        timings = _get_pgs_timings_via_ffprobe(
            "movie.mkv", "0:s:0", max_end_seconds=900.0
        )
        assert mock_probe.call_args.kwargs["read_intervals"] == "%+900.0"
        assert timings == [(10.0, 12.0), (899.0, 900.0)]

    with patch("ffsubsync.speech_transformers.ffmpeg.probe") as mock_probe:
        mock_probe.return_value = {
            "frames": [
                {
                    "pts_time": "5.0",
                    "start_display_time": 0,
                    "end_display_time": 2000,
                    "num_rects": 1,
                },
                {
                    "pts_time": "920.0",
                    "start_display_time": 0,
                    "end_display_time": 2000,
                    "num_rects": 1,
                },
            ]
        }
        timings = _get_dvd_timings_via_ffprobe(
            "movie.mkv", "0:s:0", max_end_seconds=900.0
        )
        assert mock_probe.call_args.kwargs["read_intervals"] == "%+900.0"
        assert timings == [(5.0, 7.0)]


def test_partial_reference_skips_bogus_length_framerate_and_scores_high(tmp_path):
    # Build a 40-minute subtitle timeline, but truncate the reference to 10 minutes
    # (600s) to simulate syncing against the first chunk of a streaming download.
    rng = np.random.default_rng(123)
    intervals = []
    t = 5.0
    while t < 2400.0:
        dur = float(rng.uniform(1.5, 3.0))
        gap = float(rng.uniform(3.0, 7.0))
        intervals.append((t, t + dur))
        t += dur + gap

    partial_dur_s = 600.0
    ref_len = int(partial_dur_s * SAMPLE_RATE)
    ref = np.zeros(ref_len, dtype=np.float64)
    for a, b in intervals:
        if a >= partial_dur_s:
            break
        ia = int(round(a * SAMPLE_RATE))
        ib = min(ref_len, int(round(b * SAMPLE_RATE)))
        ref[ia:ib] = 1.0

    # Save reference speech as .npz and build a shifted full-length .srt (+4.0s)
    ref_path = tmp_path / "partial_ref.npz"
    np.savez_compressed(ref_path, speech=ref)

    subs = []
    for i, (a, b) in enumerate(intervals, start=1):
        subs.append(
            srt.Subtitle(
                index=i,
                start=timedelta(seconds=a + 4.0),
                end=timedelta(seconds=b + 4.0),
                content="Dialogue line number %d here." % i,
            )
        )
    srt_in = tmp_path / "full_movie.srt"
    srt_out = tmp_path / "synced.srt"
    srt_in.write_text(srt.compose(subs), encoding="utf-8")

    args = make_parser().parse_args(
        [
            str(ref_path),
            "-i",
            str(srt_in),
            "-o",
            str(srt_out),
            "--max-duration-seconds",
            str(partial_dur_s),
        ]
    )
    res = run(args)
    assert res["sync_was_successful"] is True
    assert abs(res["offset_seconds"] - (-4.0)) < 0.25
    assert abs(res["framerate_scale_factor"] - 1.0) < 1e-6
    assert res["overall_score"] >= 80
    assert res["quality"]["sync"]["score"] >= 80
    assert res["quality"]["subtitle"]["metrics"]["timeline_coverage"] >= 80


def test_compute_quality_metrics_partial_reference_ignores_post_window_cues():
    rng = np.random.default_rng(7)
    intervals = []
    t = 2.0
    while t < 1800.0:
        dur = float(rng.uniform(1.5, 2.5))
        gap = float(rng.uniform(2.0, 5.0))
        intervals.append((t, t + dur))
        t += dur + gap

    partial_dur_s = 300.0
    ref = np.zeros(int(partial_dur_s * SAMPLE_RATE), dtype=np.float64)
    for a, b in intervals:
        if a >= partial_dur_s:
            break
        ref[int(round(a * SAMPLE_RATE)) : min(len(ref), int(round(b * SAMPLE_RATE)))] = 1.0

    cues = [
        GenericSubtitle.wrap_inner_subtitle(
            srt.Subtitle(
                index=i + 1,
                start=timedelta(seconds=a),
                end=timedelta(seconds=b),
                content="Sample dialogue cue %d." % (i + 1),
            )
        )
        for i, (a, b) in enumerate(intervals)
    ]

    q_full = compute_quality_metrics(
        ref,
        cues,
        sample_rate=SAMPLE_RATE,
        best_peak_snr=18.0,
        best_peak_margin=9.0,
        sync_was_successful=True,
        partial_reference=False,
    )
    q_partial = compute_quality_metrics(
        ref,
        cues,
        sample_rate=SAMPLE_RATE,
        best_peak_snr=18.0,
        best_peak_margin=9.0,
        sync_was_successful=True,
        partial_reference=True,
    )

    assert q_partial["sync"]["score"] >= 85
    assert q_partial["subtitle"]["metrics"]["timeline_coverage"] >= 85
    assert q_partial["sync"]["score"] > q_full["sync"]["score"] + 30


def test_max_duration_does_not_raise_explicit_low_min_embedded_subtitle_cues():
    import io

    subs = [
        srt.Subtitle(
            index=i + 1,
            start=timedelta(seconds=float(i * 5 + 1)),
            end=timedelta(seconds=float(i * 5 + 3)),
            content="Line %d" % (i + 1),
        )
        for i in range(6)
    ]
    srt_bytes = srt.compose(subs).encode("utf-8")

    t = _transformer(
        vad="subs_then_webrtc",
        max_duration_seconds=900,
        min_embedded_subtitle_cues=5,
    )
    with patch.object(
        t, "_probe_embedded_subtitle_streams", return_value=["0:s:0"]
    ), patch.object(
        t,
        "_extract_embedded_subs_single_pass",
        return_value=[("0:s:0", io.BytesIO(srt_bytes))],
    ):
        t.try_fit_using_embedded_subs("movie.mkv")

    assert t.used_embedded_subs_ is True
    assert t.reference_source_ == "embedded_text"

