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


def test_embedded_subs_extraction_passes_output_side_t_when_max_duration_set():
    captured_cmds = []

    def fake_popen(cmd, **kwargs):
        captured_cmds.append(cmd)
        proc = MagicMock()
        proc.returncode = 0
        proc.communicate.return_value = (b"", b"")
        return proc

    t = _transformer(vad="subs_then_webrtc", start_seconds=10, max_duration_seconds=900)
    with patch("ffsubsync.speech_transformers.subprocess.Popen", side_effect=fake_popen):
        t._extract_embedded_subs_single_pass(
            "http://localhost/movie.mkv", ["0:2", "0:3"]
        )
        t._extract_embedded_subs_per_stream("http://localhost/movie.mkv", ["0:2"])

    assert len(captured_cmds) == 2
    expected_t = str(timedelta(seconds=910))
    # Single-pass: output-side -t after -i for every mapped subtitle stream
    single_cmd = captured_cmds[0]
    i_idx = single_cmd.index("-i")
    t_positions = [idx for idx, tok in enumerate(single_cmd) if tok == "-t"]
    assert len(t_positions) == 2
    for pos in t_positions:
        assert pos > i_idx
        assert single_cmd[pos + 1] == expected_t

    # Per-stream: output-side -t after -i
    per_cmd = captured_cmds[1]
    assert "-t" in per_cmd
    assert per_cmd.index("-t") > per_cmd.index("-i")
    assert per_cmd[per_cmd.index("-t") + 1] == expected_t


def test_embedded_subs_single_pass_stops_early_via_pacing_stream():
    import io

    captured_cmds = []
    terminated = []
    sample_srt = (
        b"1\n00:00:02,000 --> 00:00:04,000\nHello world\n\n"
        b"2\n00:00:18,000 --> 00:00:19,500\nStill inside window\n\n"
    )

    def fake_popen(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        # Write sample SRT into the first subtitle output file to simulate -flush_packets 1
        out_path = cmd[-1]
        with open(out_path, "wb") as f:
            f.write(sample_srt)

        class _PacedProc:
            returncode = 1  # Windows terminate() sets non-zero exit code

            def __init__(self):
                self.stdout = io.BytesIO(
                    b"# timecode format v2\n0.000\n10000.000\n22500.000\n90000.000\n"
                )

            def terminate(self):
                terminated.append(True)

            def wait(self, timeout=None):
                return self.returncode

        return _PacedProc()

    t = _transformer(vad="subs_then_webrtc", start_seconds=0, max_duration_seconds=20)
    t._last_probe_pacing_stream_ = "0:1"
    with patch("ffsubsync.speech_transformers.subprocess.Popen", side_effect=fake_popen):
        buffers = t._extract_embedded_subs_single_pass(
            "http://localhost/movie.mkv", ["0:2"]
        )

    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "mkvtimestamp_v2" in cmd
    assert "-flush_packets" in cmd
    assert terminated == [True]
    assert buffers is not None and len(buffers) == 1
    assert buffers[0][0] == "0:2"
    assert buffers[0][1].getvalue() == sample_srt


def test_embedded_subs_partial_http_stream_never_reads_past_max_duration(tmp_path):
    """Real-ffmpeg regression test: embedded subtitle extraction with
    ``max_duration_seconds`` over a partial HTTP Range stream (only first 25%
    + footer available, middle blocks) must finish immediately even when an
    additional sparse subtitle track has no cues after the cap.
    """
    import http.server
    import os
    import shutil
    import subprocess
    import threading
    import pytest

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        local_dir = os.path.join(
            os.environ.get("LOCALAPPDATA", ""), "ffblindsubsync"
        )
        cand_ff = os.path.join(local_dir, "ffmpeg.exe")
        cand_fp = os.path.join(local_dir, "ffprobe.exe")
        if os.path.isfile(cand_ff) and os.path.isfile(cand_fp):
            ffmpeg_bin, ffprobe_bin = cand_ff, cand_fp
        else:
            pytest.skip("ffmpeg/ffprobe not available")

    ffmpeg_dir = os.path.dirname(ffmpeg_bin)
    full_srt = tmp_path / "full.srt"
    full_lines = []
    for i in range(1, 58):
        s = i * 2
        full_lines.append(
            "%d\n00:%02d:%02d,000 --> 00:%02d:%02d,000\nDialogue line %d\n"
            % (i, s // 60, s % 60, (s + 1) // 60, (s + 1) % 60, i)
        )
    full_srt.write_text("\n".join(full_lines), encoding="utf-8")

    early_only_srt = tmp_path / "early_only.srt"
    early_only_srt.write_text(
        "1\n00:00:02,000 --> 00:00:04,000\nOnly early cue\n",
        encoding="utf-8",
    )

    mkv_path = tmp_path / "streaming_movie.mkv"
    subprocess.run(
        [
            ffmpeg_bin,
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=120",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x180:d=120:r=24",
            "-i",
            str(full_srt),
            "-i",
            str(early_only_srt),
            "-map",
            "1:v",
            "-map",
            "0:a",
            "-map",
            "2:s",
            "-map",
            "3:s",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-b:v",
            "800k",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-c:s",
            "srt",
            str(mkv_path),
        ],
        check=True,
    )

    fsize = mkv_path.stat().st_size
    buf_end = int(fsize * 0.30)
    footer_start = max(buf_end + 1, fsize - 256 * 1024)
    stalled = {"hit": False}
    stop_stall = threading.Event()

    class _PartialTorrentHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            rng = self.headers.get("Range")
            start, end = 0, fsize - 1
            if rng and rng.startswith("bytes="):
                parts = rng[6:].split("-")
                start = int(parts[0]) if parts[0] else 0
                end = int(parts[1]) if parts[1] else fsize - 1
            length = end - start + 1
            self.send_response(206 if rng else 200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if rng:
                self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, fsize))
            self.end_headers()
            pos = start
            with open(mkv_path, "rb") as f:
                f.seek(start)
                try:
                    while pos <= end:
                        if buf_end <= pos < footer_start:
                            stalled["hit"] = True
                            stop_stall.wait(timeout=3.0)
                            break
                        want = min(16 * 1024, end - pos + 1)
                        if pos < buf_end:
                            want = min(want, buf_end - pos)
                        chunk = f.read(want)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        pos += len(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _PartialTorrentHandler)
    url = "http://127.0.0.1:%d/streaming_movie.mkv" % srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        t = _transformer(
            vad="subs_then_webrtc",
            max_duration_seconds=20.0,
            ffmpeg_path=ffmpeg_dir,
            min_embedded_subtitle_cues=5,
        )
        t.fit(url)
        assert stalled["hit"] is False
        assert t.used_embedded_subs_ is True
        assert t.reference_source_ == "embedded_text"
        speech = t.transform()
        assert len(speech) <= int(22.0 * SAMPLE_RATE)
        assert float(np.sum(speech > 0)) > 0
    finally:
        stop_stall.set()
        srv.shutdown()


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

