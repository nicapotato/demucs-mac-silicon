"""The tone meter, and the frame-locked comb it measures in worker-c output.

Baseline for the model tests (worker-c, 12 s synthetic clip, shifts 0, blocks of 128
periods): the stems that should be silent (bass, vocals, piano) are 100% locked at
-92 to -103 dBFS; no audible stem is. ``--decomb`` takes those bands down by 7 to
16 dB and to 0% locked, and changes drums and other by nothing at PCM16.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from scripts import comb_meter
from worker_py import parity
from worker_py.c_export import write_wav_pcm16

SR = comb_meter.SAMPLE_RATE
# Short blocks: the 12 s parity clip holds three of them.
CLIP_BLOCK_PERIODS = 128
# A locked band louder than this is the fault this meter was written for: the
# August stem sets had it at -65 dBFS, current workers leave it under -90.
MAX_LOCKED_DBFS = -85.0
MIN_DECOMB_DROP_DB = 6.0


def noise(seconds: float, rms: float, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(int(seconds * SR)) * rms


def comb(samples: int, rms: float, period: int, band: tuple[float, float], seed: int = 1):
    """A signal repeating every ``period`` samples, with its power inside ``band``."""
    rng = np.random.default_rng(seed)
    lines = np.arange(
        int(np.ceil(band[0] * period / SR)), int(np.floor(band[1] * period / SR))
    )
    spectrum = np.zeros(period // 2 + 1, dtype=np.complex128)
    spectrum[lines] = np.exp(2j * np.pi * rng.random(lines.size))
    pattern = np.fft.irfft(spectrum, period)
    pattern *= rms / np.sqrt(np.mean(pattern**2))
    return np.tile(pattern, samples // period + 1)[:samples]


def row(rows: list[dict[str, float]], lo_hz: float) -> dict[str, float]:
    return next(r for r in rows if r["band_lo_hz"] == lo_hz)


def test_noise_alone_is_not_locked():
    rows = comb_meter.measure(noise(30, 0.1))
    assert [r["band_lo_hz"] for r in rows] == [2000.0, 11000.0]
    for r in rows:
        assert abs(r["over_control_db"]) < 1.5
        assert r["locked_pct"] == 0.0
        assert r["blocks"] == 5.0


def test_comb_is_found_at_its_level_in_its_band():
    x = noise(30, 1e-4)
    x += comb(x.size, 1e-3, comb_meter.PERIOD, (11000.0, 16000.0))
    high = row(comb_meter.measure(x), 11000.0)
    assert high["level_dbfs"] == pytest.approx(-60.0, abs=0.5)
    assert high["peak_dbfs"] == pytest.approx(-60.0, abs=0.5)
    assert high["locked_pct"] == 100.0
    assert high["over_control_db"] > 20.0
    low = row(comb_meter.measure(x), 2000.0)
    assert low["locked_pct"] == 0.0
    assert low["level_dbfs"] < -90.0


def test_comb_under_the_music_still_shows():
    # 20 dB below the noise in every sample, but it survives the fold and noise does not.
    x = noise(30, 1e-2)
    x += comb(x.size, 1e-3, comb_meter.PERIOD, (2000.0, 11000.0))
    low = row(comb_meter.measure(x), 2000.0)
    assert low["locked_pct"] == 100.0
    assert low["level_dbfs"] == pytest.approx(-60.0, abs=1.0)


def test_other_periods_are_not_reported():
    # Repeats every 1000 samples: steady tones, but not the model's frame rate.
    x = noise(30, 1e-4)
    x += comb(x.size, 1e-3, 1000, (2000.0, 16000.0))
    for r in comb_meter.measure(x):
        assert r["locked_pct"] == 0.0


def test_too_short_raises():
    with pytest.raises(ValueError, match="shorter than one"):
        comb_meter.measure(noise(3, 0.1))
    assert comb_meter.measure(noise(3.1, 0.1), block_periods=128)


def test_wav_is_read_on_the_ffmpeg_mono_scale(tmp_path):
    x = (noise(1, 0.1)).astype(np.float32)
    write_wav_pcm16(tmp_path / "stereo.wav", np.stack([x, x]), SR)
    write_wav_pcm16(tmp_path / "mono.wav", x, SR)
    mono = comb_meter.load_mono(tmp_path / "mono.wav")
    stereo = comb_meter.load_mono(tmp_path / "stereo.wav")
    assert mono.size == stereo.size == x.size
    # `ffmpeg -ac 1` sums L and R times sqrt(1/2).
    assert np.allclose(stereo, mono * np.sqrt(2.0), atol=1e-4)


def test_folder_reports_every_stem_and_the_mix(tmp_path, capsys):
    folder = tmp_path / "song"
    quiet = noise(7, 1e-4, seed=2)
    stems = {
        "drums": noise(7, 0.01, seed=3),
        "vocals": quiet + comb(quiet.size, 1e-3, comb_meter.PERIOD, (11000.0, 16000.0)),
        "guitar": noise(7, 0.005, seed=4),
    }
    for name, audio in stems.items():
        write_wav_pcm16(folder / f"{name}.wav", audio.astype(np.float32), SR)

    assert comb_meter.main([str(folder), "--without", "guitar", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [r["name"] for r in report] == [
        "song/drums", "song/vocals", "song/guitar", "song/mix -guitar",
    ]
    by_name = {r["name"]: r["bands"] for r in report}
    assert row(by_name["song/vocals"], 11000.0)["locked_pct"] == 100.0
    assert row(by_name["song/drums"], 11000.0)["locked_pct"] == 0.0
    # The comb is 20 dB under the drums, yet the mix still shows it.
    assert row(by_name["song/mix -guitar"], 11000.0)["locked_pct"] == 100.0

    assert comb_meter.main([str(folder / "drums.wav")]) == 0
    assert "drums.wav" in capsys.readouterr().out


def test_short_file_is_an_error_not_a_crash(tmp_path, capsys):
    write_wav_pcm16(tmp_path / "short.wav", noise(1, 0.1).astype(np.float32), SR)
    assert comb_meter.main([str(tmp_path / "short.wav")]) == 1
    assert "shorter than one" in capsys.readouterr().err


def measure_stems(out_dir, track: str = "clip") -> dict[str, list[dict[str, float]]]:
    measured = {}
    for name, audio in comb_meter.collect([out_dir / track], []):
        stem = name.split("/", 1)[1]
        measured[stem] = comb_meter.measure(audio, block_periods=CLIP_BLOCK_PERIODS)
    return measured


def locked_bands(measured: dict[str, list[dict[str, float]]]) -> dict[tuple[str, float], float]:
    """(stem, band) -> level, for every band where the comb stands out all the time."""
    return {
        (stem, r["band_lo_hz"]): r["level_dbfs"]
        for stem, rows in measured.items()
        for r in rows
        if r["locked_pct"] == 100.0
    }


@pytest.fixture(scope="module")
def c_plain(model_cache, c_worker, clip_wav, tmp_path_factory):
    out = tmp_path_factory.mktemp("c_plain")
    parity.run_worker([str(c_worker)], clip_wav, out)
    return out


@pytest.mark.model
@pytest.mark.c_worker
def test_c_worker_comb_stays_inaudible(c_plain):
    measured = measure_stems(c_plain)
    assert set(measured) == {*parity.SOURCES, "mix"}
    for (stem, band), level in locked_bands(measured).items():
        assert level < MAX_LOCKED_DBFS, f"{stem} {band:.0f} Hz: comb at {level:.1f} dBFS"
    for r in measured["mix"]:
        assert r["locked_pct"] == 0.0, f"comb audible in the stem mix: {r}"


@pytest.mark.model
@pytest.mark.c_worker
def test_c_worker_no_decomb_is_the_default(c_worker, c_plain, clip_wav, tmp_path):
    parity.run_worker([str(c_worker)], clip_wav, tmp_path, extra=["--no-decomb"])
    for src in parity.SOURCES:
        default = (c_plain / "clip" / f"{src}.wav").read_bytes()
        assert (tmp_path / "clip" / f"{src}.wav").read_bytes() == default, src


@pytest.mark.model
@pytest.mark.c_worker
def test_c_worker_decomb_removes_the_comb_and_nothing_else(c_worker, c_plain, clip_wav, tmp_path):
    parity.run_worker([str(c_worker)], clip_wav, tmp_path, extra=["--decomb"])
    before = measure_stems(c_plain)
    after = measure_stems(tmp_path)

    was_locked = locked_bands(before)
    assert was_locked, "baseline has no locked band: the clip no longer shows the comb"
    assert locked_bands(after) == {}
    for (stem, band), level in was_locked.items():
        now = row(after[stem], band)["level_dbfs"]
        assert level - now >= MIN_DECOMB_DROP_DB, f"{stem} {band:.0f} Hz: {level:.1f} -> {now:.1f}"

    plain = parity.load_stems(c_plain, "clip")
    clean = parity.load_stems(tmp_path, "clip")
    for src in parity.SOURCES:
        removed = plain[src] - clean[src]
        removed_rms = float(np.sqrt(np.mean(removed**2)))
        # Whatever was taken out is far below a PCM16 step on average ...
        assert removed_rms < 10 ** (-90 / 20), f"{src}: removed {removed_rms:.2e} RMS"
        # ... and the stems that carry the clip's audio are untouched.
        if float(np.sqrt(np.mean(plain[src] ** 2))) > 10 ** (-40 / 20):
            assert float(np.abs(removed).max()) <= 1.0 / 32768.0, src
