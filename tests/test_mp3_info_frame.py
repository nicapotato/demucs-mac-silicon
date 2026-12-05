"""worker-c MP3 stems carry LAME's info frame, so players start on the first sample.

Without it the reserved first frame decodes as silence and the encoder delay is not
trimmed: dr_mp3 (Rock N Roller's decoder) and ffmpeg both played stems 2257 samples
(51 ms) late.
"""
from __future__ import annotations

import struct

import pytest

from worker_py import parity

SAMPLES_PER_FRAME = 1152
INFO_OFFSET = 36  # MPEG-1 stereo: 4 header bytes + 32 of side info
LAME_ENCODER_DELAY = 576

pytestmark = [pytest.mark.model, pytest.mark.c_worker]


def test_c_mp3_has_info_frame_with_delay_and_padding(model_cache, c_worker, clip_wav, tmp_path):
    parity.run_worker([str(c_worker)], clip_wav, tmp_path / "wav")
    parity.run_worker([str(c_worker)], clip_wav, tmp_path / "mp3", extra=["--mp3"])
    samples = parity.load_stems(tmp_path / "wav", "clip")["drums"].shape[-1]

    for src in parity.SOURCES:
        data = (tmp_path / "mp3" / "clip" / f"{src}.mp3").read_bytes()
        assert data[0] == 0xFF and data[1] & 0xE0 == 0xE0, "not an MPEG frame header"
        assert data[INFO_OFFSET : INFO_OFFSET + 4] == b"Info", f"{src}: no info frame"
        flags, frames = struct.unpack(">II", data[INFO_OFFSET + 4 : INFO_OFFSET + 12])
        assert flags & 1, "frame count missing"

        lame = data.index(b"LAME", INFO_OFFSET)
        gap = data[lame + 21 : lame + 24]
        delay = (gap[0] << 4) | (gap[1] >> 4)
        padding = ((gap[1] & 0x0F) << 8) | gap[2]
        assert delay == LAME_ENCODER_DELAY
        # Every audio frame, less the encoder delay and the padding, is the stem itself.
        assert frames * SAMPLES_PER_FRAME - delay - padding == samples, src
