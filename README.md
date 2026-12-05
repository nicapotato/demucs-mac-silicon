# demucs-mac-silicon

Apple Silicon Demucs workers, consumed by [demucs-ui-app](https://github.com/nicapotato/demucs-ui-app):

| Worker | What it is |
|---|---|
| **worker-py** (`worker_py/`) | Thin wrapper over **upstream [demucs-mlx](https://github.com/ssmall256/demucs-mlx), pinned exactly**. Adds the GUI contract (JSON progress events, MP3, `--track-name`). Frozen with PyInstaller. |
| **worker-c** (`worker-c/`) | Independent C implementation of htdemucs_6s on [mlx-c](https://github.com/ml-explore/mlx-c). ~30 MB, no Python. |

The standalone GUI lives in **demucs-ui-app**. Windows CUDA lives in
[demucs-windows](https://github.com/nicapotato/demucs-windows). Version: [`project.conf`](project.conf).

demucs-mlx is no longer vendored or forked here. See **[docs/upgrading.md](docs/upgrading.md)**
for how upstream changes are tracked and how to be sure they work.

## Requirements

- macOS on Apple Silicon, Python >= 3.10, [uv](https://docs.astral.sh/uv/)
- CMake + Xcode command line tools (worker-c only)
- Homebrew `lame` + `mpg123` for worker-c MP3 (`make native-deps`)

## Quick start

```bash
make sync                 # uv sync --extra dev --extra freeze
make native-deps          # brew install lame mpg123 (worker-c --mp3)
make models-fetch         # upstream weights -> models/mlx-cache (digest-checked)
uv run demucs-mlx-worker song.wav -o out -n htdemucs_6s
```

Also `python -m worker_py ...`. Options:

```
-n, --name            Model name (default: htdemucs_6s)
-o, --out             Output directory (default: separated)
--track-name NAME     Output subfolder (default: input stem)
--shifts N            Random shifts (default: 1)       --seed N
--overlap F           Overlap ratio (default: 0.25)    --segment SECONDS
-b, --batch-size      int or auto (default: auto)
--no-split            Disable chunked inference
--attention fp16|fp32 Attention kernel precision (upstream default: fp16)
--compile/--no-compile
--mp3 [--mp3-bitrate N]   MP3 stems instead of WAV
--progress-json       Line-delimited JSON events on stdout (the GUI contract)
--prefetch-tracks N   Accepted and ignored (GUI compatibility)
--offline             Never download weights
--list-models
```

JSON events (`worker_py/events.py`; worker-c emits the same stream):
`status` (`loading_model`, `model_ready`), `loading`, `separating` (`done`, `total`, `pct`),
`writing`, `done`, `error`.

Environment:

| Variable | Purpose |
|---|---|
| `DEMUCS_MLX_CACHE_DIR` | Upstream weights cache (wins) |
| `DEMUCS_MLX_CACHE` | GUI's historic name. Used as the cache dir, or `<dir>/mlx` if `<dir>` holds a C-worker export |
| `DEMUCS_MLX_NO_DOWNLOAD=1` | Never download weights (same as `--offline`) |
| `DEMUCS_MLX_PYTHON` | Python used by `scripts/freeze_worker.sh` |
| `DEMUCS_MLX_WORKER_DIST` | Freeze output dir (default `dist/worker`) |

## Output quality

htdemucs works on STFT frames 1024 samples apart, and what it adds identically to every frame
comes out as steady tones at multiples of 43.07 Hz. `scripts/comb_meter.py` measures that comb:

```bash
uv run python scripts/comb_meter.py STEMS_DIR --without guitar   # every stem, plus the mix
```

It reports, per band, the level of the part that repeats every 1024 samples, how far that is
above the same measurement at 1019 and 1031 samples, and the share of the song where it stands
out ("locked"). Current workers leave it at -98 dBFS or lower, in stems that are otherwise
silent. `tests/test_comb_meter.py` fails if a locked band rises above -85 dBFS.

worker-c only:

- `--decomb` subtracts each segment's comb before the segments are added together
  (`worker-c/src/decomb.c`). Off by default: on full songs it lowers the comb by 9 to 12 dB,
  which is inaudible either way. `--no-decomb` is the default spelled out.
- Input that is not 44.1 kHz is converted with a Kaiser-windowed sinc resampler (flat within
  0.1 dB to 20 kHz, images and aliases below -90 dB; `worker-c/build/test_resample`).
  Stems are written at 44.1 kHz.
- MP3 stems start with LAME's info frame (encoder delay and padding), so dr_mp3 and ffmpeg
  decode exactly the stem's samples. Without it they played 2257 samples (51 ms) late.
  worker-py's MP3s (lameenc) have no info frame and decode 1105 samples (25 ms) late.

## Build

```bash
make worker-pyinstaller   # frozen worker-py  -> dist/worker/demucs_mlx_worker/
make worker               # worker-c + metallib -> dist/worker/demucs_mlx_worker (file)
make models-export        # C weights/config/keys + models/export_manifest.json
```

## Verify and upgrade upstream

```bash
make verify          # lint, drift check, C build+tests, frozen build, parity + contract tests
make upgrade-check   # after bumping the demucs-mlx pin: relock, contract check, re-record, verify
```

A weekly workflow (`upstream-watch`) opens a PR when PyPI has a newer demucs-mlx.

## Release

Bump `VERSION` in `project.conf`, then:

```bash
make release-watch
```

Runs the same gate, then tags `v$VERSION` and publishes the frozen worker-py zip, the
worker-c zip, upstream-format weights (`htdemucs_6s.safetensors` + `_config.json`),
the C-worker export (`htdemucs_6s.c.safetensors` + `htdemucs_6s.json`), and
`export_manifest.json` (pinned upstream version and hashes) on a GitHub Release.

## Documentation

- Upstream tracking: `docs/upgrading.md`
- Development: `docs/development.md`
- Release: `docs/release.md`
- Platform notes: `docs/platform.md`
- Python API (upstream's): `docs/api.md`
- Patches we want upstream: `upstream-patches/README.md`

## License

MIT. Built on [demucs-mlx](https://github.com/ssmall256/demucs-mlx) and
[Demucs](https://github.com/adefossez/demucs) by Meta Research. See `LICENSE`.
