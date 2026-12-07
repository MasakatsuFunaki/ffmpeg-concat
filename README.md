# FFmpeg Codec Tools

Five fast, self-contained C++20 CLI video tools — `concat_videos`, `transcode`, `cut`, `split`, and `extract` — for **Windows (x64)** and **Linux (x64)**.

Full NLE suites re-encode everything on export even for a simple trim or join, while raw `ffmpeg` filter/remux invocations are verbose and error-prone. **FFmpeg Codec Tools** wraps common video workflows into clean single-command executables with sane defaults:

* **Self-contained deliverables** — FFmpeg 7.1.4 (`libavformat`, `libavcodec`, `libavfilter`, `libavutil`, `libswscale`, `libswresample`), `libx264`, `libsvtav1`, `libaom-av1`, NVIDIA `NVENC`/`NVDEC`, CPU SIMD **Neural Vision** (`FFNZ`/`FFNV v1`), and **StrikeMamba-XL** CUDA PTX kernels are **compiled directly into the executables**. Cross-platform CPU neural weights (`SpatialBoxNet`, `GlyphEmbedNet`, and `ShotChapterNet`) ship in a ~4 MiB companion `neural_models.dll` (Windows) or `neural_models.ffnv` (Linux) beside the tools; on Windows, the ~153 MiB **StrikeMamba-XL** (`FFMS v2`) weights ship in `strikemamba_model.dll` beside `extract.exe`. No external `ffmpeg` binary, no CUDA Toolkit installation, and no subscriptions.
* **Fast** — `concat_videos`, `cut` (default and `--auto-dead-air` modes), and `split` (manual, `--auto-scenes`, and `--auto-chapters` modes) use lossless stream copy with zero re-encoding; `transcode` uses NVIDIA `NVENC` + `CUDA`/`NVDEC` hardware acceleration when available with automatic CPU fallback.
* **Free & open source** — licensed under GPL-3.0, with no accounts and no telemetry.

---

## Quick Start (Prebuilt Releases)

Download the latest standalone archive for your platform from [**GitHub Releases**](https://github.com/MasakatsuFunaki/ffmpeg-concat/releases):

* **Windows (x64):** `ffmpeg-tools-v2.3.0-windows-x64.zip`
* **Linux (x64):** `ffmpeg-tools-v2.3.0-linux-x64.tar.gz`

Extract the archive anywhere (optionally add the folder to your `PATH`) and run the executables directly — nothing else needs to be installed. Running any tool with **no arguments** or with `--help` / `-h` displays its full CLI usage.

---

## Tools

### `concat_videos`

Concatenates two or more `.mp4` files into a single `.mp4` video **without re-encoding** (lossless stream copy). Input files are sorted chronologically by `YYYY-MM-DD HH-MM-SS` timestamps in their filenames, falling back to each file's last-modified timestamp.

Writes `concatenated_<YYYY-MM-DD_HH-MM-SS>.mp4` into the output directory.

**Options:**

| Flag | Description | Default |
|---|---|---|
| `--input, -i <dir>` | Input directory containing `.mp4` files (at least 2; **required**) | — |
| `--output, -o <dir>` | Output directory for `concatenated_<YYYY-MM-DD_HH-MM-SS>.mp4` (**required**) | — |
| `--help, -h` | Show help message | — |

**Examples:**
```bat
:: Windows
concat_videos.exe -i my_clips -o merged
concat_videos.exe --input "recordings\session1" --output "recordings\joined"
```
```bash
# Linux
./concat_videos -i my_clips -o merged
./concat_videos --input recordings/session1 --output recordings/joined
```

**Benchmark:** 30 GB of `.mp4` recordings concatenated in ~5 minutes on a laptop (13th Gen Intel Core i7-13650HX). Throughput is bounded by SSD I/O, not CPU.

---

### `transcode`

Re-encodes a single `.mp4` file or an entire directory of `.mp4` files into **AV1** or **H.264** (`transcoded_<YYYY-MM-DD_HH-MM-SS>.mp4`).

* **Single-pass multi-file join:** When given a directory with multiple `.mp4` files (sorted by filename date or modification time), joins all segments in a single pass via `libavfilter` `concat`, automatically normalizing mixed frame rates to the lowest segment's FPS.
* **GPU decode & encode:** Automatically uses `CUDA`/`NVDEC` hardware decoding when available on the host (with zero-copy `NVDEC → NVENC` CUDA passthrough for single-file transcodes and transparent software fallback). When `--encoder` is omitted, probes compiled AV1 encoders at runtime and selects the fastest usable one on the machine (`av1_nvenc` → `libsvtav1` → `libaom-av1`).
* **Audio:** Re-encodes audio to **AAC 192 kbps** when present, and supports silent (video-only) `.mp4` files automatically.

**Options:**

| Flag | Description | Default |
|---|---|---|
| `--input, -i <path>` | Input `.mp4` file or directory of `.mp4` files (**required**) | — |
| `--output, -o <dir>` | Output directory for `transcoded_<YYYY-MM-DD_HH-MM-SS>.mp4` (**required**) | — |
| `--crf, -q <0-51>` | Constant quality / CRF (`0` = best, `51` = smallest file) | `30` |
| `--preset, -p <preset>` | Encoder speed/quality preset | auto per encoder |
| `--encoder, -e <encoder>` | Video encoder: `av1_nvenc`, `libsvtav1`, `libaom-av1`, `h264_nvenc`, `libx264` | auto-detect AV1 |
| `--help, -h` | Show help message | — |

**Presets by encoder:**
* `av1_nvenc` / `h264_nvenc` — `p1` (fastest) to `p7` (highest quality), default: `p4`
* `libsvtav1` — `0` (slowest) to `13` (fastest), default: `6`
* `libaom-av1` — `0` (slowest) to `8` (fastest), default: `4`
* `libx264` — `ultrafast` to `veryslow`, default: `medium`

**Examples:**
```bat
:: Windows
transcode.exe -i raw_clips -o encoded
transcode.exe -i raw_clips -o encoded -q 25
transcode.exe -i raw_clips -o encoded -e av1_nvenc -p p7 -q 25
transcode.exe -i raw_clips -o encoded -e h264_nvenc -p p7 -q 20
transcode.exe -i "clips\gameplay.mp4" -o encoded -e libx264 -q 23
```
```bash
# Linux
./transcode -i raw_clips -o encoded
./transcode -i raw_clips -o encoded -q 25
./transcode -i raw_clips -o encoded -e av1_nvenc -p p7 -q 25
./transcode -i raw_clips -o encoded -e h264_nvenc -q 23
./transcode -i clips/gameplay.mp4 -o encoded -e libx264 -q 23
```

**GPU notes:**
* `av1_nvenc` requires an NVIDIA RTX 4000 series (Ada Lovelace) or newer GPU with current drivers.
* `h264_nvenc` requires an NVIDIA GTX 600 series or newer GPU with NVENC driver support.

---

### `cut`

Removes manual `[start, end]` intervals or neural-detected dead-air spans from a video via **lossless stream copy** (default), pixelizes whole intervals (`--blur`), or selectively pixelizes **only** neural-detected faces, text, or chat/HUD boxes (`--blur-region`) while keeping the rest of every frame crisp.

**Options:**

| Flag | Description | Default |
|---|---|---|
| `--input, -i <file>` | Input video file (**required**) | — |
| `--start, -s <sec...>` | Start time(s) of interval(s) in seconds, space-separated (required unless `--auto-dead-air` or `--blur-region` is set) | — |
| `--end, -e <sec...>` | End time(s) of interval(s) in seconds, space-separated (required with `--start`) | — |
| `--auto-dead-air` | Auto-detect black fades, loading screens, pause menus, and static freezes via `ShotChapterNet` | off |
| `--min-dead-air <sec>` | Minimum dead-air span duration in seconds (requires `--auto-dead-air`) | `0.75` |
| `--output, -o <file>` | Output video file path | `<stem>_cut_<ts><ext>` or `<stem>_blur_<ts><ext>` alongside input |
| `--blur, -b` | Pixelize the intervals instead of cutting them out (re-encodes video with `libx264`) | off |
| `--blur-region <target>` | Pixelize only detected `faces`, `text`, `chat`, or `all` regions via `SpatialBoxNet` (implies blur mode; applies to `-s/-e` windows or `[0, duration]` when omitted) | — |
| `--blur-strength <int>` | Pixelization block size for `--blur` / `--blur-region` (higher = coarser blocks) | `30` |
| `--sound-off` | Mute audio during blurred intervals (with `--blur` or `--blur-region`) | off |
| `--neural-model <path>` | Override companion `neural_models.dll` / `neural_models.ffnv` (`FFNZ`/`FFNV v1` bundle) | companion model |
| `--help, -h` | Show help message | — |

**Modes:**
* **Cut (default):** Extracts the kept gaps via lossless stream copy and concatenates them without re-encoding.
* **Auto Dead-Air (`--auto-dead-air`):** Samples the timeline on CPU with `ShotChapterNet` to discover dead-air intervals (`>= --min-dead-air` seconds) and cuts them out via lossless stream copy (or pixelizes them when combined with `--blur`).
* **Whole-Frame Blur (`--blur, -b`):** Preserves full duration, pixelizes each `[start, end]` window via `libavfilter` + `libx264`, and stream-copies audio (or mutes the intervals when `--sound-off` is set).
* **Spatial Region Blur (`--blur-region <faces|text|chat|all>`):** Tracks matching spatial boxes at ~4 fps, coalesces spatiotemporal tracks into even-aligned `gblur → scale → overlay` `libavfilter` chains, and pixelizes only the target boxes while preserving 100% crisp background detail.

**Examples:**
```bat
:: Windows
cut.exe -i "videos\recording.mp4" -s 4 -e 10
cut.exe -i "videos\recording.mp4" --auto-dead-air --min-dead-air 1.0
cut.exe -i "videos\recording.mp4" --blur-region faces
cut.exe -i "videos\recording.mp4" -s 3 9 -e 5 11 --blur-region chat --blur-strength 40 --sound-off -o "output\redacted.mp4"
```
```bash
# Linux
./cut -i videos/recording.mp4 -s 4 -e 10
./cut -i videos/recording.mp4 --auto-dead-air
./cut -i videos/recording.mp4 --blur-region all --blur-strength 32 -o output/redacted.mp4
./cut -i videos/recording.mp4 -s 3 9 -e 5 11 --blur --sound-off -o output/censored.mp4
```

---

### `split`

Splits a video into `N + 1` sequential parts **without re-encoding** (lossless stream copy) at manual timestamps or neural-detected shot/chapter boundaries.

Writes `<stem>_part<1..N>_<YYYY-MM-DD_HH-MM-SS><ext>` into the output directory.

**Options:**

| Flag | Description | Default |
|---|---|---|
| `--input, -i <file>` | Input video file (**required**) | — |
| `--points, -p <sec...>` | Manual split points in seconds, space-separated (required unless `--auto-scenes` or `--auto-chapters` is set) | — |
| `--relative, -r` | Interpret each manual split point as relative to the previous split | off (absolute from start) |
| `--auto-scenes` | Auto-detect shot cuts and gradual dissolves via `ShotChapterNet` | off |
| `--auto-chapters` | Auto-detect major chapter, title, and fade-to-black transitions via `ShotChapterNet` | off |
| `--min-part-sec <sec>` | Minimum part duration in seconds for `--auto-scenes` / `--auto-chapters` | `2.0` |
| `--neural-model <path>` | Override companion `neural_models.dll` / `neural_models.ffnv` (`FFNZ`/`FFNV v1` bundle) | companion model |
| `--output, -o <dir>` | Output directory for `<stem>_part<1..N>_<ts><ext>` | same directory as input |
| `--help, -h` | Show help message | — |

**Modes:**
* **Absolute (default):** `-p 10 30 60` splits at `10s`, `30s`, and `60s` from `0s`.
* **Relative (`--relative, -r`):** `-p 10 20 30 -r` splits at `10s`, `30s` (`10+20`), and `60s` (`30+30`).
* **Neural Scenes / Chapters (`--auto-scenes` / `--auto-chapters`):** Runs `ShotChapterNet` on CPU at ~4 fps, applies non-maximum suppression enforcing `--min-part-sec` spacing, and splits via lossless stream copy.

**Examples:**
```bat
:: Windows
split.exe -i "videos\lecture.mp4" -p 10 30
split.exe -i "videos\lecture.mp4" -p 15 15 15 -r
split.exe -i "videos\episode.mp4" --auto-scenes -o parts
split.exe -i "videos\lecture.mp4" --auto-chapters --min-part-sec 30 -o chapters
```
```bash
# Linux
./split -i videos/lecture.mp4 -p 10 30
./split -i videos/episode.mp4 --auto-scenes -o parts
./split -i videos/lecture.mp4 --auto-chapters --min-part-sec 30 -o chapters
```

---

### `extract`

Extracts JPEG frames, 1920×1080 summary mosaics, and deduplicated bilingual (**English + Japanese**) text crops from a single video file or every video in a directory (`mp4`, `avi`, `mkv`, `mov`, `wmv`, `flv`, `webm`, `ts`, `m4v`).

**Options:**

| Flag | Description | Default |
|---|---|---|
| `--input, -i <path>` | Input directory of videos or path to a single video file (**required**) | — |
| `--output, -o <dir>` | Output directory for extracted frames (**required**) | — |
| `--image <N>` | Extract `N` equally-spaced frames across each video | — |
| `--image-detect` | Auto-detect up to 100 visually striking frames per video using **StrikeMamba-XL** on NVIDIA GPUs (`SM >= 8.0`, Windows x64; cached via `.detect_hash`) | off |
| `--prompt <text>` | Rank and retrieve striking frames matching a natural-language query (implies `--image-detect`) | — |
| `--negative-prompt <text>` | Penalize frames matching an unwanted concept (implies `--image-detect`) | — |
| `--model <path>` | Override the default `strikemamba_model.dll` `FFMS v2` (`.ffms`) StrikeMamba-XL model bundle (requires detect mode) | `strikemamba_model.dll` |
| `--mosaic <N> [P]` | Build a 1920×1080 grid mosaic of `N` time-distributed striking frames starting from 1-indexed position `P` (default `1`; requires detect mode; cached via `.mosaic_hash`) | — |
| `--extract-text` | Detect, verify, and deduplicate unique English and Japanese (horizontal & vertical `tategaki`) text crops | off |
| `--neural-model <path>` | Override companion `neural_models.dll` / `neural_models.ffnv` (`FFNZ`/`FFNV v1`) vision bundle (requires `--extract-text`) | companion model |
| `--profile` | Print per-stage profiling summary after extraction | off |
| `--help, -h` | Show help message | — |

**Modes (at least one of `--image`, `--image-detect`, `--prompt`, `--negative-prompt`, or `--extract-text` is required; all modes can run together):**
* **`--image <N>`:** Seeks and decodes `N` evenly-spaced frames across the video duration.
* **`--image-detect` / `--prompt` / `--negative-prompt` (Windows x64, NVIDIA GPU `SM >= 8.0` required — no CPU fallback):** Lazy-loads `strikemamba_model.dll` from beside `extract.exe` (unless `--model <path>` is given) and runs the **StrikeMamba-XL** (`FFMS v2`) multimodal model via CUDA Driver API Tensor-Core PTX kernels (`nvcuda.dll`), saving up to 100 `striking_XXXX.jpg` frames (or top-32 ranked matches when `--prompt` is active) and caching digests in `.detect_hash`.
* **`--mosaic <N> [P]`:** Selects `N` images from detected striking frames starting at 1-indexed position `P` (default `1`), arranges them into a 1920×1080 grid (`mosaic.jpg`), and caches inputs in `.mosaic_hash`.
* **`--extract-text`:** Samples frames at 1 fps and runs `SpatialBoxNet` + bilingual MSER fallback (including vertical Japanese `tategaki` columns), verifies candidate crops via `GlyphEmbedNet` (`text_prob >= 0.50`, rejecting foliage/brick/texture false positives while accepting English and Kanji/Hiragana/Katakana), and deduplicates via `128-D` stroke-embedding cosine (`>= 0.72`) so repeated subtitles over moving video backgrounds collapse to a single crop while distinct sentences inside the same dialogue box stay separate. Gracefully falls back to classical MSER filtering when no companion neural model is present and `--neural-model` was not specified.

**Output structure:**
```text
<output_dir>/
  <video_stem>/
    image/           # --image <N>        -> frame_0001.jpg, ...
    detect/          # --image-detect     -> striking_0001.jpg, ..., .detect_hash
    mosaics/         # --mosaic <N> [P]   -> mosaic.jpg, .mosaic_hash
    text/            # --extract-text     -> text_0001.jpg, ...
```

**Examples:**
```bat
:: Windows
extract.exe -i my_videos -o frames --image 10
extract.exe -i my_videos -o frames --image-detect
extract.exe -i "clips\gameplay.mp4" -o frames --prompt "dramatic boss fight explosion" --negative-prompt "pause menu inventory"
extract.exe -i "clips\anime.mp4" -o frames --extract-text
extract.exe -i my_videos -o frames --image 5 --image-detect --mosaic 4 --extract-text
```
```bash
# Linux (--image and neural EN+JP --extract-text run on CPU; StrikeMamba-XL --image-detect is Windows NVIDIA GPU only)
./extract -i my_videos -o frames --image 10
./extract -i my_videos -o frames --extract-text
```

---

## Project Layout & Architecture

```text
<repo_root>/
├── external/ffmpeg/   # Local Conan 2 recipe (ffmpeg-nvenc/7.1.4): static libav* + x264/SVT-AV1/aom/NVENC
├── cmake/             # CMake helper modules & COFF blob packer
├── src/
│   ├── common.h/.cpp  # ToolApp base class (Template Method) & FFmpegUtils facade
│   ├── core/          # C++20 concepts, RAII handles, UTF-8 path utils, profiler & jthread pool
│   ├── platform/      # CMake-selected OS abstraction layer (cli_args, locale_guard, time_util)
│   ├── av/            # In-process libavformat/libavcodec/libavfilter/libswscale wrappers & FrameSampler
│   ├── ffmpeg/        # Domain Ffmpeg facade & ProgressReporter (PIMPL indicators progress bars)
│   ├── media/         # Filename date parsing ("YYYY-MM-DD HH-MM-SS"), sorting & timestamp helpers
│   ├── encode/        # EncoderCatalog runtime probe, EncoderProfile strategies & EncodePlan filter builder
│   ├── neural/        # Cross-platform CPU VisionSuite (SpatialBoxNet, GlyphEmbedNet, ShotChapterNet, FFNV v1)
│   ├── extract/       # StrikeMamba-XL CUDA PTX scorer, NVDEC scanner, MAP-DPP, EN+JP text & mosaic
│   ├── concat/        # concat_videos CLI
│   ├── transcode/     # transcode CLI
│   ├── cut/           # cut CLI
│   ├── split/         # split CLI
│   └── extract/       # extract CLI (main entrypoint)
├── tools/             # StrikeMamba-XL (FFMS v2) & Neural Vision Suite (FFNV v1) PyTorch training pipelines
├── benchmark/         # Google Benchmark performance suite + GoogleTest profiler unit tests
├── tests/             # GoogleTest suites labeled by tier: UT (Unit), CT (Component) & ST (System E2E)
├── build.py           # Cross-platform Conan 2 + CMake build, test, benchmark & install driver
└── release.py         # Single-branch main release tagger & local packager
```

---

## Building & Testing from Source

### Prerequisites

* **C++20 compiler:** Visual Studio 2022 (MSVC) on Windows; GCC 13+ on Linux
* **CMake:** 3.15+
* **Conan:** 2.x (`pip install conan`, then run `conan profile detect --force` once if you do not have a default profile)
* **Python:** 3.8+

> **First-time build note:** The initial build compiles static FFmpeg 7.1.4 + `libx264` + `libsvtav1` + `libaom-av1` + `ffnvcodec` (`external/ffmpeg`) and a minimal static OpenCV (`with_ffmpeg=False`, `dnn=False`) into your local Conan cache (~20–60 minutes depending on CPU cores). Every subsequent build reuses the Conan cache and completes in seconds.

### Recommended (`build.py`)

```bash
# Build all 5 Release executables + companion model bundles
python build.py

# Configure with tests enabled, build, and run the full CTest suite (UT + CT + ST)
python build.py --test

# Run only Unit Tests (UT), Component Tests (CT), or System Tests (ST)
python build.py --tier UT
python build.py --tier CT
python build.py --tier ST

# Build and run the Google Benchmark performance suite (+ per-stage profiler summary)
python build.py --benchmark
python build.py --benchmark -- --profile-summary

# Stage standalone deliverables into install/win/ (Windows) or install/linux/ (Linux)
python build.py --install
```

### Manual Conan 2 + CMake Presets

```bash
# 1. Export the local static FFmpeg recipe and resolve dependencies
conan export external/ffmpeg
conan install . --build=missing
```

**Windows (PowerShell / Developer Command Prompt):**
```powershell
cmake --preset conan-windows-release -DBUILD_TESTING=ON
cmake --build --preset conan-windows-release
ctest --preset conan-windows-release --output-on-failure
```

**Linux:**
```bash
cmake --preset conan-linux-release -DBUILD_TESTING=ON
cmake --build --preset conan-linux-release
ctest --preset conan-linux-release --output-on-failure
```

To filter by test tier directly with `ctest`, append `-L UT`, `-L CT`, or `-L ST`.

---

## Releasing

Releases follow a single-branch workflow on `main`:

```bash
# Tag an explicit version on main and push main + the annotated tag to GitHub
python release.py --tag v2.3.0

# Or automatically bump the latest semver tag (patch | minor | major)
python release.py --bump minor
```

Pushing the annotated `v*` tag triggers [`.github/workflows/release.yml`](.github/workflows/release.yml), which builds, runs the `UT`/`CT`/`ST` test suites on both **Windows (x64)** and **Linux (x64)**, and publishes `ffmpeg-tools-<tag>-windows-x64.zip`, `ffmpeg-tools-<tag>-linux-x64.tar.gz`, and `SHA256SUMS.txt` to GitHub Releases.

For local packaging or uploading a host archive directly via the GitHub CLI (`gh`), run `python release.py --local`.

---

## License

Licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [`LICENSE`](LICENSE) for details.
