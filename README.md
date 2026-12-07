# FFmpeg Codec Tools

Five self-contained C++20 CLI video tools — `concat_videos`, `transcode`, `cut`, `split`, and `extract` — for **Windows (x64)** and **Linux (x64)**.

FFmpeg `7.1.4` (`libav*`), `libx264`, `libsvtav1`, `libaom-av1`, NVIDIA `NVENC`/`NVDEC`, CPU neural vision, and **StrikeMamba-XL** CUDA PTX kernels are compiled directly into the binaries. No external `ffmpeg` executable or CUDA Toolkit install is required.

| Tool | Purpose | Pipeline |
|---|---|---|
| `concat_videos` | Join a folder of `.mp4` clips in chronological order | Lossless stream copy |
| `transcode` | Encode `.mp4` file/folder to **AV1** or **H.264** (`AAC` audio) | `NVDEC` + `NVENC` GPU or CPU |
| `cut` | Remove intervals/dead-air, or pixelize frames & `faces`/`text`/`chat` | Stream copy or `libx264` blur |
| `split` | Split a video at manual timestamps or auto-detected scenes/chapters | Lossless stream copy |
| `extract` | Extract spaced JPEGs, GPU prompt-ranked keyframes, mosaics, or EN+JP text crops | `NVDEC`/CUDA (`SM >= 8.0`) & CPU |

---

## Quick Start

Download the standalone archive for your OS from [**GitHub Releases**](https://github.com/MasakatsuFunaki/ffmpeg-concat/releases) (`ffmpeg-tools-v2.4.0-windows-x64.zip` or `ffmpeg-tools-v2.4.0-linux-x64.tar.gz`), extract to `<install>`, and keep companion model files (`neural_models.dll` / `neural_models.ffnv`, and `strikemamba_model.dll` on Windows) beside the executables.

Flags are identical on Windows (`<tool>.exe`) and Linux (`./<tool>`). Run `<tool> --help` for full options.

---

## Usage

### `concat_videos`
Sorts `.mp4` files in `-i <dir>` by `YYYY-MM-DD HH-MM-SS` filename timestamp (or mtime fallback) and writes `concatenated_<timestamp>.mp4` into `-o <dir>`.
```bash
concat_videos -i my_clips -o merged
```

### `transcode`
Encodes a single `.mp4` or joins a directory of `.mp4` segments (normalizing mixed FPS) into `transcoded_<timestamp>.mp4`. Auto-selects the fastest available AV1 encoder (`av1_nvenc` → `libsvtav1` → `libaom-av1`) when `-e` is omitted.
* Key flags: `-i <file|dir>`, `-o <dir>`, `-q/--crf <0-51>` (default `30`), `-e/--encoder <av1_nvenc|libsvtav1|libaom-av1|h264_nvenc|libx264>`, `-p/--preset <preset>`.
```bash
transcode -i raw_clips -o encoded -q 25
transcode -i raw_clips -o encoded -e av1_nvenc -p p7 -q 25
transcode -i gameplay.mp4 -o encoded -e libx264 -q 23
```

### `cut`
Cuts out intervals via stream copy (default), auto-removes pauses/menus/black fades (`--auto-dead-air`), or pixelizes whole intervals (`--blur`) or tracked regions (`--blur-region <faces|text|chat|all>`).
* Key flags: `-i <file>`, `-o <file>`, `-s <sec...> -e <sec...>`, `--auto-dead-air` (`--min-dead-air <sec>`, default `0.75`), `--blur`, `--blur-region <target>`, `--blur-strength <int>` (default `30`), `--sound-off`.
```bash
cut -i recording.mp4 -s 4 20 -e 10 28
cut -i recording.mp4 --auto-dead-air --min-dead-air 1.0
cut -i recording.mp4 --blur-region chat --blur-strength 40 -o redacted.mp4
```

### `split`
Splits a video into `<stem>_part<1..N>_<timestamp><ext>` at manual timestamps (`-p`, absolute or `-r/--relative`) or neural shot/chapter transitions (`--auto-scenes`, `--auto-chapters`, spaced by `--min-part-sec`, default `2.0`).
```bash
split -i lecture.mp4 -p 10 30 60 -o parts
split -i lecture.mp4 -p 15 15 15 -r -o parts
split -i episode.mp4 --auto-chapters --min-part-sec 30 -o chapters
```

### `extract`
Extracts frames (`image/`), GPU **StrikeMamba-XL** striking/prompted keyframes (`detect/`), `1920×1080` contact sheets (`mosaics/mosaic.jpg`), and deduplicated English + Japanese horizontal/vertical text crops (`text/`) from a video or directory (`mp4`, `mkv`, `mov`, `webm`, `avi`, `ts`, `flv`, `wmv`, `m4v`).
* Key flags: `-i <file|dir>`, `-o <dir>`, `--image <N>`, `--image-detect`, `--prompt <text>`, `--negative-prompt <text>`, `--mosaic <N> [P]`, `--extract-text`, `--profile`. (`--image-detect` / `--prompt` require Windows x64 + NVIDIA GPU `SM >= 8.0`; details in [`docs/strikemamba_math.md`](docs/strikemamba_math.md).)
```bash
extract -i my_videos -o frames --image 10
extract -i movie.mp4 -o out --prompt "glowing full moon in night sky" --mosaic 16
extract -i gameplay.mp4 -o out --prompt "boss fight explosion" --negative-prompt "pause menu" --mosaic 9
extract -i anime.mp4 -o out --extract-text
```

---

## Build, Test & Release

**Prerequisites:** C++20 compiler (MSVC 2022 on Windows, GCC 13+ on Linux), CMake 3.15+, Python 3.8+, and Conan 2 (`pip install conan && conan profile detect --force`). The first build compiles static FFmpeg + trimmed OpenCV into your Conan cache; subsequent builds reuse it in seconds.

Run from `<repo_root>`:
```bash
python build.py                 # Build all 5 Release tools + companion model bundles
python build.py --test          # Build and run UT + CT + ST suites (--tier UT|CT|ST to filter)
python build.py --benchmark     # Build and run Google Benchmark suite
python build.py --install       # Stage standalone deliverables into install/win/ or install/linux/
python release.py --tag v2.4.0  # Push main + annotated tag to publish Win & Linux GitHub Releases
```

## License

Licensed under **GPL-3.0** — see [`LICENSE`](LICENSE).
