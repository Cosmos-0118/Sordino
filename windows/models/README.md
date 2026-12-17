# Bundled models

| File | Model | Licence | Size | CPU (one 10 ms frame, this PC) |
| --- | --- | --- | --- | --- |
| `DeepFilterNet3_onnx.tar.gz` | [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet) by Hendrik Schröter et al. (encoder, ERB decoder and deep-filter decoder ONNX graphs + `config.ini`) | MIT or Apache-2.0, see `LICENSE-DeepFilterNet.txt` | 8 MB | ~0.5 ms (~5 % of a core) |
| `dpdfnet2_48khz_hr.onnx` | [DPDFNet-2](https://github.com/ceva-ip/DPDFNet) by Ceva | Apache-2.0, see `LICENSE-DPDFNet.txt` | 10 MB | ~1 ms (~10 %) |
| `dpdfnet8_48khz_hr.onnx` | DPDFNet-8 (same project) | Apache-2.0 | 14 MB | ~3 ms (~32 %) |

The DPDFNet weights are also published under Apache-2.0 at <https://huggingface.co/Ceva-IP/DPDFNet>
(paper: <https://arxiv.org/abs/2512.16420>). `DeepFilterNet3_onnx.tar.gz` is the unmodified
`DeepFilterNet3_onnx.tar.gz` release asset of DeepFilterNet; `src/deepfilter.rs` is a single-channel
port of its `libDF` reference runtime (`tract.rs` + `lib.rs`).

All three run in pure Rust with `tract` (no DLLs, no GPU: on tiny 10 ms recurrent frames the DirectML
submission overhead costs more CPU than the CPU model itself). Sordino's **Auto** mode switches between
the ones that are installed according to CPU load and room noise (see `src/adaptive.rs`); RNNoise, built
into the exe, is only ever used when you pick it or when no model is installed.

`sordino.exe` loads the models from `SORDINO_MODELS_DIR`, a `models` folder next to the exe,
`%LOCALAPPDATA%\Sordino\models` (where `install.ps1` puts the ones you pick), or, for development builds,
this folder. Build with `--features embed-models` to compile them in instead.

The models are published once as the `models-v2` GitHub release (`.github/workflows/models.yml`), not with each
app release; `install.ps1` downloads them from that pinned tag and checks every file against its SHA-256. To
change them, update this folder, push a new `models-vN` tag and bump `$ModelsTag` in `install.ps1`.
