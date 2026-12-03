<div align="center">

# GLOSS-Relight

**Geometry-anchored, single-step video relighting with controllable lighting and temporal stabilization**

[![Paper](https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv)](https://arxiv.org/abs/2612.03474)
[![Homepage](https://img.shields.io/badge/Homepage-Project%20Page-2563EB?logo=github)](https://runqimeng.github.io/GLOSS-Relight-HomePage/)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?logo=huggingface)](https://huggingface.co/datasets/Rachelle5018/GLOSS-Relight-Benchmark)
[![Weights](https://img.shields.io/badge/Weights-Hugging%20Face-FFD21E?logo=huggingface)](https://huggingface.co/Rachelle5018/GLOSS-Relight)

[**Demo**](#interactive-demo) · [**Quick Start**](#quick-start) · [**Method**](#method) · [**Lighting Control**](#lighting-control) · [**Benchmarks**](#benchmarks)

<img src="assets/figures/overview.png" alt="GLOSS-Relight overview: text-controlled relighting, user study, and model inference time" width="100%">

</div>

GLOSS-Relight changes the lighting direction and atmosphere of a source video while preserving its scene and motion. It combines a geometry-anchored relative lighting representation (GeAR-Buffer), a single-step Wan-based generator, and source-guided temporal stabilization (SS).

- **Controllable lighting:** text and structured lighting recipes, or an aligned relit first-frame reference.
- **Geometry-anchored conditioning:** normals, relative depth, RGB log gain, and diffuse response form an eight-channel GeAR-Buffer.
- **Efficient generation:** a single velocity prediction in the Wan latent space, with optional training-free temporal stabilization and detail restoration.

This release contains the standalone inference implementation and the trained 10,000-step checkpoint is distributed separately. The inference-time comparison in the overview figure measures model inference only, not end-to-end geometry estimation and post-processing.

## Interactive Demo

<div align="center">

<a href="assets/demo/interactive_demo.mp4">
  <img src="assets/demo/poster.jpg" alt="GLOSS-Relight interactive demo video" width="90%">
</a>

[**▶ Watch the interactive demo (MP4)**](assets/demo/interactive_demo.mp4)

</div>

The video illustrates lighting control on real source clips. Click the poster or video link to open the complete demonstration.

## Quick Start

### 1. Installation

Requirements: Linux, a CUDA-capable NVIDIA GPU, Python 3.11, Git, and FFmpeg/ffprobe on PATH. The verified environment uses PyTorch 2.6.0, torchvision 0.21.0 and CUDA 11.8-compatible wheels. The 81-frame smoke test was run on an NVIDIA H100 (80 GB); memory requirements depend on the clip resolution and length.

```bash
git clone https://github.com/RunqiMeng/GLOSS-Relight.git
cd GLOSS-Relight

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

### 2. Download weights and model assets

The trained checkpoint is hosted on [Hugging Face](https://huggingface.co/Rachelle5018/GLOSS-Relight). Download the GLOSS checkpoint, the official Wan2.1-T2V-1.3B backbone, and the automatic first-frame geometry estimators using:

```bash
python setup_assets.py --checkpoint-repo Rachelle5018/GLOSS-Relight --with-postprocess
```

The script also prepares RAFT-Large weights for optional SS. Omit `--with-postprocess` if only raw inference is needed. The checkpoint (`model.safetensors`, approximately 674 MiB) contains the trained LoRA and adapter, not the full Wan backbone. Asset checksums are verified against the release configuration. Allow roughly 20 GB for model assets, plus output and cache space. If the Hugging Face repository requires authentication, log in with your own account before running setup.

<details>
<summary>Already have the model assets?</summary>

```bash
export GLOSS_CHECKPOINT=/path/to/model.safetensors
export GLOSS_WAN_ROOT=/path/to/Wan2.1-T2V-1.3B
export GLOSS_GEOMETRY_ROOT=/path/to/geometry_assets
python setup_assets.py --check-only
```

The geometry models are DSINE and Depth Anything V2 Small. They can also be installed individually with `python -m scripts.setup_geometry_assets`.

</details>

### 3. Run the bundled examples

Four aligned source clips and relit first-frame references are included. All use 81 frames, 832 × 480 pixels, and 27 FPS.

| Example | Case ID | Content | Default lighting |
|:---|:---:|:---|:---|
| `beach` | 010461 | Beach portrait | Blue hour |
| `garage` | 010539 | Parking garage portrait | Overcast |
| `dog` | 010843 | Animal portrait | Blue hour |
| `landscape` | 010444 | River scene | Overcast |

```bash
# List examples and their suggested templates
python run_example.py --list

# Text / preset control (source video only)
python run_example.py --case beach --mode text --template blue_hour

# Reference-guided control (source video + aligned relit first frame)
python run_example.py --case beach --mode reference

# Directional control + source-guided stabilization
python run_example.py --case garage --mode text --template right_golden_hour --postprocess
```

Each example automatically saves its GeAR-Buffer. Results are written to `outputs/<example>/...`. Use a fresh output directory with `--output` for repeat runs. See [examples/cases.json](examples/cases.json) for prompts, source provenance, and benchmark membership.

### 4. Relight your own video

**Text-guided:** only the source video and a lighting instruction are needed.

```bash
python inference.py \
  --source input.mp4 \
  --prompt "Relight the scene with cool blue-hour lighting. Preserve the original scene and motion." \
  --output outputs/custom_blue_hour \
  --save-gbuffer --postprocess
```

**Reference-guided:** provide an aligned relit reference from the same scene; no user prompt is required.

```bash
python inference.py \
  --source input.mp4 \
  --reference-image relit_first_frame.png \
  --output outputs/custom_reference \
  --save-gbuffer --postprocess
```

The reference must correspond to the selected Source anchor, not an arbitrary style image. Later reference or Target frames are not used. Without `--postprocess`, the output is the raw prediction. Use `--template` or `--recipe-json` for explicit lighting presets and parameters.

## Method

<div align="center">
<img src="assets/figures/method.png" alt="GLOSS-Relight architecture: GeAR-Buffer generation, one-step relighting, and source-guided temporal stabilization" width="100%">
</div>

1. **GeAR-Buffer:** estimate the first Source frame's normal and relative depth. Evaluate a geometry-based lighting recipe and construct a signed relative RGB gain and a scalar mixed diffuse response. The resulting buffer contains 3 normal + 1 depth + 3 RGB gain + 1 diffuse channels.
2. **One-step Source-anchored relighting:** encode the Source video with the frozen Wan VAE. A motion-conditioned temporal adapter uses source latents and DIS flow to adapt the geometry-anchored condition. The DiT predicts the velocity once at the endpoint, followed by a latent update and VAE decoding.
3. **Source-guided temporal stabilization (SS):** optionally refine the raw video with tracked RGB guidance, reliability-aware temporal fusion, and edge-consistent detail restoration. This uses Source motion and appearance cues rather than a Target video.

The first-frame geometry suffices for the released inference pipeline; precomputed geometry for every video frame is not required. The independent EV conditioning path remains available.

## Lighting Control

The GeAR-Buffer can be controlled by atmospheric parameters or explicit light position while retaining the same source geometry.

<div align="center">
<img src="assets/figures/gear_atmosphere_direction.png" alt="Atmosphere and direction controls: fixed source geometry, RGB gain, mixed diffuse, and relit outputs" width="100%">
</div>

*Atmospheric and directional control. The RGB log-gain and mixed diffuse maps describe changes in illumination on the same geometry, not a segmentation mask or a directly generated reference image.*

<div align="center">
<img src="assets/figures/gear_directional_detail.png" alt="Directional lighting comparison on the garage scene for left, upper-left, top, upper-right, and right lighting" width="100%">
</div>

*Directional detail: contrast-enhanced RGB gain visualization, model diffuse condition, and actual relit results for five light positions. The contrast-enhanced visualization is for inspection, not the numerical tensor sent to the model.*

Common presets include `golden_hour`, `blue_hour`, `overcast`, `moonlit_night`, and directional combinations such as `left_golden_hour`, `right_blue_hour`, and `up_blue_hour`. See [lighting_presets.json](configs/lighting_presets.json) for the fixed recipes. The text-to-light parser supports a defined lighting vocabulary, not arbitrary natural-language descriptions. Explicit structured recipes are useful for finer control.

<details>
<summary>Reference fitting, custom geometry, and advanced controls</summary>

- Reference-only control computes confidence-weighted, smoothed paired RGB gain. It fits geometry-proxy ambient and point-light coefficients over five candidate light positions, selects the lowest penalized fitting error, and generates an internal lighting caption. This is a deterministic fitting procedure, not a learned captioner or physical light reconstruction.
- Normal maps use DSINE camera XYZ encoding (RGB uint8). Relative depth accepts normalized 16-bit PNG (near is high) or the historical inferno-encoded depth representation; directories of zero-based six-digit PNG filenames are also supported.
- The automatic Depth Anything V2 geometry is not identical to the original PPVD benchmark geometry. Use the corresponding precomputed geometry for exact benchmark reproduction.
- Reference-guided EV defaults to zero unless supplied explicitly. `--reference-video` decodes only the selected reference frame.

```bash
python inference.py --source input.mp4 \
  --normal normal.png --depth depth.png \
  --template blue_hour --frames 81 \
  --output outputs/precomputed_geometry --save-gbuffer

python inference.py --help
python run_example.py --help
```

</details>

## Benchmarks

**[GLOSS-Relight-Benchmark on Hugging Face](https://huggingface.co/datasets/Rachelle5018/GLOSS-Relight-Benchmark)**

<div align="center">
<img src="assets/figures/dataset.png" alt="Benchmark and dataset construction: content diversity, lighting variants, splits, and paired-video generation" width="100%">
</div>

The benchmark includes human videos, animals, and landscape/scene content. Its two evaluation protocols are complementary:

| Benchmark | Size | Purpose |
|:---|:---|:---|
| Paired Relighting Benchmark | 300 source–target pairs | Reference-based relighting evaluation. |
| Direction and Atmosphere Benchmark | 120 videos × 8 lighting configurations (960 cases) | Text-guided directional and atmospheric control without paired ground truth. |

The dataset repository provides the benchmark resources and metadata; see its dataset card for the release structure, evaluation data, and terms. In the paired protocol, target-guided conditioning uses the first aligned reference frame only; later Target frames are reserved for comparison.

## Outputs and Project Structure

| Output | Description |
|:---|:---|
| `raw.mp4` | Raw one-step relighting prediction. |
| `metadata.json` | Input, lighting configuration, and run metadata. |
| `geometry/` | Automatically estimated Source anchor geometry and provenance. |
| `gbuffer.npz`, `dynamic_gbuffer.npz` | Numeric buffer tensors and accompanying previews, with `--save-gbuffer`. |
| `rgb_guided.mp4`, `temporal_rgb.mp4` | Intermediate optional guided refinement outputs. |
| `temporal_rgb_ss_high.mp4`, `temporal_rgb_ss.mp4` | SS outputs at high and inference resolution, with `--postprocess`. |

```text
GLOSS-Relight/
├── inference.py             # Inference on a custom video
├── run_example.py           # Reproducible bundled examples
├── setup_assets.py          # Download and verify model assets
├── configs/                 # Model and lighting recipes
├── examples/
│   ├── cases.json
│   └── cases/               # Source clips and aligned references
├── models/                  # GLOSS adapter and Wan backbone
├── gear/                    # Geometry, lighting, motion, reference fitting
├── postprocessing/          # Source-guided temporal stabilization
├── utils/                   # Video I/O
├── assets/                  # Figures and interactive demo
├── scripts/                 # Geometry setup helpers
├── tests/                   # Validation and example runner tests
└── licenses/
```

## Validation and Notes

The release was checked on an actual 81-frame Source-only example using automatic first-frame geometry on an H100. The flat and reorganized inference implementations produced identical numeric G-buffer tensors and raw video hashes for that case; see [validation.json](tests/validation.json) and [structure_validation.json](tests/structure_validation.json). This is a single-case equivalence check, not a claim of benchmark equivalence with regenerated geometry.

```bash
python -m unittest tests.test_examples
```

For third-party dependencies and model terms, see [Third-Party Notices](licenses/THIRD_PARTY_NOTICES.md) and [Base Model License](licenses/BASE_MODEL_LICENSE.txt). Example media provenance and usage notes are available in [MEDIA_NOTICE.md](examples/MEDIA_NOTICE.md).
