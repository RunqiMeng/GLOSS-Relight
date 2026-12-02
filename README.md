# GLOSS-Relight

Geometry-conditioned, one-step video relighting with a frozen Wan2.1-T2V-1.3B
backbone, an eight-channel GeAR-Buffer, a motion-conditioned temporal adapter,
and optional source-guided stabilization. This is the standalone inference
release of the trained 10,000-step A4 model, not a training repository.

## Quick start

Requirements: Linux, a CUDA-capable NVIDIA GPU, Python 3.11, Git, and
FFmpeg/ffprobe on PATH. The verified environment uses PyTorch 2.6.0,
torchvision 0.21.0 and CUDA 11.8-compatible wheels. GPU memory requirements
depend on clip resolution and length; the smoke test was run on an H100 80GB.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

### 1. Model assets (once)

The trained GLOSS checkpoint (`model.safetensors`, approximately 674 MiB)
is distributed separately from GitHub. It contains the trained LoRA and adapter,
not the full Wan backbone. Obtain the matching file from the model release;
see the SHA-256 in `configs/model.json`. Place it next to `inference.py`,
or specify its location below. The installer obtains and verifies the
[official Wan2.1 weights](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)
and the first-frame DSINE and Depth Anything V2 Small assets (Internet required).
Allow roughly 20 GB for model assets, plus output and cache space.

```bash
python setup_assets.py
```

If the trained file and base assets are already available, supply their paths:

```bash
export GLOSS_CHECKPOINT=/path/to/model.safetensors
export GLOSS_WAN_ROOT=/path/to/Wan2.1-T2V-1.3B
export GLOSS_GEOMETRY_ROOT=/path/to/geometry_assets
python setup_assets.py --check-only
```

You may also use `python setup_assets.py --checkpoint-repo OWNER/MODEL_REPO`
after the checkpoint has been uploaded to a Hugging Face model repository.
The actual repository link will be provided by the model publisher.
Add `--with-postprocess` during setup to download RAFT-Large weights.

### 2. Relight a video

```bash
python inference.py --source input.mp4 --prompt "Relight the scene with blue hour lighting. Preserve the original scene and motion." --output ./result --save-gbuffer
```

The automatic geometry path estimates Normal and relative Depth on the
selected first Source frame only. The default output is a raw relit video.
Use `--postprocess` for the source-guided Temporal RGB + SS refinement.
Use a fresh output directory for each run.

Other examples:

```bash
python inference.py --source input.mp4 --template left_golden_hour --output ./result_left --save-gbuffer
python inference.py --source input.mp4 --template overcast --output ./result_overcast --postprocess
```

The text-to-light parser recognizes supported lighting vocabulary and recipes;
it does not interpret arbitrary natural-language lighting descriptions.
Use `--template` or `--recipe-json` for explicit lighting control.
The preset values are in `configs/lighting_presets.json`. See
`python inference.py --help` for all options.

### 3. Optional supplied geometry or paired reference

To reproduce benchmark conditions, provide the aligned precomputed geometry:

```bash
python inference.py --source input.mp4 --normal normal.png --depth depth.png --template blue_hour --frames 81 --output ./result_paired_geometry --save-gbuffer
```

Normal maps use DSINE camera XYZ encoding in RGB (uint8). Relative depth
supports 16-bit PNG (near is high, scaled to [0,65535]) or the historical
inferno-encoded depth representation. Directories of zero-based six-digit
PNG filenames are supported. Set `--normal` and `--depth` together.
The default automatically estimated DA2 depth is not identical to the original
PPVD benchmark depth. Use the provided geometry for exact benchmark reproduction.

### Reference-guided control (no user prompt required)

```bash
python inference.py --source input.mp4 --reference-image relit_first_frame.png --output ./result_reference --save-gbuffer
```

The reference must be an aligned relit frame of the same scene as the selected
Source anchor, not an arbitrary reference image. RGB gain is obtained from the
confidence-weighted, smoothed paired observation. Existing geometry-proxy
lighting coefficients are fitted for ambient and five candidate light
positions; the lowest penalized fitting error selects the recipe. An internal
lighting caption describes relative color/exposure and confident point-light
direction. This is a deterministic heuristic, not a learned captioner or a
physical reconstruction of lights. EV defaults to zero in reference-only mode
to avoid an unvalidated extra exposure adjustment; explicit `--ev` is supported.

The original reference-plus-prompt/template behavior is preserved. With
`--reference-video`, only the selected reference frame is decoded.
Source-only text control needs no reference or Target. No later target frames
are used by the temporal adapter or post-processing.

## Implementation

The repository separates our method from the frozen backbone and external
model assets. Inference and installation remain the root-level entry points.

```text
GLOSS-Relight/
├── inference.py
├── setup_assets.py
├── README.md
├── requirements.txt
├── models/
│   ├── model.py
│   ├── adapter.py
│   └── wan/                 # frozen Wan DiT, VAE, text and scheduler
├── gear/
│   ├── geometry.py          # automatic first-anchor geometry
│   ├── lighting.py          # GeAR-Buffer and lighting recipes
│   ├── motion.py            # Source DIS correspondences
│   └── reference_control.py # reference-only lighting selection
├── postprocessing/
│   ├── stabilization.py     # Temporal RGB + SS
│   └── raft_flow.py
├── configs/
│   ├── model.json
│   └── lighting_presets.json
├── utils/
│   └── video_io.py
├── scripts/
│   └── setup_geometry_assets.py
├── tests/
│   ├── verify_equivalence.py
│   └── validation.json
└── licenses/
    ├── BASE_MODEL_LICENSE.txt
    └── THIRD_PARTY_NOTICES.md
```

Large pretrained assets are stored separately (by default in the ignored
`model_assets/` directory); they are not part of the source tree.
To install just the geometry assets, use
`python -m scripts.setup_geometry_assets` from the repository root.


The first-frame buffer combines normal XYZ, relative depth, signed RGB
log gain and mixed diffuse. Source latents and Source DIS flow condition the
temporal adapter. The DiT executes one velocity prediction at timestep
1000 with zero endpoint noise, followed by the frozen VAE decoder.
The independent EV conditioning path is retained.

Inference produces `raw.mp4` and `metadata.json`. With automatic geometry,
`geometry/` contains the actual normal/depth, the selected Source anchor,
and model provenance and timing. With `--save-gbuffer`, the output includes
`gbuffer.npz`, `dynamic_gbuffer.npz` and previews. Optional post-processing
produces `rgb_guided.mp4`, `temporal_rgb.mp4`, `temporal_rgb_ss_high.mp4` and
`temporal_rgb_ss.mp4`; the final SS video returns to inference resolution.

## Validation

See `tests/validation.json` and `tests/structure_validation.json` for the actual 81-frame Source-only validation (no
precomputed geometry or target frame), and the previous flat-release numerical
equivalence checks. This is a single-case smoke test, not a claim of benchmark
equivalence with regenerated geometry.

## Third-party notices

See `licenses/THIRD_PARTY_NOTICES.md` and `licenses/BASE_MODEL_LICENSE.txt`.
