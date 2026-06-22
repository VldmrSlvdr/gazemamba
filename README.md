# GazeMamba

Anonymous review release for **GazeMamba: Human-Gaze-Guided Deformable Routing over Visual State-Space Features for Chest X-ray Classification**.

This repository contains only the core code needed to reproduce the method:

- config-driven data loading;
- radiologist gaze embedding into dwell / temporal / dwell-temporal maps;
- strict VMamba feature extraction from the official VMamba implementation;
- post-SSM gaze-conditioned deformable routing;
- training, evaluation, latency benchmarking, and offset visualization scripts.

The release intentionally omits lab-specific experiment orchestration, report-generation scripts, Optuna sweeps, topology experiments, and machine-specific paths.

## Repository Layout

```text
gazemamba/
  configs/
    mimic_eye/
      gazemamba_dwell.yaml
      gazemamba_temporal.yaml
      gazemamba_dwell_temporal_mean.yaml
      vmamba_image_only.yaml
  gazemamba/
    config.py
    data.py
    gaze.py
    vmamba.py
    model.py
    engine.py
    metrics.py
  scripts/
    train.py
    evaluate.py
    benchmark_latency.py
    visualize_offsets.py
```

## Environment

```bash
conda create -n gazemamba_release python=3.10 -y
conda activate gazemamba_release
pip install -r requirements.txt
pip install -e .
```

The code requires a CUDA-compatible PyTorch/torchvision build because the routing module uses `torchvision.ops.DeformConv2d`. There is no fallback implementation in this release.

## External Code and Pretrained Weights

The VMamba backbone is loaded from the official implementation and must be provided explicitly in the config.

Download or clone:

- Official VMamba repository: <https://github.com/MzeroMiko/VMamba>
- VMamba pretrained checkpoints: <https://github.com/MzeroMiko/VMamba> or the checkpoint links provided by the VMamba authors.

For the VMamba-T experiments in the paper, use the VMamba-T checkpoint corresponding to the official `vssm1_tiny_0230s` model, e.g. `vssm1_tiny_0230s_ckpt_epoch_264.pth`.

Then edit the config:

```yaml
backbone:
  repo_path: /absolute/path/to/VMamba
  pretrained_path: /absolute/path/to/vssm1_tiny_0230s_ckpt_epoch_264.pth
```

No pretrained weights are included in this anonymous release.

## Dataset

The main experiments use the MIMIC-eye chest X-ray eye-tracking dataset introduced by Karargyris et al.:

- Dataset page: <https://physionet.org/content/mimic-eye-multimodal-datasets/1.0.0/>
- GazeGNN reference implementation: <https://github.com/ukaukaaaa/GazeGNN>

The default loader expects a three-class folder layout:

```text
/path/to/mimic_eye_three_class_folder/
  train/
    CHF/*.jpg
    Normal/*.jpg
    pneumonia/*.jpg
  test/
    CHF/*.jpg
    Normal/*.jpg
    pneumonia/*.jpg
```

The fixation CSV is specified separately:

```yaml
data:
  root: /path/to/mimic_eye_three_class_folder
  gaze_csv: /path/to/fixations.csv
```

The fixation CSV columns are also configurable:

```yaml
data:
  gaze_columns:
    image_id: DICOM_ID
    x: X_ORIGINAL
    y: Y_ORIGINAL
    duration: Time (in secs)
```

If your image filenames are not equal to the fixation `image_id`, create a CSV index with columns:

```text
image_path,label,split,image_id
```

and use:

```yaml
data:
  index_csv: /path/to/index.csv
```

## Gaze Embedding Modes

The same model can be run with different gaze encodings:

- `dwell`: duration-weighted fixation density.
- `temporal`: fixation-order weighted density.
- `dwell_temporal_mean`: average of dwell and temporal maps.
- `dwell_temporal_two_channel`: two-channel dwell plus temporal map.

The main paper reports the dwell-gaze model. Other modes are useful for ablation.

## Training

Image-only VMamba deformable routing:

```bash
python scripts/train.py \
  --config configs/mimic_eye/vmamba_image_only.yaml \
  --output-dir outputs/vmamba_image_only
```

GazeMamba with dwell-gaze routing:

```bash
python scripts/train.py \
  --config configs/mimic_eye/gazemamba_dwell.yaml \
  --output-dir outputs/gazemamba_dwell
```

Temporal and dwell-temporal ablations:

```bash
python scripts/train.py --config configs/mimic_eye/gazemamba_temporal.yaml
python scripts/train.py --config configs/mimic_eye/gazemamba_dwell_temporal_mean.yaml
```

Each run writes:

```text
best_model.pth
summary.json
```

to the configured output directory.

## Evaluation

```bash
python scripts/evaluate.py \
  --config configs/mimic_eye/gazemamba_dwell.yaml \
  --checkpoint outputs/gazemamba_dwell/best_model.pth \
  --split test \
  --output-json outputs/gazemamba_dwell/test_metrics.json
```

## Latency Benchmark

```bash
python scripts/benchmark_latency.py \
  --config configs/mimic_eye/gazemamba_dwell.yaml
```

This measures model-only inference time on synthetic tensors with batch size one. It excludes disk I/O and gaze preprocessing.

## Offset Visualization

```bash
python scripts/visualize_offsets.py \
  --config configs/mimic_eye/gazemamba_dwell.yaml \
  --checkpoint outputs/gazemamba_dwell/best_model.pth \
  --output outputs/gazemamba_dwell/offset_example.png
```

The visualization shows the input CXR, gaze map, and the mean deformable-offset magnitude recorded by the routing module.

## Notes for Anonymous Review

- The code is path-clean: dataset root, fixation CSV, VMamba repository path, VMamba checkpoint path, and output directory are all controlled by YAML or CLI arguments.
- The VMamba dependency is strict. If the official VMamba repository or checkpoint is missing, the code stops with a clear error.
- The release does not include private data, pretrained weights, experiment logs, manuscript files, or machine-specific paths.

