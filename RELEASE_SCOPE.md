# Release Scope

This anonymous code package is intentionally limited to the method described in
the paper.

## Included

- Config loader and path resolution.
- MIMIC-eye style image/gaze dataloaders.
- Dwell, temporal, dwell-temporal mean, and two-channel gaze embeddings.
- Strict official-VMamba backbone wrapper.
- Gaze-conditioned deformable routing module.
- Image-only deformable routing control.
- Training and evaluation loops.
- Latency benchmark.
- Offset-magnitude visualization.
- Example YAML configs.

## Excluded

- Private data and downloaded PhysioNet files.
- Pretrained VMamba checkpoints.
- Lab-specific result directories and logs.
- Manuscript drafts and report-generation scripts.
- Optuna sweeps and large experiment orchestration scripts.
- Topology/TDA experimental branches not reported as core method.
- Machine-specific absolute paths.

## Design Rules

- All inputs and outputs are controlled by config or CLI arguments.
- Missing external dependencies stop with explicit errors.
- No hidden fallback backbone is used.
- No dataset, checkpoint, or output path is hard-coded in Python source.

