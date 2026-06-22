# Anonymous Code Release Checklist

- [x] No author names or local report/manuscript files.
- [x] No pretrained weights or private data.
- [x] No hard-coded dataset root, output root, or checkpoint path in code.
- [x] VMamba external repository and checkpoint are config-controlled.
- [x] Core method included: gaze embedding, VMamba feature extraction, gaze-conditioned deformable routing, training, evaluation, latency, visualization.
- [x] Lab-only orchestration, Optuna sweeps, topology experiments, and result aggregation scripts excluded.
- [ ] Before uploading, run `git status` and inspect all files.
- [ ] Before uploading, replace example `/path/to/...` values in copied configs or document that users must edit them.

