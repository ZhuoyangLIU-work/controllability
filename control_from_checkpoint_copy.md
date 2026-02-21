# Control Plan: Checkpoint Copy Strategy for Fine-Tuning and Steering

## 1. Goal
Create a controlled, reproducible set of model copies from selected pretraining checkpoints so we can compare downstream fine-tuning and steering behavior by:
- architecture (`dense` vs `moe`)
- model size (`150M` vs `300M`)
- training progress stage (early/mid/late/final)

## 2. Current Assets (S1 runs)
- `dense_150m_s1-4dbdfb`: 23 training checkpoints, 23 HF exports, latest HF step `11444`
- `dense_300m_s1-3007ef`: 16 training checkpoints, 15 HF exports, latest HF step `7629`
- `moe_150m_s1-acb2b4`: 15 training checkpoints, 14 HF exports, latest HF step `7000` (run still in progress)
- `moe_300m_s1-f26139`: 3 training checkpoints, 2 HF exports, latest HF step `1000` (run still in progress)

Note: `dense_300m` training completed, but the separate final harness launcher failed due evaluator/runtime issues. This does not invalidate the saved model checkpoint at HF `step-7629`.

## 3. Recommendation: Copy HF Exports, Not Full Training Checkpoints
For steering/fine-tuning studies, use HF-exported checkpoints (`.../hf/step-*`) as the base artifacts.
- pros: smaller, portable, directly usable in downstream tooling
- keeps optimizer/trainer state out of control experiments
- preserve original training checkpoints as immutable recovery artifacts

## 4. Two-Phase Control Set

### Phase A (immediate, with current available MoE checkpoints)
Use this to start experiments now with balanced comparisons.

| Family | Source run | Copy steps (HF) |
|---|---|---|
| dense 150M | `dense_150m_s1-4dbdfb` | `2000, 4000, 5500, 7000, 11444` |
| moe 150M | `moe_150m_s1-acb2b4` | `2000, 4000, 5500, 7000` |
| dense 300M | `dense_300m_s1-3007ef` | `500, 1000, 2000, 4000, 5500, 7629` |
| moe 300M | `moe_300m_s1-f26139` | `500, 1000` |

### Phase B (after MoE runs finish)
Upgrade to full stage-aligned comparisons (near 25/50/75/final) across all four families.

Target stage anchors:
- 150M: around `3000 / 5500 / 8500 / final`
- 300M: around `2000 / 4000 / 5500 / final`

## 5. Directory and Naming Convention
Create a dedicated immutable copy root:
- `runs/model_copies/control_from_checkpoint_copy/<family>/<model_id>/`

Example model ID:
- `dense_150m__src-4dbdfb__step-5500`
- `moe_300m__src-f26139__step-1000`

Each copied model directory should include:
- full HF model files
- `PROVENANCE.json` (source path, source run id, step, copy timestamp, checksum)
- `README.txt` (intended use and any caveats)

## 6. Storage Strategy
Preferred copy method order:
1. `reflink` copy if supported (fast, space-efficient)
2. hardlink copy if same filesystem and acceptable
3. full physical copy as fallback

Practical note:
- Rough per-checkpoint HF sizes observed: dense150 ~605M, dense300 ~1.2G, moe150 ~794M, moe300 ~2.0G.
- Phase A footprint is manageable and avoids copying every checkpoint.

## 7. Integrity and Reproducibility Checks
Before using each copy:
- verify required HF files exist (`config`, tokenizer files, model weights)
- hash model weight file(s) and store in `PROVENANCE.json`
- run one load-only smoke test per copied model
- mark source directories read-only to prevent accidental mutation

## 8. Experimental Control Rules
- never fine-tune directly in source checkpoint directories
- one downstream run per copied checkpoint uses a fresh output directory
- log run metadata with checkpoint ID, seed, method, and hyperparameters
- keep a single comparison index table mapping:
  - copied model ID
  - source checkpoint
  - pretrain metrics snapshot
  - downstream outcomes

## 9. Execution Plan (when approved)
1. Freeze the checkpoint selection list (Phase A first).
2. Build copy manifest (`model_id`, source, target, expected files, hash fields).
3. Execute copy operation.
4. Run integrity checks and produce a copy report.
5. Start fine-tuning/steering sweeps from copied models only.
6. Refresh with Phase B once MoE runs reach later/final checkpoints.

## Appendix A: HF-Exported vs Training Checkpoints

| Aspect | Training checkpoint (`.../checkpoints/step-*`) | HF-exported checkpoint (`.../hf/step-*`) |
|---|---|---|
| Main purpose | Exact training resume | Portable model use (inference, eval, finetune) |
| Contains | Model weights plus optimizer and trainer state | Model weights plus HF config/tokenizer assets |
| Exact pretraining resume | Yes | No |
| Portability | Lower (framework-internal format) | High (standard HF ecosystem format) |
| Best use in this project | Restart interrupted pretraining | Controlled downstream steering/finetuning experiments |

### Similarities
- Both represent model parameters at a specific training stage.
- Both can support stage-wise behavioral analysis.

### Why step numbers may differ
- Training checkpoint save cadence and HF export cadence are different.
- End-of-run indexing may appear as `N-1` style step labels in some exports.
- Result: latest training checkpoint step and latest HF step can differ slightly.
