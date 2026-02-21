# Framework Recommendations for Fine-Tuning and Steering

Date: 2026-02-21

## Objective
Recommend a practical framework stack for post-training experiments on your copied checkpoints, with emphasis on reproducibility, portability, and compatibility with your current Marin + Yen setup.

## Environment Snapshot
- Training stack: Marin + Levanter/JAX + Slurm on Yen
- Model assets: HF-exported checkpoints copied under `runs/model_copies/control_from_checkpoint_copy`
- Current `datasets` version in Marin venv: `3.6.0`

## Recommended Core Stack

## 1. Orchestration and Training: Marin (primary)
Use Marin as the main experiment orchestrator for:
- run structure and step wiring
- repeatable configs and output paths
- integrated eval hooks and checkpoint management
- compatibility with your current cluster workflow

## 2. Data Plane: Hugging Face Datasets/Hub, Parquet-first
Use HF datasets with Parquet-backed storage and revision pinning as the default for SFT/preference/eval data.

Why:
- easy versioning and reproducibility via pinned revisions
- efficient loading and optional streaming
- broad interoperability across tools
- less fragile than script-based dataset loading

Important migration note:
- Today you are on `datasets==3.6.0`
- In newer major versions, script-based loading patterns and `trust_remote_code` behavior change significantly; Parquet/scriptless dataset design is the safest long-term path

## 3. Large-Scale Data Curation: DataTrove
Use DataTrove for heavy preprocessing before finetuning/steering runs:
- corpus filtering
- deduplication
- data quality and language/domain slicing
- generation of clean Parquet outputs for Hub/Marin consumption

This is the best add-on when raw data prep becomes the bottleneck.

## 4. Dataset Schema Standardization: TRL-compatible formats
Even if training remains in Marin, adopt TRL-style schema conventions for post-training datasets:
- SFT style prompt-completion
- preference style `prompt/chosen/rejected`
- conversational message formats where relevant

Benefit:
- easier interoperability with broader post-training ecosystem
- lower friction if you evaluate or benchmark with non-Marin tooling later

## 5. Optional Scale-Out Data Engines (only if needed)
- Ray Data: use when distributed CPU ETL pipelines become too large for simpler jobs
- WebDataset or Mosaic Streaming: consider only if you move strongly toward PyTorch-native streaming training loops

For your current setup, these are optional, not default.

## What to Use by Default (Actionable)
1. Keep experiment execution in Marin.
2. Keep checkpoint copies as HF exports for downstream experiments.
3. Store new steering datasets as Parquet on HF Hub with pinned revisions.
4. Add DataTrove preprocessing for large corpus curation workflows.
5. Keep dataset schemas TRL-compatible for portability.

## Suggested Workflow for Your Next Iteration
1. Select copied checkpoints from `control_from_checkpoint_copy`.
2. Build one curated dataset family per steering objective.
3. Publish each dataset with explicit version tags/revisions.
4. Launch Marin post-training runs with pinned model + pinned dataset revision.
5. Evaluate with a fixed benchmark panel and compare by checkpoint stage.

## Source Links
- Marin docs: https://marin.readthedocs.io/
- Marin LM pipeline: https://marin.readthedocs.io/en/latest/explanations/lm-pipeline/
- Marin evaluation: https://marin.readthedocs.io/en/latest/explanations/evaluation/
- Marin Datashop: https://marin.readthedocs.io/en/latest/explanations/datashop/
- HF Datasets loading methods: https://huggingface.co/docs/datasets/package_reference/loading_methods
- HF Datasets streaming: https://huggingface.co/docs/datasets/main/stream
- HF dataset viewer Parquet: https://huggingface.co/docs/dataset-viewer/parquet
- HF Datasets releases: https://github.com/huggingface/datasets/releases
- DataTrove: https://github.com/huggingface/datatrove
- Ray Data docs: https://docs.ray.io/en/latest/data/data.html
- WebDataset: https://github.com/webdataset/webdataset
- Mosaic Streaming docs: https://docs.mosaicml.com/projects/streaming/en/v0.2.0/index.html
- TRL dataset formats: https://huggingface.co/docs/trl/en/dataset_formats
