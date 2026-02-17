# Survey: Marin AI / Marin-Community Training Infra (Docs + Issues) Relevant to MoE + Fine-tunability Experiments

Date: 2026-02-13  
Scope: public Marin documentation + public GitHub repo/issues; tailored to a 4×A40, 24h-job-limit environment.

## 0) What Marin is (as documented)

Marin presents itself as a full “lab-in-a-box” for running large-scale ML experiments end-to-end, with an emphasis on reproducibility, orchestration, and pretraining pipelines.  
Docs homepage: https://marin.readthedocs.io/en/latest/  
GitHub repo: https://github.com/marin-community/marin  

The Levanter training framework has been merged into Marin (Levanter repo notes the merge date and points users to Marin).  
Source: https://github.com/stanford-crfm/levanter

## 1) Execution model: experiments + executors

Marin is organized around experiments/specs that can be executed through a unified executor interface (local, Slurm, etc.).

### SlurmExecutor (relevant for 24h uninterrupted limit)

The docs describe a `SlurmExecutor` with configuration options for job submission and resource specification. This is the natural place to encode:
- `time` limits (e.g., 24:00:00)
- GPU/node requirements (e.g., 4×A40 on one node)
- requeue/retry semantics (if supported in your cluster setup)

Source: https://marin.readthedocs.io/en/latest/executor/slurm.html

### Hardware/resource specification

The “Specifying Hardware Resources” docs explain how experiments declare compute resources.  
Source: https://marin.readthedocs.io/en/latest/executor/hardware.html

## 2) Training configuration + checkpoint/resume hooks (key for resubmissions)

Marin’s “Training Configuration” documentation exposes fields that matter for preemption/restart workflows, including:
- `checkpoint_path` (where checkpoints are written)
- `initialize_from_checkpoint_path` (resume training)
- step counts (`max_steps`), evaluation cadence, etc.

Source: https://marin.readthedocs.io/en/latest/training_config.html

Practical implication for 24h wall-time jobs:
- You can structure training as **multiple contiguous jobs** that each run for a fixed step budget and resume from the latest checkpoint.

## 3) Default steps (train/eval/SFT)

The “Default Steps” docs describe the standard pipeline steps for:
- pretraining (`default_train`)
- evaluation (`default_eval`)
- supervised fine-tuning (`default_sft`) and related evaluation steps

This is directly relevant to your “fine-tunability / steering” angle, because it suggests the infra already has a notion of “pretrain → fine-tune → evaluate” built in.

Source: https://marin.readthedocs.io/en/latest/executor/steps.html

## 4) Local GPU environment setup (relevant to 4×A40)

Marin docs include a GPU-focused “Setting up a Local GPU Environment” tutorial. It highlights:
- CUDA-related environment setup
- a “train tiny model on GPU” tutorial as a sanity check

Source: https://marin.readthedocs.io/en/latest/tutorials/local_gpu.html

## 5) Marin’s documented MoE experience: the “MoEs really better than dense models?” issue

Marin has a concrete GitHub issue documenting an MoE-vs-dense experiment:
- It compares an **8×1B MoE** to a **1B dense** model under matched data/optimizer settings.
- It reports that the MoE has **lower MFU**, but becomes **better after ~20 hours** in terms of “training efficiency” (as measured in that setup).

Source: GitHub issue #1183 — https://github.com/marin-community/marin/issues/1183

The issue links to a DeepWiki section that documents how MoE is represented in the codebase/docs.  
Source: https://deepwiki.com/marin-community/marin/5.6-mixture-of-experts

### Why this issue matters for your A40 plan

It gives a concrete warning that matters for “equal wall-clock” comparisons:
- Even if MoE is more tokens-efficient, **lower MFU can erase gains** at smaller scales/shorter runs.
- Your 24h max runtime per submission is close to the “~20h” regime where their experiment saw a crossover—so your cluster constraint is not incidental; it can become part of the experimental design.

## 6) Other Marin issues suggesting a culture of controlled comparisons

Examples of issues that indicate Marin’s use of “experiment issues” to coordinate systematic comparisons:
- “Evaluate different optimizers” (#1290) — https://github.com/marin-community/marin/issues/1290  
- “Data annealing: target tokens/epoch and schedules” (#784) — https://github.com/marin-community/marin/issues/784

These are useful precedents for how to structure and document *your* experimental campaign (architecture comparisons + steering).

## 7) Practical recommendations for your project (given 4×A40 + 24h)

1) **Start with a “tiny GPU training” sanity check** using the local GPU tutorial.
2) **Decide early whether you care about**:
   - iso-FLOPs comparisons (tokens-fixed) vs
   - iso-wall-clock comparisons (time-fixed) vs
   - iso-quality comparisons (loss/perplexity-fixed).
3) For MoE runs, plan to log:
   - MFU / throughput
   - routing stats (expert load, entropy, token dropping)
   - any all-to-all communication overhead
4) For job resubmissions, make checkpointing and `initialize_from_checkpoint_path` part of the *standard* run template.

