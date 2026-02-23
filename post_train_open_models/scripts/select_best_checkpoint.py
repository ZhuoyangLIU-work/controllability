"""Phase 3.5: Query W&B for best SFT checkpoints and generate DPO sweep configs.

Model-aware top_k selection:
- MoE models: top 3 configs (-> 3 x 3beta x 3seeds = 27 DPO runs)
- Dense models: top 1 config (-> 1 x 3beta x 3seeds = 9 DPO runs)

Outputs:
- configs/sweep/generated/best_sft_checkpoints.json (human-readable)
- configs/sweep/generated/dpo_{model_name}.yaml (Hydra override per model)
"""

import argparse
import json
import logging
import os

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# MoE models get top-3 configs, dense models get top-1 (per proposal)
MOE_TOP_K = 3
DENSE_TOP_K = 1


def select_best_checkpoints(
    wandb_project: str,
    metric: str,
    output_dir: str = "configs/sweep/generated/",
) -> dict[str, list[str]]:
    """
    Query W&B API for all completed SFT runs and select best adapters per model.
    """
    import wandb

    api = wandb.Api()
    runs = api.runs(wandb_project, filters={"tags": {"$in": ["sft"]}, "state": "finished"})

    # Group runs by model name
    model_runs = {}
    for run in runs:
        model_name = run.config.get("model", {}).get("name", "unknown")
        if model_name not in model_runs:
            model_runs[model_name] = []
        model_runs[model_name].append(run)

    best_per_model = {}
    for model_name, runs_list in model_runs.items():
        # Determine top_k from model architecture
        is_moe = any(
            r.config.get("model", {}).get("is_moe", False)
            for r in runs_list
        )
        top_k = MOE_TOP_K if is_moe else DENSE_TOP_K

        # Group by config (excluding seed) and average metric across seeds
        config_scores = {}
        for run in runs_list:
            cfg = run.config
            config_key = (
                f"lr{cfg.get('training', {}).get('lr', '')}_"
                f"ep{cfg.get('training', {}).get('epochs', '')}_"
                f"{cfg.get('lora', {}).get('name', '')}_"
                f"{cfg.get('router', {}).get('name', '')}_"
                f"aux{cfg.get('training', {}).get('aux_loss_coef', '')}"
            )

            summary = run.summary
            score = summary.get(metric, None)
            if score is None:
                continue

            if config_key not in config_scores:
                config_scores[config_key] = {"scores": [], "adapter_paths": []}
            config_scores[config_key]["scores"].append(score)
            config_scores[config_key]["adapter_paths"].append(
                cfg.get("output_dir", run.id)
            )

        # Rank by mean score, select top_k
        ranked = sorted(
            config_scores.items(),
            key=lambda x: sum(x[1]["scores"]) / len(x[1]["scores"]),
            reverse=True,
        )

        best_paths = []
        for config_key, data in ranked[:top_k]:
            # Pick the best-performing seed's adapter path
            best_idx = data["scores"].index(max(data["scores"]))
            best_paths.append(data["adapter_paths"][best_idx])

        best_per_model[model_name] = best_paths
        logger.info(
            f"{model_name}: top_k={top_k} ({'MoE' if is_moe else 'Dense'}), "
            f"selected {len(best_paths)} configs"
        )

    # Write outputs
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, "best_sft_checkpoints.json")
    with open(json_path, "w") as f:
        json.dump(best_per_model, f, indent=2)
    logger.info(f"Saved checkpoint mapping to {json_path}")

    for model_name, adapter_paths in best_per_model.items():
        yaml_path = os.path.join(output_dir, f"dpo_{model_name}.yaml")
        _write_dpo_sweep_yaml(yaml_path, model_name, adapter_paths)
        logger.info(f"Generated DPO sweep config: {yaml_path}")

    return best_per_model


def _write_dpo_sweep_yaml(yaml_path: str, model_name: str, adapter_paths: list[str]):
    """Generate a Hydra sweep YAML for DPO with the selected SFT adapter paths."""
    paths_str = ",".join(adapter_paths)
    content = {
        "defaults": [
            {"override /model": model_name},
            {"override /task": "politeness_dpo"},
            {"override /training": "dpo"},
        ],
        "hydra": {
            "mode": "MULTIRUN",
            "sweeper": {
                "params": {
                    "sft_adapter_path": paths_str,
                    "training.dpo_beta": "0.1,0.3,0.5",
                    "seed": "42,123,456",
                },
            },
            "launcher": {
                "_target_": "hydra_plugins.hydra_submitit_launcher.config.SlurmQueueConf",
                "partition": "gpu",
                "gpus_per_node": 1,
                "mem_gb": 48,
                "timeout_min": 60,
                "constraint": "a40",
            },
        },
    }
    with open(yaml_path, "w") as f:
        yaml.dump(content, f, default_flow_style=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="moe-vs-dense-posttrain")
    parser.add_argument("--metric", default="eval/politeness_score")
    parser.add_argument("--output_dir", default="configs/sweep/generated/")
    args = parser.parse_args()

    select_best_checkpoints(
        wandb_project=args.project,
        metric=args.metric,
        output_dir=args.output_dir,
    )
