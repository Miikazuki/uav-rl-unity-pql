"""Orchestrate 5 independent 500k-step runs for PPO, SAC, ICM, and RND on headless Unity and consolidate all 5 models."""

import argparse
import csv
import glob
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
from tensorboard.backend.event_processing import event_accumulator


PROJECT_DIR = Path(__file__).resolve().parent
DOCS_DIR = PROJECT_DIR / "data"
DOCS_DIR.mkdir(parents=True, exist_ok=True)
MLAGENTS_LEARN = os.environ.get("MLAGENTS_LEARN") or shutil.which("mlagents-learn") or "mlagents-learn"
ENV_EXE = PROJECT_DIR / "Builds" / "DroneHeadless" / "DroneHeadless.exe"

SEEDS = [42, 101, 202, 303, 404]
METHOD_SPECS = {
    "ppo": ("PPO Base", "PPO Base (On-Policy)", "configs_5seeds/ppo_headless.yaml", 5120),
    "sac": ("SAC", "SAC (Off-Policy Max. Entropia)", "configs_5seeds/sac_headless.yaml", 5170),
    "icm": ("Curiosity (ICM)", "PPO + Curiosity (ICM)", "configs_5seeds/icm_headless.yaml", 5220),
    "rnd": ("RND", "PPO + RND (Destilacion)", "configs_5seeds/rnd_headless.yaml", 5270),
}


def find_event_file(run_id: str) -> Path | None:
    pattern = str(PROJECT_DIR / "results" / run_id / "DroneNavigation" / "events.out.tfevents*")
    matches = sorted(glob.glob(pattern))
    return Path(matches[-1]) if matches else None


def extract_tb_scalars(run_id: str) -> list[dict[str, float]]:
    ev_path = find_event_file(run_id)
    if ev_path is None:
        return []
    ea = event_accumulator.EventAccumulator(str(ev_path), size_guidance={"scalars": 0})
    ea.Reload()
    tags = set(ea.Tags().get("scalars", []))
    if "Environment/Cumulative Reward" not in tags:
        return []

    rew_events = ea.Scalars("Environment/Cumulative Reward")
    if not rew_events:
        return []

    len_map = {e.step: float(e.value) for e in ea.Scalars("Environment/Episode Length")} if "Environment/Episode Length" in tags else {}

    vloss_tag = "Losses/Value Loss" if "Losses/Value Loss" in tags else ("Losses/Q1 Loss" if "Losses/Q1 Loss" in tags else None)
    vloss_map = {e.step: float(e.value) for e in ea.Scalars(vloss_tag)} if vloss_tag else {}
    ploss_map = {e.step: float(e.value) for e in ea.Scalars("Losses/Policy Loss")} if "Losses/Policy Loss" in tags else {}

    t0 = min(float(e.wall_time) for e in rew_events)
    rows: list[dict[str, float]] = []
    for e in rew_events:
        step = int(e.step)
        val = float(e.value)
        if not math.isfinite(val):
            return []
        rows.append(
            {
                "steps": float(step),
                "elapsed_sec": max(0.0, float(e.wall_time) - t0),
                "mean_reward": val,
                "mean_ep_len": len_map.get(step, 0.0),
                "value_loss": vloss_map.get(step, 0.0),
                "policy_loss": ploss_map.get(step, 0.0),
            }
        )
    rows.sort(key=lambda r: r["steps"])
    return rows


def is_run_complete(run_id: str) -> bool:
    rows = extract_tb_scalars(run_id)
    if len(rows) < 15:
        return False
    return rows[-1]["steps"] >= 500_000


def run_single(method: str, seed_idx: int, seed: int) -> None:
    _, _, yaml_rel, base_port_start = METHOD_SPECS[method]
    run_id = f"bench5_{method}_s{seed}"
    if is_run_complete(run_id):
        print(f"[Baselines] Reusing completed run '{run_id}'.", flush=True)
        return

    port = base_port_start + seed_idx * 10
    print(f"\n[Baselines] Running method={method} seed={seed} -> run_id='{run_id}' (base-port={port})...", flush=True)
    cmd = [
        str(MLAGENTS_LEARN),
        yaml_rel,
        f"--env={ENV_EXE}",
        "--num-envs=4",
        "--no-graphics",
        "--time-scale=20",
        "--torch-device=cuda",
        f"--seed={seed}",
        f"--run-id={run_id}",
        f"--base-port={port}",
        "--force",
    ]
    t_start = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(PROJECT_DIR), check=False)
    elapsed = time.perf_counter() - t_start
    if res.returncode != 0:
        raise RuntimeError(f"Run '{run_id}' failed with exit code {res.returncode}")
    if not is_run_complete(run_id):
        raise RuntimeError(f"Run '{run_id}' finished without complete TensorBoard scalars up to 500k steps.")
    print(f"[Baselines] Completed '{run_id}' in {elapsed:.1f}s.", flush=True)
    time.sleep(3.0)


def consolidate_all() -> None:
    detailed_out = DOCS_DIR / "logs_detallados_5modelos_5seeds.csv"
    summary_out = DOCS_DIR / "resumen_5modelos_5seeds.csv"

    detailed_rows: list[list[object]] = []
    summary_by_model: dict[str, list[dict[str, float]]] = {}

    for method in ("ppo", "sac", "icm", "rnd"):
        model_label, algo_label, _, _ = METHOD_SPECS[method]
        summary_by_model[model_label] = []
        for seed in SEEDS:
            run_id = f"bench5_{method}_s{seed}"
            rows = extract_tb_scalars(run_id)
            if not rows:
                raise RuntimeError(f"Missing TensorBoard data for '{run_id}'.")

            # Use wall_time duration scaled linearly if first summary logged at 25k
            step0 = rows[0]["steps"]
            step_end = rows[-1]["steps"]
            raw_elapsed = rows[-1]["elapsed_sec"]
            # Estimate full 0..end elapsed compensating 0..step0 interval
            scale = step_end / max(1.0, step_end - step0) if len(rows) > 1 and step0 > 0 else 1.0
            total_elapsed = raw_elapsed * scale if raw_elapsed > 0 else 1.0

            step_pos = -1
            best_r = -float("inf")
            for r in rows:
                if r["mean_reward"] > best_r:
                    best_r = r["mean_reward"]
                if step_pos == -1 and r["mean_reward"] > 0.0:
                    step_pos = int(r["steps"])
                adj_elapsed = r["elapsed_sec"] + (total_elapsed - raw_elapsed)
                detailed_rows.append(
                    [
                        model_label,
                        algo_label,
                        seed,
                        run_id,
                        int(r["steps"]),
                        round(adj_elapsed, 2),
                        round(r["mean_reward"], 4),
                        round(r["mean_ep_len"], 2),
                        round(r["value_loss"], 6),
                        round(r["policy_loss"], 6),
                    ]
                )

            summary_by_model[model_label].append(
                {
                    "seed": float(seed),
                    "final_reward": rows[-1]["mean_reward"],
                    "best_reward": best_r,
                    "final_ep_len": rows[-1]["mean_ep_len"],
                    "step_pos_reward": float(step_pos),
                    "elapsed_sec": total_elapsed,
                    "fps": step_end / total_elapsed,
                }
            )

    # Append PQL 5 seeds from logs_detallados_pql_5seeds.csv and resumen_pql_5seeds.csv
    pql_logs_csv = DOCS_DIR / "logs_detallados_pql_5seeds.csv"
    pql_sum_csv = DOCS_DIR / "resumen_pql_5seeds.csv"
    with open(pql_logs_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            detailed_rows.append(
                [
                    "PQL",
                    "Parallel Q-Learning (Off-Policy Paralelo)",
                    int(row["seed"]),
                    row["run_id"],
                    int(row["steps"]),
                    float(row["elapsed_sec"]),
                    float(row["mean_reward"]),
                    float(row["mean_ep_len"]),
                    float(row["q_loss"]),
                    float(row["p_loss"]),
                ]
            )

    summary_by_model["PQL"] = []
    with open(pql_sum_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["seed"] in ("MEDIA", "DESV_EST"):
                continue
            summary_by_model["PQL"].append(
                {
                    "seed": float(row["seed"]),
                    "final_reward": float(row["final_reward"]),
                    "best_reward": float(row["best_reward"]),
                    "final_ep_len": float(row["final_ep_len"]),
                    "step_pos_reward": float(row["step_pos_reward"]),
                    "elapsed_sec": float(row["elapsed_sec"]),
                    "fps": float(row["fps"]),
                }
            )

    with open(detailed_out, "w", newline="", encoding="utf-8") as df:
        dw = csv.writer(df)
        dw.writerow(
            [
                "modelo",
                "algoritmo",
                "seed",
                "run_id",
                "steps",
                "elapsed_sec",
                "mean_reward",
                "mean_ep_len",
                "value_loss",
                "policy_loss",
            ]
        )
        dw.writerows(detailed_rows)

    metrics = ["final_reward", "best_reward", "final_ep_len", "step_pos_reward", "elapsed_sec", "fps"]
    with open(summary_out, "w", newline="", encoding="utf-8") as sf:
        sw = csv.writer(sf)
        sw.writerow(["modelo", "seed"] + metrics)
        for model_label, rows in summary_by_model.items():
            for r in rows:
                sw.writerow(
                    [
                        model_label,
                        int(r["seed"]),
                        round(r["final_reward"], 4),
                        round(r["best_reward"], 4),
                        round(r["final_ep_len"], 2),
                        int(r["step_pos_reward"]),
                        round(r["elapsed_sec"], 2),
                        round(r["fps"], 1),
                    ]
                )
            means = [float(np.mean([r[m] for r in rows])) for m in metrics]
            stds = [float(np.std([r[m] for r in rows], ddof=1)) for m in metrics]
            ci95 = [2.776 * s / math.sqrt(len(rows)) for s in stds]
            sw.writerow([model_label, "MEDIA"] + [round(v, 4) for v in means])
            sw.writerow([model_label, "DESV_EST"] + [round(v, 4) for v in stds])
            sw.writerow([model_label, "IC95"] + [round(v, 4) for v in ci95])
            print(
                f"[Summary] {model_label:16s} | R_final={means[0]:+.2f}±{stds[0]:.2f} | "
                f"R_max={means[1]:+.2f}±{stds[1]:.2f} | Pos={means[3]:.0f} | "
                f"Time={means[4]:.1f}s | FPS={means[5]:.1f}"
            )

    print(f"[Baselines] Consolidated files saved:\n  - {detailed_out}\n  - {summary_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 5 seeds for baseline RL methods.")
    parser.add_argument("--methods", nargs="+", choices=["ppo", "sac", "icm", "rnd"], default=["ppo", "sac", "icm", "rnd"])
    parser.add_argument("--consolidate", action="store_true", help="Consolidate all 5 models x 5 seeds after running.")
    parser.add_argument("--consolidate-only", action="store_true", help="Only consolidate existing runs without training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.consolidate_only:
        for method in args.methods:
            for seed_idx, seed in enumerate(SEEDS):
                run_single(method, seed_idx, seed)
    if args.consolidate or args.consolidate_only:
        consolidate_all()


if __name__ == "__main__":
    main()
