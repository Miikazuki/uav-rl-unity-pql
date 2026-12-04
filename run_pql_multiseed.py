"""Run and consolidate 5 independent 500k-step PQL training seeds for IEEE statistical validation."""

import csv
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import onnx
from onnx import numpy_helper


PROJECT_DIR = Path(__file__).resolve().parent
DOCS_DIR = PROJECT_DIR / "data"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

RUNS: list[tuple[int, str, int]] = [
    (42, "pql_drone_500k_v2", 5070),
    (101, "pql_drone_500k_s101", 5080),
    (202, "pql_drone_500k_s202", 5090),
    (303, "pql_drone_500k_s303", 5100),
    (404, "pql_drone_500k_s404", 5110),
]


def is_run_complete(run_id: str) -> bool:
    run_dir = PROJECT_DIR / "results" / run_id
    logs_path = run_dir / "pql_logs.csv"
    summary_path = run_dir / "pql_summary.csv"
    if not logs_path.exists() or not summary_path.exists():
        return False
    try:
        with open(logs_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) < 20:
            return False
        for row in rows:
            for key in ("mean_reward", "mean_ep_len", "q_loss", "p_loss"):
                val = float(row[key])
                if not math.isfinite(val):
                    return False
        return True
    except Exception:
        return False


def validate_onnx_file(onnx_path: Path) -> None:
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite initializer '{init.name}' in {onnx_path}")


def main() -> None:
    for idx, (seed, run_id, port) in enumerate(RUNS):
        if is_run_complete(run_id):
            print(f"[Multiseed] Reusing completed run '{run_id}' (seed={seed}).", flush=True)
            continue

        print(f"\n[Multiseed] Starting seed={seed} -> run_id='{run_id}' (base-port={port})...", flush=True)
        cmd = [
            sys.executable,
            str(PROJECT_DIR / "train_pql_unity.py"),
            "--num-envs", "4",
            "--max-steps", "500000",
            "--summary-freq", "25000",
            "--seed", str(seed),
            "--run-id", run_id,
            "--base-port", str(port),
        ]
        res = subprocess.run(cmd, cwd=str(PROJECT_DIR), check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Run '{run_id}' (seed={seed}) failed with exit code {res.returncode}")

        if not is_run_complete(run_id):
            raise RuntimeError(f"Run '{run_id}' finished but logs failed completeness/NaN validation.")

        if idx < len(RUNS) - 1:
            time.sleep(3.0)

    detailed_out = DOCS_DIR / "logs_detallados_pql_5seeds.csv"
    summary_out = DOCS_DIR / "resumen_pql_5seeds.csv"

    summary_rows: list[dict[str, object]] = []
    best_overall_reward = -float("inf")
    best_overall_onnx: Path | None = None

    with open(detailed_out, "w", newline="", encoding="utf-8") as df:
        d_writer = csv.writer(df)
        d_writer.writerow(
            [
                "seed",
                "run_id",
                "steps",
                "elapsed_sec",
                "fps",
                "episodes",
                "mean_reward",
                "mean_ep_len",
                "q_loss",
                "p_loss",
                "v_updates",
                "p_updates",
            ]
        )

        for seed, run_id, _ in RUNS:
            run_dir = PROJECT_DIR / "results" / run_id
            with open(run_dir / "pql_logs.csv", "r", encoding="utf-8") as lf:
                log_rows = list(csv.DictReader(lf))

            step_pos = ""
            for row in log_rows:
                mean_r = float(row["mean_reward"])
                if step_pos == "" and mean_r > 0.0:
                    step_pos = int(row["steps"])
                d_writer.writerow(
                    [
                        seed,
                        run_id,
                        int(row["steps"]),
                        float(row["elapsed_sec"]),
                        float(row["fps"]),
                        int(row["episodes"]),
                        mean_r,
                        float(row["mean_ep_len"]),
                        float(row["q_loss"]),
                        float(row["p_loss"]),
                        int(row["v_updates"]),
                        int(row["p_updates"]),
                    ]
                )

            with open(run_dir / "pql_summary.csv", "r", encoding="utf-8") as sf:
                srow = list(csv.DictReader(sf))[0]

            final_reward = float(log_rows[-1]["mean_reward"])
            best_reward = float(srow["best_mean_return"])
            final_ep_len = float(log_rows[-1]["mean_ep_len"])
            elapsed_sec = float(srow["elapsed_sec"])
            fps = float(srow["fps"])

            summary_rows.append(
                {
                    "seed": seed,
                    "run_id": run_id,
                    "final_reward": final_reward,
                    "best_reward": best_reward,
                    "final_ep_len": final_ep_len,
                    "step_pos_reward": step_pos if step_pos != "" else -1,
                    "elapsed_sec": elapsed_sec,
                    "fps": fps,
                }
            )

            cand_best = run_dir / "Drone_PQL_best.onnx"
            cand_final = run_dir / "Drone_PQL.onnx"
            cand_path = cand_best if cand_best.exists() else cand_final
            if best_reward > best_overall_reward and cand_path.exists():
                best_overall_reward = best_reward
                best_overall_onnx = cand_path

    if best_overall_onnx is not None:
        validate_onnx_file(best_overall_onnx)
        assets_onnx = PROJECT_DIR / "Assets" / "Drone_PQL.onnx"
        shutil.copy2(best_overall_onnx, assets_onnx)
        validate_onnx_file(assets_onnx)
        print(f"[Multiseed] Exported overall best ONNX ({best_overall_onnx}) with Best MeanR={best_overall_reward:+.3f} -> {assets_onnx}")

    metrics = ["final_reward", "best_reward", "final_ep_len", "step_pos_reward", "elapsed_sec", "fps"]
    with open(summary_out, "w", newline="", encoding="utf-8") as sf:
        sw = csv.writer(sf)
        sw.writerow(["seed", "run_id"] + metrics)
        for r in summary_rows:
            sw.writerow(
                [
                    r["seed"],
                    r["run_id"],
                    round(float(r["final_reward"]), 4),
                    round(float(r["best_reward"]), 4),
                    round(float(r["final_ep_len"]), 2),
                    int(r["step_pos_reward"]),
                    round(float(r["elapsed_sec"]), 2),
                    round(float(r["fps"]), 1),
                ]
            )

        means = [float(np.mean([float(r[m]) for r in summary_rows])) for m in metrics]
        stds = [float(np.std([float(r[m]) for r in summary_rows], ddof=1)) for m in metrics]
        sw.writerow(["MEDIA", "5_seeds"] + [round(v, 4) for v in means])
        sw.writerow(["DESV_EST", "5_seeds"] + [round(v, 4) for v in stds])

    print(f"[Multiseed] Consolidated CSVs written:\n  - {detailed_out}\n  - {summary_out}")
    for m, mu, sd in zip(metrics, means, stds):
        print(f"  {m}: {mu:.3f} +/- {sd:.3f}")


if __name__ == "__main__":
    main()
