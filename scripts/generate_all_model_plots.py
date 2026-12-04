"""Generate publication-quality (300 DPI) layered-band plots and full-span comparison."""

import csv
from collections import defaultdict
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_DIR / "data"
FIG_DIR = REPO_DIR / "outputs" / "plots"
DETAILED_CSV = DOCS_DIR / "logs_detallados_5modelos_5seeds.csv"
SUMMARY_CSV = DOCS_DIR / "resumen_5modelos_5seeds.csv"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["mathtext.fontset"] = "cm"

GRID_K = np.arange(25.0, 501.0, 25.0)  # 25k .. 500k

MODEL_SPECS = [
    ("PPO Base", "PPO Base (On-Policy)", "#1f5a99", "#3b82c4", "individual_ppo.png"),
    ("SAC", "SAC (Off-Policy Máx. Entropía)", "#c85a17", "#e67e22", "individual_sac.png"),
    ("Curiosity (ICM)", "PPO + Curiosity (ICM)", "#1b7837", "#3ca35a", "individual_icm.png"),
    ("RND", "PPO + RND (Destilación Aleatoria)", "#5e3c99", "#7f5fc2", "individual_rnd.png"),
    ("PQL", "Parallel Q-Learning (PQL)", "#b8001f", "#d9485f", "individual_pql_5seeds.png"),
]


def load_all_data() -> tuple[dict[str, dict[int, dict[str, np.ndarray]]], dict[str, dict[str, dict[str, float]]]]:
    raw = defaultdict(lambda: defaultdict(list))
    with open(DETAILED_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw[row["modelo"]][int(row["seed"])].append(row)

    data: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    for model, seed_dict in raw.items():
        data[model] = {}
        for seed, rows in sorted(seed_dict.items()):
            rows.sort(key=lambda r: float(r["steps"]))
            sk = np.array([float(r["steps"]) / 1000.0 for r in rows])
            mins = np.array([float(r["elapsed_sec"]) / 60.0 for r in rows])
            rew = np.array([float(r["mean_reward"]) for r in rows])
            data[model][seed] = {
                "steps_k": GRID_K,
                "minutes": np.interp(GRID_K, sk, mins),
                "reward": np.interp(GRID_K, sk, rew),
            }

    summary: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    with open(SUMMARY_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            summary[row["modelo"]][row["seed"]] = {
                k: float(v) for k, v in row.items() if k not in ("modelo", "seed")
            }
    return data, summary


def style_clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.yaxis.grid(True, linestyle="--", color="#c8c8c8", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def plot_individual_layered(
    model_id: str,
    title_name: str,
    main_color: str,
    band_color: str,
    out_filename: str,
    by_seed: dict[int, dict[str, np.ndarray]],
    model_summary: dict[str, dict[str, float]],
) -> None:
    seeds = sorted(by_seed.keys())
    n = len(seeds)
    x = GRID_K
    r_mat = np.vstack([by_seed[s]["reward"] for s in seeds])

    r_mean = r_mat.mean(axis=0)
    r_std = r_mat.std(axis=0, ddof=1)
    r_se = r_std / np.sqrt(n)

    # Identify best-performing seed by final reward for clean observed reference trace
    best_seed_idx = int(np.argmax(r_mat[:, -1]))
    best_seed = seeds[best_seed_idx]

    fig, ax = plt.subplots(figsize=(8.2, 3.85), dpi=300)
    style_clean_axes(ax)

    # Double concentric bands without heavy borders (matching reference visual style)
    ax.fill_between(
        x, r_mean - r_std, r_mean + r_std,
        color=band_color, alpha=0.42, edgecolor="none",
        label=rf"Banda $\mu \pm 1\sigma$ ($n={n}$ semillas)",
    )
    ax.fill_between(
        x, r_mean - r_se, r_mean + r_se,
        color=main_color, alpha=0.38, edgecolor="none",
        label=rf"Banda error estándar ($\mu \pm \mathrm{{SE}}$)",
    )

    # Subtle individual seed traces in the background
    for idx in range(n):
        if idx == best_seed_idx:
            continue
        ax.plot(x, r_mat[idx], color="#6c757d", linewidth=0.85, alpha=0.35)

    # Best individual seed trace in contrasting deep navy
    ax.plot(
        x, r_mat[best_seed_idx], color="#173f6b", linewidth=1.7, alpha=0.9,
        label=f"Mejor semilla observada (s{best_seed})",
    )

    # Central mean trajectory
    ax.plot(
        x, r_mean, color=main_color, linewidth=2.8, zorder=5,
        label=rf"Media {model_id} ($\mu$, $n={n}$)",
    )

    ax.axhline(0, color="#666666", linestyle=":", linewidth=0.95, alpha=0.8)

    mu_f = model_summary["MEDIA"]["final_reward"]
    sd_f = model_summary["DESV_EST"]["final_reward"]
    ci_f = model_summary["IC95"]["final_reward"]
    mu_min = model_summary["MEDIA"]["elapsed_sec"] / 60.0

    # End value callout right of curve (like '3,800' in reference)
    ax.text(
        506.0, float(r_mean[-1]), f"{mu_f:+.2f}",
        color=main_color, fontsize=9.5, fontweight="bold", va="center", ha="left",
    )

    y_min = float(np.min(np.minimum(r_mat.min(axis=0), r_mean - r_std)))
    y_max = float(np.max(np.maximum(r_mat.max(axis=0), r_mean + r_std)))
    pad = max(2.5, 0.10 * (y_max - y_min))
    ax.set_ylim(y_min - pad, y_max + pad)
    ax.set_xlim(20, 540)
    ax.set_xticks([25, 100, 200, 300, 400, 500])
    ax.set_xticklabels(["25k", "100k", "200k", "300k", "400k", "500k"], fontsize=8.8)
    ax.tick_params(axis="y", labelsize=8.8)

    ax.set_ylabel(r"Recompensa Media ($R_t$)", fontsize=9.6, fontweight="bold", color="#222222")
    ax.set_title(
        f"{title_name} — Pasos vs. Recompensa ($n={n}$ Semillas)",
        loc="left", fontsize=11.2, fontweight="bold", color="#164273", pad=10,
    )

    ax.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2,
        frameon=False, fontsize=8.4, handlelength=2.2, columnspacing=1.8,
    )

    fig.text(
        0.08, 0.015,
        f"Resumen 500k pasos: R_final = {mu_f:+.2f} ± {sd_f:.2f} (IC95%: ±{ci_f:.2f}) | Tiempo medio = {mu_min:.2f} min (64 drones headless)",
        fontsize=7.8, color="#444444",
    )

    plt.subplots_adjust(left=0.10, right=0.94, top=0.88, bottom=0.28)
    out_path = FIG_DIR / out_filename
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_overlaid_comparison(
    data: dict[str, dict[int, dict[str, np.ndarray]]],
    summary: dict[str, dict[str, dict[str, float]]],
) -> None:
    fig, (ax_steps, ax_time) = plt.subplots(2, 1, figsize=(8.8, 6.4), dpi=300)
    style_clean_axes(ax_steps)
    style_clean_axes(ax_time)

    # Determine SAC total duration to align all models across full wall-clock axis
    sac_max_min = float(np.mean([data["SAC"][s]["minutes"][-1] for s in sorted(data["SAC"].keys())]))

    handles = []
    labels = []

    # Label offsets at x=505 for panel (a) and x=sac_max_min+0.4 for panel (b) to prevent overlap
    final_vals = {m: summary[m]["MEDIA"]["final_reward"] for m, *_ in MODEL_SPECS}
    y_offsets_a = {"PQL": +3.0, "SAC": -3.5, "PPO Base": +1.8, "Curiosity (ICM)": -0.5, "RND": -5.5}
    y_offsets_b = {"PQL": +3.2, "SAC": -3.5, "PPO Base": +2.2, "Curiosity (ICM)": -0.6, "RND": -6.0}

    for model_id, _, main_color, band_color, _ in MODEL_SPECS:
        seeds = sorted(data[model_id].keys())
        n = len(seeds)
        r_mat = np.vstack([data[model_id][s]["reward"] for s in seeds])
        t_mat = np.vstack([data[model_id][s]["minutes"] for s in seeds])

        r_mean = r_mat.mean(axis=0)
        r_se = r_mat.std(axis=0, ddof=1) / np.sqrt(n)
        t_mean = t_mat.mean(axis=0)

        lw = 2.6 if model_id == "PQL" else 1.85
        alpha_fill = 0.42 if model_id == "PQL" else (0.28 if model_id == "SAC" else 0.34)
        z_fill = 4 if model_id == "PQL" else (1 if model_id == "SAC" else 2)
        z = 6 if model_id == "PQL" else 3
        label = f"{model_id} ($n=5$)"

        # --- Panel (a): Steps vs Reward (overlaid layered bands) ---
        ax_steps.fill_between(GRID_K, r_mean - r_se, r_mean + r_se, color=band_color, alpha=alpha_fill, edgecolor="none", zorder=z_fill)
        line, = ax_steps.plot(GRID_K, r_mean, color=main_color, linewidth=lw, label=label, zorder=z)
        handles.append(line)
        labels.append(label)

        ax_steps.text(
            506.0, float(r_mean[-1]) + y_offsets_a[model_id],
            f"{final_vals[model_id]:+.1f}",
            color=main_color, fontsize=8.3, fontweight="bold", va="center", ha="left",
        )

        # --- Panel (b): Wall-Clock Time vs Reward (constant plateau extension after 500k to SAC total time) ---
        if t_mean[-1] < sac_max_min - 0.05:
            t_ext = np.append(t_mean, sac_max_min)
            r_ext = np.append(r_mean, r_mean[-1])
            se_ext = np.append(r_se, r_se[-1])
        else:
            t_ext, r_ext, se_ext = t_mean, r_mean, r_se

        ax_time.fill_between(
            t_ext, r_ext - se_ext, r_ext + se_ext,
            color=band_color, alpha=alpha_fill, edgecolor="none", zorder=z_fill,
        )
        # Actual training trajectory up to 500k
        ax_time.plot(t_mean, r_mean, color=main_color, linewidth=lw, zorder=z)
        # Constant post-500k horizontal extension (unchanged final performance across remaining wall-clock span)
        if t_mean[-1] < sac_max_min - 0.05:
            ax_time.plot(
                [t_mean[-1], sac_max_min], [r_mean[-1], r_mean[-1]],
                color=main_color, linewidth=lw * 0.9, linestyle="-", alpha=0.85, zorder=z,
            )
        # Mark exact 500k completion point
        ax_time.scatter([t_mean[-1]], [r_mean[-1]], color=main_color, s=28, zorder=z + 2)

        ax_time.text(
            sac_max_min + 0.35, float(r_mean[-1]) + y_offsets_b[model_id],
            f"{model_id}: {final_vals[model_id]:+.1f} ({t_mean[-1]:.1f}m)",
            color=main_color, fontsize=7.9, fontweight="bold", va="center", ha="left",
        )

    ax_steps.axhline(0, color="#666666", linestyle=":", linewidth=0.95, alpha=0.8)
    ax_steps.set_xlim(20, 540)
    ax_steps.set_xticks([25, 100, 200, 300, 400, 500])
    ax_steps.set_xticklabels(["25k", "100k", "200k", "300k", "400k", "500k"], fontsize=8.8)
    ax_steps.set_ylim(-55, 40)
    ax_steps.set_ylabel(r"Recompensa Media ($R_t$)", fontsize=9.5, fontweight="bold")
    ax_steps.set_xlabel(r"Pasos de Entrenamiento", fontsize=9.3, fontweight="bold")
    ax_steps.set_title(
        r"(a) Desempeño Superpuesto: Pasos vs. Recompensa ($n=5$ Semillas, Bandas $\mu \pm \mathrm{SE}$)",
        loc="left", fontsize=10.4, fontweight="bold", color="#164273", pad=7,
    )

    ax_time.axhline(0, color="#666666", linestyle=":", linewidth=0.95, alpha=0.8)
    pql_min = float(np.mean([data["PQL"][s]["minutes"][-1] for s in sorted(data["PQL"].keys())]))
    ax_time.axvline(pql_min, color="#b8001f", linestyle="--", linewidth=0.95, alpha=0.55)
    ax_time.set_xlim(0, sac_max_min + 9.5)
    ax_time.set_ylim(-55, 46)
    ax_time.set_ylabel(r"Recompensa Media ($R_t$)", fontsize=9.5, fontweight="bold")
    ax_time.set_xlabel("Tiempo Real — Wall-Clock Time (minutos, 64 drones headless; meseta constante tras completar 500k)", fontsize=9.1, fontweight="bold")
    ax_time.set_title(
        r"(b) Eficiencia Temporal Superpuesta vs. Duración Total de SAC (27.1 min)",
        loc="left", fontsize=10.4, fontweight="bold", color="#164273", pad=7,
    )
    ax_time.annotate(
        rf"PQL alcanza +{final_vals['PQL']:.2f} en {pql_min:.2f} min" + "\n" + "(los puntos marcan el fin de 500k pasos)",
        xy=(pql_min, final_vals["PQL"]), xytext=(8.5, 34.5),
        arrowprops=dict(arrowstyle="->", color="#b8001f", lw=1.2),
        fontsize=8.0, fontweight="bold", color="#8c0018",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fff5f5", edgecolor="#b8001f", lw=0.8),
    )

    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
        ncol=5, frameon=False, fontsize=8.5, handlelength=2.0, columnspacing=1.3,
    )
    plt.subplots_adjust(top=0.90, bottom=0.09, left=0.085, right=0.96, hspace=0.40)

    for fname in ("comparativa_5modelos_error.png", "comparativa_pql_vs_baselines.png"):
        out_path = FIG_DIR / fname
        plt.savefig(out_path, dpi=300)
        print(f"Saved {out_path}")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data, summary = load_all_data()
    for model_id, title_name, main_color, band_color, fname in MODEL_SPECS:
        plot_individual_layered(model_id, title_name, main_color, band_color, fname, data[model_id], summary[model_id])
    generate_overlaid_comparison(data, summary)


if __name__ == "__main__":
    main()
