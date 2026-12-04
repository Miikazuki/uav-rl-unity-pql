"""CLI entrypoint for training Unity UAV agents with Parallel Q-Learning (PQL)."""

import argparse
from pql.trainer import PqlConfig, PqlTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Unity UAV with Parallel Q-Learning (PQL).")
    parser.add_argument("--env", default="Builds/DroneHeadless/DroneHeadless.exe", help="Headless Unity executable path.")
    parser.add_argument("--num-envs", type=int, default=4, help="Number of parallel Unity processes.")
    parser.add_argument("--max-steps", type=int, default=500_000, help="Total agent environment steps.")
    parser.add_argument("--time-scale", type=float, default=20.0, help="Unity simulation time scale.")
    parser.add_argument("--base-port", type=int, default=5060, help="Base TCP port for worker_id=0.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")

    parser.add_argument("--batch-size", type=int, default=1024, help="Mini-batch size for V-learner and P-learner.")
    parser.add_argument("--buffer-size", type=int, default=500_000, help="GPU replay buffer capacity.")
    parser.add_argument("--beta-av", type=float, default=0.25, help="Actor-to-V-learner speed ratio (e.g. 0.25 = 1:4).")
    parser.add_argument("--beta-pv", type=float, default=0.5, help="P-learner-to-V-learner speed ratio (e.g. 0.5 = 1:2).")
    parser.add_argument("--n-step", type=int, default=3, help="N-step return horizon.")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor.")
    parser.add_argument("--tau", type=float, default=0.01, help="Target Q-network soft-update rate.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate for Actor and Critic.")
    parser.add_argument("--grad-clip", type=float, default=0.5, help="Gradient norm clipping threshold.")
    parser.add_argument("--reward-scale", type=float, default=0.1, help="Reward scaling factor for Q updates.")

    parser.add_argument("--sigma-min", type=float, default=0.02, help="Minimum mixed exploration noise std.")
    parser.add_argument("--sigma-max", type=float, default=0.40, help="Maximum mixed exploration noise std.")
    parser.add_argument("--hidden-units", type=int, default=256, help="MLP hidden layer width.")
    parser.add_argument("--num-layers", type=int, default=3, help="Number of hidden layers.")
    parser.add_argument("--warmup-steps", type=int, default=32, help="Actor rollout steps before learner updates.")
    parser.add_argument("--sync-interval", type=int, default=4, help="Weight sync interval in learner updates.")

    parser.add_argument("--distributional", action="store_true", help="Enable distributional C51 critic (PQL-D).")
    parser.add_argument("--no-guidance", action="store_true", help="Disable DroneAgent aerodynamic guidance.")
    parser.add_argument("--difficulty", type=float, default=None, help="Optional target_difficulty override.")

    parser.add_argument("--run-id", default="pql_drone_1", help="Run identifier under results/.")
    parser.add_argument("--summary-freq", type=int, default=10_000, help="Logging interval in agent steps.")
    parser.add_argument("--export-to-assets", action="store_true", help="Copy final Drone_PQL.onnx to Assets/.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PqlConfig(
        env_path=args.env,
        num_envs=args.num_envs,
        max_steps=args.max_steps,
        time_scale=args.time_scale,
        base_port=args.base_port,
        seed=args.seed,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        beta_av=args.beta_av,
        beta_pv=args.beta_pv,
        n_step=args.n_step,
        gamma=args.gamma,
        tau=args.tau,
        lr=args.lr,
        grad_clip=args.grad_clip,
        reward_scale=args.reward_scale,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        hidden_units=args.hidden_units,
        num_layers=args.num_layers,
        warmup_steps=args.warmup_steps,
        sync_interval=args.sync_interval,
        distributional=args.distributional,
        no_guidance=args.no_guidance,
        difficulty=args.difficulty,
        run_id=args.run_id,
        summary_freq=args.summary_freq,
        export_to_assets=args.export_to_assets,
    )
    trainer = PqlTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
