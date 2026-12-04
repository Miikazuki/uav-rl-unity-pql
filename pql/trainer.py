"""Concurrent 3-process (Actor, V-learner, P-learner) Parallel Q-Learning trainer."""

from dataclasses import asdict, dataclass
import csv
from pathlib import Path
import shutil
import threading
import time
import traceback
from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from pql.buffers import GpuStateReplayBuffer, GpuTransitionReplayBuffer, NStepBuffer
from pql.networks import (
    DeterministicActor,
    DistributionalDoubleQCritic,
    DoubleQCritic,
    RunningMeanStd,
    export_actor_to_onnx,
)
from pql.vec_env import UnityPqlVecEnv


@dataclass
class PqlConfig:
    env_path: str = "Builds/DroneHeadless/DroneHeadless.exe"
    num_envs: int = 4
    max_steps: int = 500_000
    time_scale: float = 20.0
    base_port: int = 5060
    seed: int = 42

    batch_size: int = 1024
    buffer_size: int = 500_000
    beta_av: float = 0.25
    beta_pv: float = 0.5
    n_step: int = 3
    gamma: float = 0.99
    tau: float = 0.01
    lr: float = 3e-4
    grad_clip: float = 0.5
    reward_scale: float = 0.1

    sigma_min: float = 0.02
    sigma_max: float = 0.40
    hidden_units: int = 256
    num_layers: int = 3
    warmup_steps: int = 32
    sync_interval: int = 4

    distributional: bool = False
    v_min: float = -10.0
    v_max: float = 10.0
    num_atoms: int = 51

    no_guidance: bool = False
    difficulty: Optional[float] = None

    run_id: str = "pql_drone_1"
    summary_freq: int = 10_000
    export_to_assets: bool = False


class PqlTrainer:
    """Implements PQL with concurrent Actor, V-learner, and P-learner threads on GPU."""

    def __init__(self, cfg: PqlConfig) -> None:
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type != "cuda":
            raise RuntimeError("PQL requires CUDA GPU acceleration, but CUDA is unavailable.")

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.results_dir = Path("results") / cfg.run_id
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.vec_env = UnityPqlVecEnv(
            env_path=cfg.env_path,
            num_envs=cfg.num_envs,
            base_port=cfg.base_port,
            time_scale=cfg.time_scale,
            no_guidance=cfg.no_guidance,
            difficulty=cfg.difficulty,
            seed=cfg.seed,
        )

        self.obs_dim = self.vec_env.obs_dim
        self.act_dim = self.vec_env.act_dim
        self.total_agents = self.vec_env.total_agents

        self.rms = RunningMeanStd(self.obs_dim, self.device)
        self.n_step_buffer = NStepBuffer(self.total_agents, n_step=cfg.n_step, gamma=cfg.gamma)
        self.v_buffer = GpuTransitionReplayBuffer(cfg.buffer_size, self.obs_dim, self.act_dim, self.device)
        self.p_buffer = GpuStateReplayBuffer(cfg.buffer_size, self.obs_dim, self.device)

        # Actor local policy
        self.pi_a = self._make_actor()

        # V-learner networks
        self.critic_v = self._make_critic()
        self.critic_v_target = self._make_critic()
        self.critic_v_target.load_state_dict(self.critic_v.state_dict())
        self.pi_v = self._make_actor()
        self.v_optimizer = torch.optim.Adam(self.critic_v.parameters(), lr=cfg.lr)

        # P-learner networks
        self.pi_p = self._make_actor()
        self.critic_p = self._make_critic()
        self.p_optimizer = torch.optim.Adam(self.pi_p.parameters(), lr=cfg.lr)

        # Initial weight synchronization
        self._shared_pi_state = {k: v.detach().clone() for k, v in self.pi_p.state_dict().items()}
        self._shared_q_state = {k: v.detach().clone() for k, v in self.critic_v.state_dict().items()}
        self.pi_a.load_state_dict(self._shared_pi_state)
        self.pi_v.load_state_dict(self._shared_pi_state)
        self.critic_p.load_state_dict(self._shared_q_state)

        self._weights_lock = threading.Lock()
        self._pi_version = 0
        self._q_version = 0
        self._actor_pi_version = 0
        self._v_pi_version = 0
        self._p_q_version = 0

        self._counter_lock = threading.Lock()
        self._actor_rollouts = 0
        self._v_updates = 0
        self._p_updates = 0
        self._warmup_ready = threading.Event()
        self._stop_event = threading.Event()
        self._gpu_lock = threading.Lock()

        self._latest_q_loss = 0.0
        self._latest_p_loss = 0.0
        self._error: Optional[BaseException] = None
        self._error_tb: str = ""

        # Mixed exploration sigmas across all parallel drones
        if self.total_agents > 1:
            idx = np.arange(self.total_agents, dtype=np.float32)
            sigmas = cfg.sigma_min + (idx / (self.total_agents - 1)) * (cfg.sigma_max - cfg.sigma_min)
        else:
            sigmas = np.array([cfg.sigma_min], dtype=np.float32)
        self._sigmas = sigmas[:, None]

    def _make_actor(self) -> DeterministicActor:
        return DeterministicActor(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden_units=self.cfg.hidden_units,
            num_layers=self.cfg.num_layers,
        ).to(self.device)

    def _make_critic(self) -> torch.nn.Module:
        if self.cfg.distributional:
            return DistributionalDoubleQCritic(
                obs_dim=self.obs_dim,
                act_dim=self.act_dim,
                hidden_units=self.cfg.hidden_units,
                num_layers=self.cfg.num_layers,
                num_atoms=self.cfg.num_atoms,
                v_min=self.cfg.v_min,
                v_max=self.cfg.v_max,
            ).to(self.device)
        return DoubleQCritic(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden_units=self.cfg.hidden_units,
            num_layers=self.cfg.num_layers,
        ).to(self.device)

    def _record_error(self, exc: BaseException) -> None:
        if self._error is None:
            self._error = exc
            self._error_tb = traceback.format_exc()
        self._stop_event.set()
        self._warmup_ready.set()

    def _v_learner_loop(self) -> None:
        try:
            self._warmup_ready.wait()
            while not self._stop_event.is_set():
                with self._counter_lock:
                    v_u = self._v_updates
                    a_r = self._actor_rollouts

                if v_u * self.cfg.beta_av > max(0, a_r - self.cfg.warmup_steps) + 4:
                    time.sleep(0.0005)
                    continue

                if self.v_buffer.size < self.cfg.batch_size:
                    time.sleep(0.001)
                    continue

                with self._gpu_lock:
                    with self._weights_lock:
                        if self._pi_version != self._v_pi_version:
                            self.pi_v.load_state_dict(self._shared_pi_state)
                            self._v_pi_version = self._pi_version

                    obs, actions, rewards, next_obs, dones, gamma_pows = self.v_buffer.sample(self.cfg.batch_size)
                    norm_obs = self.rms.normalize(obs)
                    norm_next_obs = self.rms.normalize(next_obs)
                    scaled_rewards = rewards * self.cfg.reward_scale

                    if self.cfg.distributional:
                        with torch.no_grad():
                            next_actions = self.pi_v(norm_next_obs)
                            noise = (torch.randn_like(next_actions) * 0.1).clamp(-0.25, 0.25)
                            next_actions = (next_actions + noise).clamp(-1.0, 1.0)
                            l1_t, l2_t = self.critic_v_target.logits(norm_next_obs, next_actions)
                            p1_t = torch.softmax(l1_t, dim=-1)
                            p2_t = torch.softmax(l2_t, dim=-1)
                            v1_t = (p1_t * self.critic_v_target.atoms).sum(dim=-1, keepdim=True)
                            v2_t = (p2_t * self.critic_v_target.atoms).sum(dim=-1, keepdim=True)
                            min_probs = torch.where(v1_t < v2_t, p1_t, p2_t)
                            target_dist = self.critic_v_target.project_distribution(
                                min_probs, scaled_rewards, dones, gamma_pows
                            )

                        l1, l2 = self.critic_v.logits(norm_obs, actions)
                        loss_q1 = -(target_dist * F.log_softmax(l1, dim=-1)).sum(dim=-1).mean()
                        loss_q2 = -(target_dist * F.log_softmax(l2, dim=-1)).sum(dim=-1).mean()
                        q_loss = loss_q1 + loss_q2
                    else:
                        with torch.no_grad():
                            next_actions = self.pi_v(norm_next_obs)
                            noise = (torch.randn_like(next_actions) * 0.1).clamp(-0.25, 0.25)
                            next_actions = (next_actions + noise).clamp(-1.0, 1.0)
                            q1_t, q2_t = self.critic_v_target(norm_next_obs, next_actions)
                            q_next = torch.min(q1_t, q2_t)
                            target_q = scaled_rewards + (1.0 - dones) * gamma_pows * q_next

                        q1, q2 = self.critic_v(norm_obs, actions)
                        q_loss = F.smooth_l1_loss(q1, target_q) + F.smooth_l1_loss(q2, target_q)

                    if not torch.isfinite(q_loss):
                        raise FloatingPointError("Non-finite Q loss detected in V-learner.")

                    self.v_optimizer.zero_grad(set_to_none=True)
                    q_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.critic_v.parameters(), self.cfg.grad_clip)
                    self.v_optimizer.step()

                    with torch.no_grad():
                        for p, p_targ in zip(self.critic_v.parameters(), self.critic_v_target.parameters()):
                            p_targ.data.mul_(1.0 - self.cfg.tau).add_(p.data, alpha=self.cfg.tau)

                    self._latest_q_loss = float(q_loss.item())

                    if (v_u + 1) % self.cfg.sync_interval == 0:
                        snapshot = {k: v.detach().clone() for k, v in self.critic_v.state_dict().items()}
                        with self._weights_lock:
                            self._shared_q_state = snapshot
                            self._q_version += 1

                with self._counter_lock:
                    self._v_updates += 1
        except BaseException as exc:
            self._record_error(exc)

    def _p_learner_loop(self) -> None:
        try:
            self._warmup_ready.wait()
            while not self._stop_event.is_set():
                with self._counter_lock:
                    p_u = self._p_updates
                    v_u = self._v_updates

                if v_u == 0 or p_u >= v_u * self.cfg.beta_pv:
                    time.sleep(0.0005)
                    continue

                if self.p_buffer.size < self.cfg.batch_size:
                    time.sleep(0.001)
                    continue

                with self._gpu_lock:
                    with self._weights_lock:
                        if self._q_version != self._p_q_version:
                            self.critic_p.load_state_dict(self._shared_q_state)
                            self._p_q_version = self._q_version

                    states = self.p_buffer.sample(self.cfg.batch_size)
                    norm_states = self.rms.normalize(states)

                    for param in self.critic_p.parameters():
                        param.requires_grad_(False)

                    pred_actions = self.pi_p(norm_states)
                    q1, q2 = self.critic_p(norm_states, pred_actions)
                    p_loss = -torch.min(q1, q2).mean()

                    if not torch.isfinite(p_loss):
                        raise FloatingPointError("Non-finite policy loss detected in P-learner.")

                    self.p_optimizer.zero_grad(set_to_none=True)
                    p_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.pi_p.parameters(), self.cfg.grad_clip)
                    self.p_optimizer.step()

                    for param in self.critic_p.parameters():
                        param.requires_grad_(True)

                    self._latest_p_loss = float(p_loss.item())

                    if (p_u + 1) % self.cfg.sync_interval == 0:
                        snapshot = {k: v.detach().clone() for k, v in self.pi_p.state_dict().items()}
                        with self._weights_lock:
                            self._shared_pi_state = snapshot
                            self._pi_version += 1

                with self._counter_lock:
                    self._p_updates += 1
        except BaseException as exc:
            self._record_error(exc)

    def _save_model_artifacts(self, tag: str) -> Path:
        with self._weights_lock:
            actor_state = {k: v.detach().clone() for k, v in self._shared_pi_state.items()}
        export_actor = self._make_actor()
        export_actor.load_state_dict(actor_state)
        obs_mean, obs_std = self.rms.get_stats()

        ckpt_path = self.results_dir / f"checkpoint_{tag}.pt"
        torch.save(
            {
                "actor": actor_state,
                "obs_mean": obs_mean.cpu(),
                "obs_std": obs_std.cpu(),
                "config": asdict(self.cfg),
            },
            ckpt_path,
        )

        onnx_name = "Drone_PQL_best.onnx" if tag == "best" else ("Drone_PQL.onnx" if tag == "final" else f"Drone_PQL_{tag}.onnx")
        onnx_path = export_actor_to_onnx(
            export_actor, obs_mean, obs_std, self.results_dir / onnx_name, obs_dim=self.obs_dim
        )
        return onnx_path

    def train(self) -> dict[str, float]:
        """Run concurrent Actor, V-learner, and P-learner until max_steps is reached."""
        writer = SummaryWriter(log_dir=str(self.results_dir / "tb"))
        logs_csv_path = self.results_dir / "pql_logs.csv"
        summary_csv_path = self.results_dir / "pql_summary.csv"

        v_thread = threading.Thread(target=self._v_learner_loop, name="PQL-V-Learner", daemon=True)
        p_thread = threading.Thread(target=self._p_learner_loop, name="PQL-P-Learner", daemon=True)
        v_thread.start()
        p_thread.start()

        total_steps = 0
        next_summary = self.cfg.summary_freq
        recent_returns: list[float] = []
        recent_lengths: list[int] = []
        best_mean_return = -float("inf")
        start_time = time.perf_counter()

        try:
            with open(logs_csv_path, "w", newline="", encoding="utf-8") as csv_file:
                csv_writer = csv.writer(csv_file)
                csv_writer.writerow(
                    [
                        "steps",
                        "elapsed_sec",
                        "fps",
                        "episodes",
                        "mean_reward",
                        "mean_ep_len",
                        "q_loss",
                        "p_loss",
                        "actor_rollouts",
                        "v_updates",
                        "p_updates",
                        "buffer_size",
                    ]
                )

                while total_steps < self.cfg.max_steps and not self._stop_event.is_set():
                    obs_np = self.vec_env.curr_obs
                    with self._gpu_lock:
                        with self._weights_lock:
                            if self._pi_version != self._actor_pi_version:
                                self.pi_a.load_state_dict(self._shared_pi_state)
                                self._actor_pi_version = self._pi_version

                        self.rms.update(obs_np)
                        with torch.no_grad():
                            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
                            norm_obs = self.rms.normalize(obs_t)
                            det_actions = self.pi_a(norm_obs).cpu().numpy()

                    noise = np.random.normal(0.0, self._sigmas, size=det_actions.shape).astype(np.float32)
                    actions = np.clip(det_actions + noise, -1.0, 1.0).astype(np.float32)

                    prev_obs, next_obs, rewards, dones, reset_flags, completed = self.vec_env.step(actions)
                    total_steps += self.total_agents

                    for ep_ret, ep_len in completed:
                        recent_returns.append(ep_ret)
                        recent_lengths.append(ep_len)

                    n_step_batch = self.n_step_buffer.add_step(
                        prev_obs, actions, rewards, next_obs, dones, reset_flags
                    )
                    with self._gpu_lock:
                        if n_step_batch is not None:
                            self.v_buffer.add_batch(*n_step_batch)
                        self.p_buffer.add_batch(prev_obs)

                    with self._counter_lock:
                        self._actor_rollouts += 1
                        rollouts = self._actor_rollouts
                        v_u = self._v_updates
                        p_u = self._p_updates

                    if rollouts >= self.cfg.warmup_steps and not self._warmup_ready.is_set():
                        self._warmup_ready.set()

                    # Ratio control beta_a:v to avoid saturating single GPU
                    while (
                        self._warmup_ready.is_set()
                        and not self._stop_event.is_set()
                        and (rollouts - self.cfg.warmup_steps) > (self._v_updates + 4) * self.cfg.beta_av
                    ):
                        time.sleep(0.001)

                    if total_steps >= next_summary:
                        elapsed = time.perf_counter() - start_time
                        fps = total_steps / max(elapsed, 1e-6)
                        mean_r = float(np.mean(recent_returns)) if recent_returns else 0.0
                        mean_l = float(np.mean(recent_lengths)) if recent_lengths else 0.0
                        ep_count = len(recent_returns)

                        writer.add_scalar("Environment/Cumulative Reward", mean_r, total_steps)
                        writer.add_scalar("Environment/Episode Length", mean_l, total_steps)
                        writer.add_scalar("Losses/Value Loss", self._latest_q_loss, total_steps)
                        writer.add_scalar("Losses/Policy Loss", self._latest_p_loss, total_steps)
                        writer.add_scalar("System/Agent Steps Per Second", fps, total_steps)
                        writer.add_scalar("System/V_Updates", v_u, total_steps)
                        writer.add_scalar("System/P_Updates", p_u, total_steps)

                        csv_writer.writerow(
                            [
                                total_steps,
                                round(elapsed, 2),
                                round(fps, 1),
                                ep_count,
                                round(mean_r, 4),
                                round(mean_l, 2),
                                round(self._latest_q_loss, 6),
                                round(self._latest_p_loss, 6),
                                rollouts,
                                v_u,
                                p_u,
                                self.v_buffer.size,
                            ]
                        )
                        csv_file.flush()

                        print(
                            f"[PQL] Step {total_steps:>7d}/{self.cfg.max_steps} | "
                            f"MeanR: {mean_r:+7.3f} | EpLen: {mean_l:6.1f} | "
                            f"FPS: {fps:7.1f} | V/P: {v_u}/{p_u} | "
                            f"QLoss: {self._latest_q_loss:.4f} | PLoss: {self._latest_p_loss:.4f}"
                        )

                        if ep_count > 0 and mean_r > best_mean_return:
                            best_mean_return = mean_r
                            self._save_model_artifacts("best")

                        recent_returns.clear()
                        recent_lengths.clear()
                        next_summary += self.cfg.summary_freq

            if self._error is not None:
                raise RuntimeError(f"Worker learner thread failed:\n{self._error_tb}") from self._error

            self._stop_event.set()
            v_thread.join(timeout=5.0)
            p_thread.join(timeout=5.0)
            torch.cuda.synchronize(self.device)

            final_onnx = self._save_model_artifacts("final")
            best_onnx = self.results_dir / "Drone_PQL_best.onnx"
            selected_onnx = best_onnx if best_onnx.exists() and best_mean_return > float(mean_r if "mean_r" in locals() else -float("inf")) else final_onnx
            if self.cfg.export_to_assets:
                assets_onnx = Path("Assets") / "Drone_PQL.onnx"
                shutil.copy2(selected_onnx, assets_onnx)
                print(f"[PQL] Exported ONNX ({selected_onnx.name}) to {assets_onnx}")

            total_elapsed = time.perf_counter() - start_time
            with self._counter_lock:
                final_v = self._v_updates
                final_p = self._p_updates
                final_a = self._actor_rollouts

            summary = {
                "steps": float(total_steps),
                "elapsed_sec": total_elapsed,
                "fps": total_steps / max(total_elapsed, 1e-6),
                "best_mean_return": best_mean_return,
                "v_updates": float(final_v),
                "p_updates": float(final_p),
                "actor_rollouts": float(final_a),
            }

            with open(summary_csv_path, "w", newline="", encoding="utf-8") as sf:
                sw = csv.writer(sf)
                sw.writerow(list(summary.keys()))
                sw.writerow([round(v, 4) for v in summary.values()])

            print(
                f"[PQL] Finished {total_steps} steps in {total_elapsed:.2f}s "
                f"({summary['fps']:.1f} agent-steps/s) | Best MeanR: {best_mean_return:+.3f} | "
                f"ONNX: {final_onnx}"
            )
            return summary
        finally:
            self._stop_event.set()
            self._warmup_ready.set()
            v_thread.join(timeout=3.0)
            p_thread.join(timeout=3.0)
            writer.close()
            self.vec_env.close()
