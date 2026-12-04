"""Vectorized multi-process wrapper for headless Unity ML-Agents environments."""

from concurrent.futures import ThreadPoolExecutor
import threading
from typing import Optional
import numpy as np

from mlagents_envs.base_env import ActionTuple
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel


class UnityPqlVecEnv:
    """Runs multiple headless Unity executable instances concurrently."""

    def __init__(
        self,
        env_path: str,
        num_envs: int = 4,
        base_port: int = 5060,
        time_scale: float = 20.0,
        no_guidance: bool = False,
        difficulty: Optional[float] = None,
        seed: int = 42,
    ) -> None:
        self.env_path = env_path
        self.num_envs = num_envs
        self.base_port = base_port
        self.time_scale = time_scale
        self.no_guidance = no_guidance
        self.difficulty = difficulty
        self.seed = seed

        self._envs: list[UnityEnvironment] = []
        self._envs_lock = threading.Lock()
        self._closed = False
        self._pool = ThreadPoolExecutor(max_workers=max(1, num_envs))

        try:
            launched = list(self._pool.map(self._launch_worker, range(num_envs)))
        except Exception:
            self.close()
            raise

        self._workers: list[UnityEnvironment] = [item[0] for item in launched]
        self.behavior_name: str = launched[0][1]
        self.obs_dim: int = launched[0][2]
        self.act_dim: int = launched[0][3]

        self._slot_maps: list[dict[int, int]] = []
        self._pending_decision_ids: list[list[int]] = []
        total_slots = 0

        for worker_idx, env in enumerate(self._workers):
            decision_steps, _ = env.get_steps(self.behavior_name)
            agent_ids = sorted(int(aid) for aid in decision_steps.agent_id)
            slot_map = {aid: total_slots + i for i, aid in enumerate(agent_ids)}
            self._slot_maps.append(slot_map)
            self._pending_decision_ids.append(agent_ids)
            total_slots += len(agent_ids)

        self.total_agents: int = total_slots
        self.curr_obs = np.zeros((self.total_agents, self.obs_dim), dtype=np.float32)
        self._ep_returns = np.zeros(self.total_agents, dtype=np.float32)
        self._ep_lengths = np.zeros(self.total_agents, dtype=np.int32)

        for worker_idx, env in enumerate(self._workers):
            decision_steps, _ = env.get_steps(self.behavior_name)
            slot_map = self._slot_maps[worker_idx]
            for aid in decision_steps.agent_id:
                slot = slot_map[int(aid)]
                self.curr_obs[slot] = decision_steps[aid].obs[0]

    def _launch_worker(self, worker_id: int) -> tuple[UnityEnvironment, str, int, int]:
        engine_channel = EngineConfigurationChannel()
        env_params_channel = EnvironmentParametersChannel()
        if self.no_guidance:
            env_params_channel.set_float_parameter("enable_guidance", 0.0)
        if self.difficulty is not None:
            env_params_channel.set_float_parameter("target_difficulty", float(self.difficulty))

        env = UnityEnvironment(
            file_name=self.env_path,
            worker_id=worker_id,
            base_port=self.base_port,
            seed=self.seed + worker_id,
            no_graphics=True,
            side_channels=[engine_channel, env_params_channel],
            additional_args=["-batchmode", "-nographics"],
        )
        with self._envs_lock:
            self._envs.append(env)

        engine_channel.set_configuration_parameters(
            width=64,
            height=64,
            quality_level=0,
            time_scale=self.time_scale,
        )
        env.reset()

        behavior_names = list(env.behavior_specs.keys())
        if not behavior_names:
            raise RuntimeError(f"Worker {worker_id} reported no behaviors.")

        bname = behavior_names[0]
        spec = env.behavior_specs[bname]
        obs_dim = int(spec.observation_specs[0].shape[0])
        act_dim = int(spec.action_spec.continuous_size)
        return env, bname, obs_dim, act_dim

    def _step_single_worker(
        self, worker_idx: int, all_actions: np.ndarray
    ) -> tuple[int, list[int], object, object]:
        env = self._workers[worker_idx]
        d_ids = self._pending_decision_ids[worker_idx]
        slot_map = self._slot_maps[worker_idx]

        if d_ids:
            slots = [slot_map[aid] for aid in d_ids]
            worker_actions = np.ascontiguousarray(all_actions[slots], dtype=np.float32)
            env.set_actions(self.behavior_name, ActionTuple(continuous=worker_actions))

        env.step()
        new_decision, new_terminal = env.get_steps(self.behavior_name)
        return worker_idx, d_ids, new_decision, new_terminal

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[float, int]]]:
        """Advance all Unity instances concurrently and return transition arrays."""
        prev_obs = self.curr_obs.copy()
        next_obs = self.curr_obs.copy()
        rewards = np.zeros(self.total_agents, dtype=np.float32)
        dones = np.zeros(self.total_agents, dtype=np.float32)
        reset_flags = np.zeros(self.total_agents, dtype=bool)
        completed_episodes: list[tuple[float, int]] = []

        results = list(
            self._pool.map(
                lambda idx: self._step_single_worker(idx, actions),
                range(self.num_envs),
            )
        )

        for worker_idx, acted_ids, new_decision, new_terminal in results:
            slot_map = self._slot_maps[worker_idx]
            next_decision_ids = [int(aid) for aid in new_decision.agent_id]
            self._pending_decision_ids[worker_idx] = next_decision_ids

            for aid in acted_ids:
                slot = slot_map[aid]
                if aid in new_terminal:
                    tstep = new_terminal[aid]
                    next_obs[slot] = tstep.obs[0]
                    r = float(tstep.reward)
                    rewards[slot] = r
                    dones[slot] = 0.0 if tstep.interrupted else 1.0
                    reset_flags[slot] = True

                    self._ep_returns[slot] += r
                    self._ep_lengths[slot] += 1
                    completed_episodes.append((float(self._ep_returns[slot]), int(self._ep_lengths[slot])))
                    self._ep_returns[slot] = 0.0
                    self._ep_lengths[slot] = 0

                    if aid in new_decision:
                        self.curr_obs[slot] = new_decision[aid].obs[0]
                elif aid in new_decision:
                    dstep = new_decision[aid]
                    next_obs[slot] = dstep.obs[0]
                    r = float(dstep.reward)
                    rewards[slot] = r
                    dones[slot] = 0.0
                    reset_flags[slot] = False

                    self._ep_returns[slot] += r
                    self._ep_lengths[slot] += 1
                    self.curr_obs[slot] = dstep.obs[0]

        return prev_obs, next_obs, rewards, dones, reset_flags, completed_episodes

    def close(self) -> None:
        """Close all Unity worker processes idempotently."""
        if self._closed:
            return
        self._closed = True
        with self._envs_lock:
            envs_to_close = list(self._envs)
            self._envs.clear()
        for env in envs_to_close:
            try:
                env.close()
            except Exception:
                pass
        try:
            self._pool.shutdown(wait=False)
        except Exception:
            pass
