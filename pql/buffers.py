"""N-step trajectory buffer and GPU-resident replay buffers for PQL."""

from collections import deque
import threading
import numpy as np
import torch


class NStepBuffer:
    """Computes n-step transitions per parallel agent with immediate flush on episode end."""

    def __init__(self, num_envs: int, n_step: int = 3, gamma: float = 0.99) -> None:
        self.num_envs = num_envs
        self.n_step = n_step
        self.gamma = gamma
        self._queues: list[deque[tuple[np.ndarray, np.ndarray, float, np.ndarray, float]]] = [
            deque() for _ in range(num_envs)
        ]

    def _emit_from_queue(
        self, q: deque[tuple[np.ndarray, np.ndarray, float, np.ndarray, float]]
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, float, float]:
        s0, a0, _, _, _ = q[0]
        discounted_return = 0.0
        for idx, (_, _, r_k, _, _) in enumerate(q):
            discounted_return += (self.gamma ** idx) * r_k
        _, _, _, s_last, done_last = q[-1]
        gamma_pow = self.gamma ** len(q)
        q.popleft()
        return s0, a0, discounted_return, s_last, done_last, gamma_pow

    def add_step(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray,
        reset_flags: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Append one vectorized step and return any completed n-step transitions."""
        out_s: list[np.ndarray] = []
        out_a: list[np.ndarray] = []
        out_r: list[float] = []
        out_ns: list[np.ndarray] = []
        out_d: list[float] = []
        out_g: list[float] = []

        for i in range(self.num_envs):
            q = self._queues[i]
            q.append((obs[i], actions[i], float(rewards[i]), next_obs[i], float(dones[i])))

            if reset_flags[i]:
                while q:
                    s0, a0, ret, sn, dn, gp = self._emit_from_queue(q)
                    out_s.append(s0)
                    out_a.append(a0)
                    out_r.append(ret)
                    out_ns.append(sn)
                    out_d.append(dn)
                    out_g.append(gp)
            elif len(q) >= self.n_step:
                s0, a0, ret, sn, dn, gp = self._emit_from_queue(q)
                out_s.append(s0)
                out_a.append(a0)
                out_r.append(ret)
                out_ns.append(sn)
                out_d.append(dn)
                out_g.append(gp)

        if not out_s:
            return None

        return (
            np.asarray(out_s, dtype=np.float32),
            np.asarray(out_a, dtype=np.float32),
            np.asarray(out_r, dtype=np.float32),
            np.asarray(out_ns, dtype=np.float32),
            np.asarray(out_d, dtype=np.float32),
            np.asarray(out_g, dtype=np.float32),
        )


class GpuTransitionReplayBuffer:
    """Thread-safe GPU-resident replay buffer for the V-learner."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self._lock = threading.Lock()
        self.ptr = 0
        self.size = 0

        self.obs = torch.empty((capacity, obs_dim), dtype=torch.float32, device=device)
        self.actions = torch.empty((capacity, act_dim), dtype=torch.float32, device=device)
        self.rewards = torch.empty((capacity, 1), dtype=torch.float32, device=device)
        self.next_obs = torch.empty((capacity, obs_dim), dtype=torch.float32, device=device)
        self.dones = torch.empty((capacity, 1), dtype=torch.float32, device=device)
        self.gammas = torch.empty((capacity, 1), dtype=torch.float32, device=device)

    def add_batch(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray,
        gammas: np.ndarray,
    ) -> None:
        batch_len = obs.shape[0]
        if batch_len == 0:
            return

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        rew_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(-1)
        nobs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(-1)
        gam_t = torch.as_tensor(gammas, dtype=torch.float32, device=self.device).unsqueeze(-1)

        with self._lock:
            end = self.ptr + batch_len
            if end <= self.capacity:
                sl = slice(self.ptr, end)
                self.obs[sl] = obs_t
                self.actions[sl] = act_t
                self.rewards[sl] = rew_t
                self.next_obs[sl] = nobs_t
                self.dones[sl] = done_t
                self.gammas[sl] = gam_t
            else:
                first = self.capacity - self.ptr
                second = batch_len - first
                self.obs[self.ptr :] = obs_t[:first]
                self.actions[self.ptr :] = act_t[:first]
                self.rewards[self.ptr :] = rew_t[:first]
                self.next_obs[self.ptr :] = nobs_t[:first]
                self.dones[self.ptr :] = done_t[:first]
                self.gammas[self.ptr :] = gam_t[:first]

                self.obs[:second] = obs_t[first:]
                self.actions[:second] = act_t[first:]
                self.rewards[:second] = rew_t[first:]
                self.next_obs[:second] = nobs_t[first:]
                self.dones[:second] = done_t[first:]
                self.gammas[:second] = gam_t[first:]

            self.ptr = (self.ptr + batch_len) % self.capacity
            self.size = min(self.capacity, self.size + batch_len)

    def sample(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._lock:
            current_size = self.size
            if current_size == 0:
                raise RuntimeError("Cannot sample from empty GpuTransitionReplayBuffer.")
            idx = torch.randint(0, current_size, (batch_size,), device=self.device)
            return (
                self.obs[idx],
                self.actions[idx],
                self.rewards[idx],
                self.next_obs[idx],
                self.dones[idx],
                self.gammas[idx],
            )


class GpuStateReplayBuffer:
    """Thread-safe GPU-resident state-only replay buffer for the P-learner."""

    def __init__(self, capacity: int, obs_dim: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self._lock = threading.Lock()
        self.ptr = 0
        self.size = 0
        self.obs = torch.empty((capacity, obs_dim), dtype=torch.float32, device=device)

    def add_batch(self, obs: np.ndarray) -> None:
        batch_len = obs.shape[0]
        if batch_len == 0:
            return
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        with self._lock:
            end = self.ptr + batch_len
            if end <= self.capacity:
                self.obs[self.ptr : end] = obs_t
            else:
                first = self.capacity - self.ptr
                second = batch_len - first
                self.obs[self.ptr :] = obs_t[:first]
                self.obs[:second] = obs_t[first:]
            self.ptr = (self.ptr + batch_len) % self.capacity
            self.size = min(self.capacity, self.size + batch_len)

    def sample(self, batch_size: int) -> torch.Tensor:
        with self._lock:
            current_size = self.size
            if current_size == 0:
                raise RuntimeError("Cannot sample from empty GpuStateReplayBuffer.")
            idx = torch.randint(0, current_size, (batch_size,), device=self.device)
            return self.obs[idx]
