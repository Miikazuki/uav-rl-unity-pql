"""Neural networks, online observation normalizer, and Unity ONNX exporter for PQL."""

from pathlib import Path
import threading
import numpy as np
import onnx
import torch
import torch.nn as nn


def build_mlp(in_dim: int, out_dim: int, hidden_units: int, num_layers: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    curr_dim = in_dim
    for _ in range(num_layers):
        layers.append(nn.Linear(curr_dim, hidden_units))
        layers.append(nn.ReLU())
        curr_dim = hidden_units
    layers.append(nn.Linear(curr_dim, out_dim))
    return nn.Sequential(*layers)


class RunningMeanStd:
    """Thread-safe running observation mean and variance using Chan's parallel update."""

    def __init__(self, shape: int, device: torch.device, eps: float = 1e-4, clip_val: float = 5.0) -> None:
        self.shape = shape
        self.device = device
        self.eps = eps
        self.clip_val = clip_val
        self._lock = threading.Lock()

        self.mean = torch.zeros(shape, dtype=torch.float32, device=device)
        self.var = torch.ones(shape, dtype=torch.float32, device=device)
        self.count = 1e-4

    def update(self, batch_np: np.ndarray) -> None:
        if batch_np.shape[0] == 0:
            return
        batch_t = torch.as_tensor(batch_np, dtype=torch.float32, device=self.device)
        batch_mean = batch_t.mean(dim=0)
        batch_var = batch_t.var(dim=0, unbiased=False)
        batch_count = float(batch_t.shape[0])

        with self._lock:
            delta = batch_mean - self.mean
            tot_count = self.count + batch_count
            new_mean = self.mean + delta * (batch_count / tot_count)
            m_a = self.var * self.count
            m_b = batch_var * batch_count
            m2 = m_a + m_b + (delta * delta) * (self.count * batch_count / tot_count)
            self.mean = new_mean
            self.var = torch.clamp(m2 / tot_count, min=1e-6)
            self.count = tot_count

    def get_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        with self._lock:
            mean = self.mean.clone()
            std = torch.sqrt(self.var + self.eps)
        return mean, std

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean, std = self.get_stats()
        return torch.clamp((x - mean) / std, -self.clip_val, self.clip_val)


class DeterministicActor(nn.Module):
    """Deterministic policy network outputting continuous actions in [-1, 1]."""

    def __init__(
        self, obs_dim: int = 22, act_dim: int = 4, hidden_units: int = 256, num_layers: int = 3
    ) -> None:
        super().__init__()
        self.net = build_mlp(obs_dim, act_dim, hidden_units, num_layers)
        last_linear = self.net[-1]
        if isinstance(last_linear, nn.Linear):
            nn.init.uniform_(last_linear.weight, -3e-3, 3e-3)
            nn.init.uniform_(last_linear.bias, -3e-3, 3e-3)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


class DoubleQCritic(nn.Module):
    """Twin Q-networks Q1(s, a) and Q2(s, a) for continuous control."""

    def __init__(
        self, obs_dim: int = 22, act_dim: int = 4, hidden_units: int = 256, num_layers: int = 3
    ) -> None:
        super().__init__()
        self.q1 = build_mlp(obs_dim + act_dim, 1, hidden_units, num_layers)
        self.q2 = build_mlp(obs_dim + act_dim, 1, hidden_units, num_layers)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([obs, actions], dim=-1)
        return self.q1(sa), self.q2(sa)


class DistributionalDoubleQCritic(nn.Module):
    """Twin categorical C51 Q-networks for PQL-D."""

    def __init__(
        self,
        obs_dim: int = 22,
        act_dim: int = 4,
        hidden_units: int = 256,
        num_layers: int = 3,
        num_atoms: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.num_atoms = num_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.delta_z = (v_max - v_min) / (num_atoms - 1)
        self.register_buffer("atoms", torch.linspace(v_min, v_max, num_atoms))

        self.q1 = build_mlp(obs_dim + act_dim, num_atoms, hidden_units, num_layers)
        self.q2 = build_mlp(obs_dim + act_dim, num_atoms, hidden_units, num_layers)

    def logits(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([obs, actions], dim=-1)
        return self.q1(sa), self.q2(sa)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        l1, l2 = self.logits(obs, actions)
        p1 = torch.softmax(l1, dim=-1)
        p2 = torch.softmax(l2, dim=-1)
        v1 = (p1 * self.atoms).sum(dim=-1, keepdim=True)
        v2 = (p2 * self.atoms).sum(dim=-1, keepdim=True)
        return v1, v2

    def project_distribution(
        self, next_probs: torch.Tensor, rewards: torch.Tensor, dones: torch.Tensor, gamma_pow: torch.Tensor
    ) -> torch.Tensor:
        """Compute categorical Bellman projection onto fixed atom support."""
        tz = rewards + (1.0 - dones) * gamma_pow * self.atoms.unsqueeze(0)
        tz = torch.clamp(tz, self.v_min, self.v_max)
        b = (tz - self.v_min) / self.delta_z
        lower = b.floor().long()
        upper = b.ceil().long()

        # Handle exact grid hits where lower == upper
        eq_mask = (upper > 0) & (lower == upper)
        lower = torch.where(eq_mask, lower - 1, lower)
        eq_zero = (lower == 0) & (upper == 0)
        upper = torch.where(eq_zero, upper + 1, upper)

        proj = torch.zeros_like(next_probs)
        offset = torch.arange(next_probs.shape[0], device=next_probs.device).unsqueeze(1) * self.num_atoms

        proj.view(-1).index_add_(0, (lower + offset).view(-1), (next_probs * (upper.float() - b)).view(-1))
        proj.view(-1).index_add_(0, (upper + offset).view(-1), (next_probs * (b - lower.float())).view(-1))
        return proj


class UnityMlAgentsOnnxWrapper(nn.Module):
    """Wraps a DeterministicActor with baked-in normalization and ML-Agents metadata outputs."""

    def __init__(self, actor: DeterministicActor, obs_mean: torch.Tensor, obs_std: torch.Tensor) -> None:
        super().__init__()
        self.actor = actor
        self.register_buffer("obs_mean", obs_mean.clone().detach())
        self.register_buffer("obs_std", obs_std.clone().detach())
        self.register_buffer("version_number", torch.tensor([3.0], dtype=torch.float32))
        self.register_buffer("memory_size", torch.tensor([0.0], dtype=torch.float32))
        act_dim = float(actor.net[-1].out_features)
        self.register_buffer("continuous_action_output_shape", torch.tensor([act_dim], dtype=torch.float32))

    def forward(
        self, obs_0: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        norm_obs = torch.clamp((obs_0 - self.obs_mean) / self.obs_std, -5.0, 5.0)
        actions = self.actor(norm_obs)
        return (
            self.version_number,
            self.memory_size,
            actions,
            self.continuous_action_output_shape,
            actions,
        )


def export_actor_to_onnx(
    actor: DeterministicActor,
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    output_path: str | Path,
    obs_dim: int = 22,
) -> Path:
    """Export DeterministicActor to ONNX matching Unity ML-Agents / InferenceEngine signature."""
    if not torch.isfinite(obs_mean).all() or not torch.isfinite(obs_std).all():
        raise ValueError("Cannot export ONNX: observation normalizer statistics contain NaN or Inf.")
    for name, param in actor.named_parameters():
        if not torch.isfinite(param).all():
            raise ValueError(f"Cannot export ONNX: actor parameter '{name}' contains NaN or Inf.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_actor = DeterministicActor(
        obs_dim=obs_dim,
        act_dim=actor.net[-1].out_features,
        hidden_units=actor.net[0].out_features,
        num_layers=sum(1 for m in actor.net if isinstance(m, nn.Linear)) - 1,
    )
    cpu_actor.load_state_dict({k: v.detach().cpu() for k, v in actor.state_dict().items()})
    cpu_actor.eval()

    wrapper = UnityMlAgentsOnnxWrapper(cpu_actor, obs_mean.detach().cpu(), obs_std.detach().cpu())
    wrapper.eval()

    dummy_obs = torch.zeros((1, obs_dim), dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy_obs,
        str(out_path),
        export_params=True,
        opset_version=9,
        do_constant_folding=True,
        input_names=["obs_0"],
        output_names=[
            "version_number",
            "memory_size",
            "continuous_actions",
            "continuous_action_output_shape",
            "deterministic_continuous_actions",
        ],
        dynamic_axes={
            "obs_0": {0: "batch"},
            "continuous_actions": {0: "batch"},
            "deterministic_continuous_actions": {0: "batch"},
        },
    )

    model = onnx.load(str(out_path))
    onnx.checker.check_model(model)
    return out_path
