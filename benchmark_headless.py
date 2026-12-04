"""Benchmark throughput across multiple headless Unity ML-Agents instances."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np

from mlagents_envs.base_env import ActionTuple
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark headless Unity UAV throughput.")
    parser.add_argument("--env", default="Builds/DroneHeadless/DroneHeadless.exe", help="Path to headless Unity executable.")
    parser.add_argument("--num-envs", type=int, default=4, help="Number of parallel Unity processes.")
    parser.add_argument("--steps", type=int, default=200, help="Environment steps per Unity process.")
    parser.add_argument("--time-scale", type=float, default=20.0, help="Unity simulation time scale.")
    parser.add_argument("--base-port", type=int, default=5020, help="Base TCP port for worker_id=0.")
    parser.add_argument("--no-guidance", action="store_true", help="Disable aerodynamic guidance via environment parameter.")
    return parser.parse_args()


def launch_env(
    worker_id: int,
    args: argparse.Namespace,
    envs_lock: object,
    launched_envs: list[UnityEnvironment],
) -> tuple[UnityEnvironment, str, int, int, int]:
    engine_channel = EngineConfigurationChannel()
    env_params_channel = EnvironmentParametersChannel()
    if args.no_guidance:
        env_params_channel.set_float_parameter("enable_guidance", 0.0)

    env = UnityEnvironment(
        file_name=args.env,
        worker_id=worker_id,
        base_port=args.base_port,
        no_graphics=True,
        side_channels=[engine_channel, env_params_channel],
        additional_args=["-batchmode", "-nographics"],
    )
    with envs_lock:
        launched_envs.append(env)
    engine_channel.set_configuration_parameters(
        width=64,
        height=64,
        quality_level=0,
        time_scale=args.time_scale,
    )
    env.reset()

    behavior_names = list(env.behavior_specs.keys())
    if not behavior_names:
        env.close()
        raise RuntimeError(f"Worker {worker_id}: no behavior specs found.")

    behavior_name = behavior_names[0]
    spec = env.behavior_specs[behavior_name]
    obs_dim = spec.observation_specs[0].shape[0]
    act_dim = spec.action_spec.continuous_size
    decision_steps, _ = env.get_steps(behavior_name)
    num_agents = len(decision_steps)
    return env, behavior_name, num_agents, obs_dim, act_dim


def step_worker(env: UnityEnvironment, behavior_name: str, act_dim: int, steps: int, seed: int) -> int:
    rng = np.random.default_rng(seed)
    agent_steps = 0
    for _ in range(steps):
        decision_steps, _ = env.get_steps(behavior_name)
        n_agents = len(decision_steps)
        if n_agents > 0:
            actions = rng.uniform(-1.0, 1.0, size=(n_agents, act_dim)).astype(np.float32)
            env.set_actions(behavior_name, ActionTuple(continuous=actions))
            agent_steps += n_agents
        env.step()
    return agent_steps


def main() -> None:
    import threading

    args = parse_args()
    envs: list[UnityEnvironment] = []
    envs_lock = threading.Lock()
    try:
        print(f"Launching {args.num_envs} headless Unity instance(s) from '{args.env}'...")
        with ThreadPoolExecutor(max_workers=args.num_envs) as pool:
            launched = list(
                pool.map(lambda wid: launch_env(wid, args, envs_lock, envs), range(args.num_envs))
            )

        behavior_name = launched[0][1]
        agents_per_env = launched[0][2]
        obs_dim = launched[0][3]
        act_dim = launched[0][4]
        total_agents = sum(item[2] for item in launched)

        print(f"Behavior: {behavior_name} | Agents/env: {agents_per_env} | Obs shape: ({agents_per_env}, {obs_dim}) | Action shape: ({agents_per_env}, {act_dim})")
        print(f"Total parallel drones: {total_agents} | time_scale={args.time_scale} | no_guidance={args.no_guidance}")

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.num_envs) as pool:
            futures = [
                pool.submit(step_worker, env, bname, adim, args.steps, 1000 + wid)
                for wid, (env, bname, _, _, adim) in enumerate(launched)
            ]
            total_agent_steps = sum(f.result() for f in futures)
        elapsed = time.perf_counter() - t0

        throughput = total_agent_steps / elapsed if elapsed > 0 else 0.0
        speedup = throughput / 23.85
        print(f"Completed {total_agent_steps} agent-steps in {elapsed:.2f}s -> {throughput:.1f} agent-steps/s ({speedup:.1f}x vs 23.85 Editor baseline)")
    finally:
        for env in envs:
            try:
                env.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
