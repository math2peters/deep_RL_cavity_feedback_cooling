"""Rerun the shot-noise test actors on their shared test episodes.

Each final actor in data/source_data_reward_noise/actors.npz runs at 12.5 MHz, 800 uK on episodes
6000000-6000999 with its own observation channel. Per episode it records survival of the full
sequence and the energy of survivors at 546 us and averaged over the final 20 steps.
Writes outputs/reward_noise/reward_noise.npz; pass it to scripts/reproduce_reward_noise.py --data.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.evaluation.reward_noise import ARMS, SCENARIO, SEEDS
from src.rl_env.noise_covariance import MODEL_VERSION

DATA = ROOT/"data/source_data_reward_noise"
EPISODES = np.arange(6_000_000, 6_001_000)


def evaluate(task):
    name, actors, episodes = task
    import torch
    torch.set_num_threads(1)
    from scripts.evaluate_fig4 import run_episode
    from src.evaluation.fig4 import SCENARIOS, STEP20, FrozenActor
    from src.evaluation.reward_noise import RewardNoiseEnv
    actor = FrozenActor(name, actors)
    env = RewardNoiseEnv(observation_mode=ARMS[name.rsplit("_", 1)[0]][1], **SCENARIOS[SCENARIO])
    rows = []
    try:
        for seed in episodes:
            _, retained, energies = run_episode(env, actor, seed)
            energies = energies if retained else np.full_like(energies, np.nan)
            rows.append((retained, energies[STEP20], energies[-20:].mean()))
    finally:
        env.close()
    columns = list(zip(*rows))
    return name, {"survived": np.array(columns[0]), "energy_546us_uK": np.array(columns[1]),
                  "late_energy_uK": np.array(columns[2])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--actors", type=Path, default=DATA/"actors.npz")
    parser.add_argument("--episodes", type=int, default=len(EPISODES))
    parser.add_argument("--output", type=Path, default=ROOT/"outputs/reward_noise/reward_noise.npz")
    args = parser.parse_args()
    names = [f"{arm}_{seed}" for arm in ARMS for seed in SEEDS]
    episodes = np.arange(EPISODES[0], EPISODES[0] + args.episodes)
    data = {"episode_seeds": episodes, "noise_model": np.array(MODEL_VERSION)}
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        for name, record in pool.map(evaluate, [(name, args.actors, episodes) for name in names]):
            data.update({f"{name}/{key}": value for key, value in record.items()})
            print(name, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)
