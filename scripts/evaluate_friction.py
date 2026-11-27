"""Trap-center crossings of the Fig. 4 controllers for the friction curves of Fig. 4(c).

The speed at the trap center sets the axial energy of an atom, so the initial temperature only decides which
speeds are sampled. The controllers tuned at each Fig. 4 detuning run the same seeded episodes at each initial
axial temperature of a ladder (the radial temperature keeps its nominal value), split equally among their
training or filter seeds; the particle filter's prior is set to each run's temperature. Runs stop after
--steps control steps, and the crossing pairs of src/evaluation/friction.py after feedback starts are kept.
All pairs are bundled into <output-dir>/friction_crossings.npz, as in data/source_data_fig4.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.evaluation.fig4 import LEARNED, SCENARIOS, load_controller, selected_policies
from src.evaluation.friction import crossing_pairs

FAMILIES = ("mlp", "mlp_large", "affine", "differentiator", "kalman", "particle")   # the controllers of Fig. 4
SEED_BASE = 7_000_000   # the k-th temperature uses seeds from SEED_BASE + 100000 k


def run_episode(env, controller, seed, steps):
    observation, _ = env.reset(seed=int(seed))
    if hasattr(controller, "reset"):
        controller.reset()
    for taken in range(1, steps+1):
        action, _ = controller.predict(observation, deterministic=True)
        observation, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    per_step = int(env.steps_per_us*env.t_step*1e6)-1        # substeps recorded per control step
    z = env.atom.position_history[:taken*per_step, 2]-env.top_trap_offset_z
    v = env.atom.velocity_history[:taken*per_step, 2]
    times = np.arange(1, len(z)+1)*env.t_step/per_step
    return crossing_pairs(times, z, v, t_start=env.frame_stack_number*env.t_step)


def run_task(task):
    policy, temperature, seeds, steps, directory = task
    out = directory/f"{policy['id']}_T{int(round(temperature*1e6))}.npz"
    import torch
    torch.set_num_threads(1)
    from src.evaluation.benchmark_controllers import BenchmarkEnv
    from src.rl_env.environment import kB, m
    started = time.perf_counter()
    controller = load_controller(policy)
    if policy["family"] == "particle":   # prior at this run's axial temperature
        controller.cal.velocity_std[2] = np.sqrt(kB*temperature/m)
        controller.cal.position_std[2] = controller.cal.velocity_std[2]/controller.cal.omega
    env = BenchmarkEnv(**{**SCENARIOS[policy["scenario"]], "temperature_input": temperature})
    try:
        pairs = [run_episode(env, controller, seed, steps) for seed in seeds]
    finally:
        env.close()
    np.savez_compressed(out, pair_episode=np.concatenate([np.full(len(p), i) for i, p in enumerate(pairs)]).astype(np.int32),
                        pair_velocity=np.concatenate([p[:, 0] for p in pairs]).astype(np.float32),
                        pair_force=np.concatenate([p[:, 1] for p in pairs]).astype(np.float32),
                        noise_model=np.array(env.noise_model))
    return f"{out.name}: {len(seeds)} episodes, {sum(len(p) for p in pairs)} pairs, {time.perf_counter()-started:.0f} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperatures-uk", nargs="+", type=float, default=[500, 900, 1300, 1700])
    parser.add_argument("--episodes", type=int, default=2000, help="Per controller and temperature, split among its seeds")
    parser.add_argument("--steps", type=int, default=45, help="Control steps per run, including the frame-stack warm-up")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/friction_evaluations")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for scenario in SCENARIOS:
        policies = selected_policies(None, scenario, FAMILIES)
        for family in FAMILIES:
            group = [p for p in policies if p["family"] == family]
            share = args.episodes//len(group)
            for k, temperature in enumerate(args.temperatures_uk):
                start = SEED_BASE + 100_000*k
                tasks += [(p, temperature*1e-6, list(range(start + i*share, start + (i+1)*share)), args.steps, args.output_dir)
                          for i, p in enumerate(group)]
    tasks.sort(key=lambda t: t[0]["family"] != "particle")   # start the slowest first
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        for result in pool.map(run_task, tasks):
            print(result, flush=True)
    bundle, models = {}, set()
    for task in tasks:
        path = args.output_dir/f"{task[0]['id']}_T{int(round(task[1]*1e6))}.npz"
        with np.load(path, allow_pickle=False) as d:
            bundle.update({f"{path.stem}/{key}": d[f"pair_{key}"] for key in ("velocity", "force", "episode")})
            models.add(str(d["noise_model"]))
    if len(models) != 1:
        raise ValueError("Cannot combine crossings from different noise models")
    np.savez_compressed(args.output_dir/"friction_crossings.npz", noise_model=np.array(models.pop()), **bundle)
    print(f"Saved {args.output_dir/'friction_crossings.npz'}")


if __name__ == "__main__":
    main()
