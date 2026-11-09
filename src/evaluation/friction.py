"""Friction force per unit mass from trap-center crossings of simulated trajectories (Fig. 4(c)).

Between two consecutive same-direction crossings of the trap center, one oscillation period apart, the
change in the signed crossing velocity divided by the elapsed time is the friction force per unit mass
averaged over that period: the conservative trap force does not change the speed at the center, so only
the feedback and other nonconservative forces contribute. For viscous damping, F = -m*gamma*v, it equals
-gamma*v/2. Each pair is placed at the mean of its two crossing speeds, and Fig. 4(c) averages the friction
opposing the motion with a Gaussian kernel in that speed.
"""
from pathlib import Path

import numpy as np

from src.evaluation.fig4 import DATA as FIG4_DATA, manifest

DATA = FIG4_DATA / "friction_crossings.npz"
KERNEL, GRID, MIN_PAIRS = 0.01, np.arange(0.005, 0.48, 0.005), 300   # m/s, m/s, effective pairs per point


def crossings(times, z, v):
    """Times and velocities at which the axial position z changes sign, interpolated linearly."""
    negative = np.signbit(z)
    i = np.flatnonzero(negative[1:] != negative[:-1])
    z1, z2 = z[i], z[i+1]
    fraction = np.divide(z1, z1-z2, out=np.zeros_like(z1, dtype=float), where=z1 != z2)
    return times[i] + fraction*(times[i+1]-times[i]), v[i] + fraction*(v[i+1]-v[i])


def crossing_pairs(times, z, v, t_start=0.0):
    """Mean velocity and velocity change per time of crossings i and i+2, as an array of shape (pairs, 2).

    Only crossings at or after t_start are used, and a pair is kept only if crossings i and i+2 have the
    same direction and crossing i+1 the opposite one.
    """
    t, vel = crossings(times, z, v)
    keep = t >= t_start
    t, vel = t[keep], vel[keep]
    if len(t) < 3:
        return np.empty((0, 2))
    first, middle, last, dt = vel[:-2], vel[1:-1], vel[2:], t[2:]-t[:-2]
    ok = (np.sign(first) == np.sign(last)) & (np.sign(middle) == -np.sign(first)) & (first != 0) & (dt > 0)
    return np.column_stack([((first+last)/2)[ok], ((last-first)/dt)[ok]])


def load_crossings(path=DATA):
    """Pairs per (scenario, family) and the initial temperatures (uK) of the runs.

    Each pair has the speed at the trap center, the friction opposing the motion, the index of its policy
    (training or filter seed) and a key of its episode.
    """
    info = manifest()
    names = [p["id"] for p in info["policies"]]
    pooled, temperatures = {}, set()
    with np.load(Path(path), allow_pickle=False) as bundle:
        if str(bundle["noise_model"]) != info["noise_model"]:
            raise ValueError("Crossings and Fig. 4 evaluations use different noise models")
        for k, run in enumerate(sorted({key.rsplit("/", 1)[0] for key in bundle.files if "/" in key})):
            name, temperature = run.rsplit("_T", 1)
            temperatures.add(int(temperature))
            v = bundle[f"{run}/velocity"].astype(float)
            pairs = (np.abs(v), -np.sign(v)*bundle[f"{run}/force"], np.full(len(v), names.index(name)),
                     k*100_000 + bundle[f"{run}/episode"])
            group = (info["policies"][names.index(name)]["scenario"], info["policies"][names.index(name)]["family"])
            pooled[group] = [np.concatenate([a, b]) for a, b in zip(pooled.get(group, ([], [], [], [])), pairs)]
    return pooled, sorted(temperatures)


def kernel_average(speed, friction, grid=GRID):
    """Gaussian-kernel mean friction and its standard error at each speed; NaN below MIN_PAIRS effective pairs."""
    mean, sem = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        near = np.abs(speed-g) < 4*KERNEL
        w = np.exp(-0.5*((speed[near]-g)/KERNEL)**2)
        n_eff = w.sum()**2/(w**2).sum() if near.any() else 0
        if n_eff >= MIN_PAIRS:
            mean[i] = np.sum(w*friction[near])/w.sum()
            sem[i] = np.sqrt(np.sum(w*(friction[near]-mean[i])**2)/w.sum()/n_eff)
    return mean, sem


def turnover(speed, friction, grid=GRID):
    """Speed and friction at the maximum of the kernel average; NaN if it still rises where the data end."""
    curve = kernel_average(speed, friction, grid)[0]
    drawn = np.flatnonzero(np.isfinite(curve))
    i = int(np.nanargmax(curve)) if len(drawn) else -1
    return (grid[i], curve[i]) if 0 <= i < drawn.max() else (np.nan, np.nan)


def resample(policy, episode, rng):
    """Pair indices of one bootstrap draw: the policies with replacement, then the episodes of each."""
    picks = []
    for p in rng.choice(np.unique(policy), len(np.unique(policy))):
        rows = np.flatnonzero(policy == p)
        keys, inverse = np.unique(episode[rows], return_inverse=True)
        chosen = np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys))
        picks.append(np.repeat(rows, chosen[inverse]))
    return np.concatenate(picks)
