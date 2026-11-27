"""Paired energy differences between the Fig. 4 controllers.

Three metrics: the energy at 546 us of full-sequence survivors (Fig. 4(a)), the same for every atom
still trapped at 546 us, and the time-averaged energy of full-sequence survivors. Test episodes are
shared, so their noise comes from a bootstrap that resamples the same episodes for all controllers.
Training and filter seeds add their between-seed variance, independently for each controller family,
and intervals are 95% t intervals with Welch-Satterthwaite degrees of freedom.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.fig4 import load_groups

METRICS = {"546us": ("energy20", "retained"), "trapped_546us": ("energy20", None),
           "full_trajectory": ("energy_time_mean", "retained")}   # field, cohort (None: finite values)


def seed_variance(point, boot):
    """Between-seed variance of the replica means, net of their test-episode noise.

    For two replicas, E[(m_i - m_j)^2] = 2*seed variance + episode variance of (m_i - m_j).
    """
    if len(point) < 2:
        return 0.
    i, j = np.triu_indices(len(point), 1)
    noise = (boot[:, i] - boot[:, j]).var(axis=0, ddof=1)
    return max(0., float(np.mean((point[i] - point[j])**2 - noise)) / 2)


def interval(difference, components):
    """Standard error, degrees of freedom and 95% t interval from (variance, dof) components."""
    variance = sum(v for v, _ in components)
    if variance == 0:
        return 0., float("inf"), [difference, difference]
    dof = variance**2 / sum(v**2 / d for v, d in components if v > 0)
    half = student_t.ppf(0.975, dof) * np.sqrt(variance)
    return float(np.sqrt(variance)), float(dof), [difference - half, difference + half]


def analyze(families, draws, rng):
    # metric x policy replica x test episode; load_groups checks that all records share the episode IDs
    energies = {family: np.array([[np.where(r[cohort], r[field], np.nan) if cohort else r[field] for r in records]
                                  for field, cohort in METRICS.values()])
                for family, records in families.items()}
    n_episodes = next(iter(energies.values())).shape[2]
    boot = {family: np.empty((draws,) + values.shape[:2]) for family, values in energies.items()}
    for i in range(draws):
        episodes = rng.integers(n_episodes, size=n_episodes)
        for family, values in energies.items():
            boot[family][i] = np.nanmean(values[:, :, episodes], axis=2)
    point = {family: np.nanmean(values, axis=2) for family, values in energies.items()}
    result = {"controllers": {family: {"replicas": len(records)} for family, records in families.items()}}
    for j, metric in enumerate(METRICS):
        means = {family: boot[family][:, j].mean(axis=1) for family in families}
        seeds = {family: (seed_variance(point[family][j], boot[family][:, j]) / point[family].shape[1],
                          max(point[family].shape[1] - 1, 1)) for family in families}
        for family in families:
            se, _, _ = interval(0., [(means[family].var(ddof=1), n_episodes - 1), seeds[family]])
            result["controllers"][family][metric] = {"mean_uK": float(point[family][j].mean()), "se_uK": se}
        contrasts = []
        for left, right in combinations(families, 2):
            difference = float(point[left][j].mean() - point[right][j].mean())
            episode = (means[left] - means[right]).var(ddof=1)
            se, dof, ci = interval(difference, [(episode, n_episodes - 1), seeds[left], seeds[right]])
            contrasts.append({"left": left, "right": right, "difference_uK": difference, "se_uK": se,
                              "episode_se_uK": float(np.sqrt(episode)), "dof": dof, "ci95_uK": ci})
        result["paired_differences_" + metric] = contrasts
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=Path, help="Complete evaluate_fig4.py rerun (default: published data)")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/Fig4_energy_comparisons.json")
    args = parser.parse_args()
    draws, seed = 10000, 4026
    rng = np.random.default_rng(seed)
    result = {"bootstrap_draws": draws, "bootstrap_seed": seed,
              "difference_convention": "left minus right; negative means lower energy for left",
              "scenarios": {s: analyze(groups, draws, rng) for s, groups in load_groups(args.evaluations).items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output}")
