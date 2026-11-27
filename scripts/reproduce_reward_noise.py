"""Shot-noise test of the small MLP at 12.5 MHz, 800 uK.

The MLP was retrained with the SAC settings and budget of Fig. 4 (five training seeds each) in
two modified conditions and compared with the paper's training:

  sampled      the paper's reward and observations, from the detected photon counts
  mean_counts  the same reward computed from the noise-free mean counts
  mean_obs     mean-count reward, and noise-free mean counts as observations

Final checkpoints run on the 1000 shared test episodes 6000000-6000999
(scripts/evaluate_reward_noise.py). Energies average over atoms that survive the full
sequence; the late energy averages the final 20 steps. Differences carry bootstrap standard
errors and 95% intervals over training seeds and shared episodes (5000 draws).
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/source_data_reward_noise/reward_noise.npz"
ARMS = {"sampled": "Original reward", "mean_counts": "Mean-count reward",
        "mean_obs": "Mean-count reward and observations"}
METRICS = {"late_energy_uK": "Late energy (µK)", "energy_546us_uK": "Energy at 546 µs (µK)", "survived": "Survival (%)"}
CONTRASTS = [("mean_counts", "sampled"), ("mean_obs", "mean_counts")]
SEEDS = (11, 22, 33, 44, 55)


def values(data, arm, metric):
    return np.array([data[f"{arm}_{seed}/{metric}"] for seed in SEEDS], dtype=float)


def mean(values):
    return float(np.nanmean(np.nanmean(values, axis=1)))


def contrast(a, b, draws=5000, seed=103026):
    """a - b, paired over training seeds and episodes."""
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        replicas = rng.integers(0, len(a), len(a))
        episodes = rng.integers(0, a.shape[1], a.shape[1])
        samples.append(mean(a[replicas][:, episodes]) - mean(b[replicas][:, episodes]))
    return {"difference": mean(a) - mean(b), "se": float(np.std(samples, ddof=1)),
            "ci95": np.quantile(samples, [.025, .975]).tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/reward_noise.json")
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as data:
        summary = {arm: {m: mean(values(data, arm, m)) for m in METRICS} for arm in ARMS}
        contrasts = {f"{a}_minus_{b}": {m: contrast(values(data, a, m), values(data, b, m)) for m in METRICS}
                     for a, b in CONTRASTS}
    for name, results in contrasts.items():
        print(name + ": " + "; ".join(f"{m} {k*d['difference']:+.2f} ± {k*d['se']:.2f}"
                                      for m, d in results.items() for k in [100 if m == "survived" else 1]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "contrasts": contrasts}, indent=2) + "\n")
    print(f"Saved {args.output}")
