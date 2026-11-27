"""Run the 1–16 kHz Kalman bound check at 12.5 MHz / 800 µK, with the published controller eligible."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_fig4_energy import analyze
from scripts.evaluate_fig4 import evaluate_policy
from scripts.tune_fig4 import CHUNK, STAGES, run_chunk, tune
from src.evaluation.fig4 import DATA, load_groups, selected_policies, validate_record

SCENARIO = "hot_delta12p5"


def run(out, workers):
    original, = selected_policies(scenario=SCENARIO, families=["kalman"])
    reference = json.loads((DATA / "tuning.json").read_text())["selected"][SCENARIO]["kalman"]
    assert original["parameters"] == reference["parameters"]
    out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        finalists = [tune(pool, "kalman", SCENARIO, out / f"search{i}", i, kalman_min_hz=1000.)
                     for i in range(4)]
        best = max(finalists, key=lambda row: row["reward"])
        _, first, n = STAGES[-1]
        trials = [("kalman", SCENARIO, original["parameters"], range(i, min(i+CHUNK, first+n)))
                  for i in range(first, first+n, CHUNK)]
        incumbent_rewards = np.concatenate(list(pool.map(run_chunk, trials)))
        np.testing.assert_allclose(incumbent_rewards.mean(), reference["validation_reward"], rtol=1e-12)
        delta = np.asarray(best["rewards"]) - incumbent_rewards
        selected = "wide_search" if delta.mean() > 0 else "published"
        selection = {
            "scenario": SCENARIO, "frequency_range_hz": [1000, 16000],
            "objective": "mean total validation reward", "selected": selected,
            "parameters": best["parameters"] if selected == "wide_search" else original["parameters"],
            "published_parameters": original["parameters"],
            "published_validation_reward": float(incumbent_rewards.mean()),
            "wide_search_finalists": [{"parameters": f["parameters"], "reward": f["reward"]} for f in finalists],
            "best_wide_minus_published_validation_reward": float(delta.mean()),
            "paired_validation_se": float(delta.std(ddof=1)/np.sqrt(n)),
        }
        # Freeze the decision on the validation bank before opening any test data.
        (out / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
        policies = [original, dict(original, id="kalman_wide", parameters=best["parameters"])]
        groups = load_groups()[SCENARIO]
        seeds = groups["kalman"][0]["seeds"]
        list(pool.map(evaluate_policy, [(policy, seeds, out, None) for policy in policies]))

    summarize(out)


def summarize(out):
    """Held-out comparison of the published and wider-search controllers from the saved evaluations."""
    selected = json.loads((out / "selection.json").read_text())["selected"]
    original, = selected_policies(scenario=SCENARIO, families=["kalman"])
    groups = load_groups()[SCENARIO]
    seeds = groups["kalman"][0]["seeds"]
    records = []
    for name in (original["id"], "kalman_wide"):
        with np.load(out / (name + ".npz")) as f:
            record = dict(f)
        validate_record(record, seeds)
        records.append(record)
    for field in ("seeds", "retained", "energy20", "energy_time_mean"):
        np.testing.assert_array_equal(records[0][field], groups["kalman"][0][field])
    groups["kalman_wide"] = [records[1]]
    energy = analyze(groups, 10000, np.random.default_rng(4026))
    result = {"selection": selected, "draws": 10000, "bootstrap_seed": 4026,
              "controllers": energy["controllers"], "difference_convention": "left minus right"}
    for metric in ("546us", "full_trajectory"):
        key = "paired_differences_" + metric
        result[key] = [c for c in energy[key] if c["right"] == "kalman_wide"]
    rng = np.random.default_rng(4026)
    for field, scale in [("total_reward", 1.), ("retained", 100.)]:
        paired = records[1][field]*scale - records[0][field]*scale
        boot = [rng.choice(paired, size=len(paired)).mean() for _ in range(10000)]
        result["wide_minus_published_" + field] = {
            "difference": float(paired.mean()), "bootstrap_se": float(np.std(boot, ddof=1)),
            "percentile_95ci": np.percentile(boot, [2.5, 97.5]).tolist()}
    (out / "held_out.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Validation selected {selected}. Wrote selection.json and held_out.json to {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/kalman_range_1_16khz")
    args = parser.parse_args()
    run(args.output_dir, args.workers)
