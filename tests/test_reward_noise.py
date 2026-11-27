"""Shot-noise test: bundled records and their rerun."""
import numpy as np

from scripts.evaluate_reward_noise import DATA, EPISODES, evaluate
from src.evaluation.reward_noise import ARMS, SEEDS


def test_bundled_records_cover_every_arm_and_seed():
    with np.load(DATA/"reward_noise.npz") as data, np.load(DATA/"actors.npz") as actors:
        assert np.array_equal(data["episode_seeds"], EPISODES)
        for arm in ARMS:
            for seed in SEEDS:
                assert data[f"{arm}_{seed}/survived"].shape == EPISODES.shape
                assert f"{arm}_{seed}/w0" in actors


def test_rerun_reproduces_bundled_episodes():
    with np.load(DATA/"reward_noise.npz") as data:
        for name in ("sampled_11", "mean_obs_11"):   # sampled and noise-free observations
            _, record = evaluate((name, DATA/"actors.npz", EPISODES[:3]))
            for key, value in record.items():
                np.testing.assert_array_equal(value, data[f"{name}/{key}"][:3])
