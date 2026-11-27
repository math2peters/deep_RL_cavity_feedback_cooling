"""Shot-noise test: reward and observation variants of the simulator at 12.5 MHz, 800 uK.

The simulator still draws every photon count and advances the same random streams as
BenchmarkEnv; only the reward and, with observation_mode="mean_counts", the actor input change.

  reward_mode       "sampled": the paper's reward, from the detected counts
                    "mean_counts": the same reward computed from the noise-free mean counts
  observation_mode  "sampled", or "mean_counts": noise-free mean counts and their moving averages
"""
import numpy as np
from numba import njit
from src.evaluation.benchmark_controllers import BenchmarkEnv

ARMS = {"sampled": ("sampled", "sampled"), "mean_counts": ("mean_counts", "sampled"),
        "mean_obs": ("mean_counts", "mean_counts")}   # training condition: (reward, observation)
SEEDS, SCENARIO = (11, 22, 33, 44, 55), "hot_delta12p5"


@njit(cache=True)
def update_means(count, fast, slow, step, beta_fast, beta_slow):
    fast = count if step <= 2 else beta_fast*fast+(1-beta_fast)*count
    slow = fast if step < int(1/(1-beta_fast)) else beta_slow*slow+(1-beta_slow)*count
    return fast, slow


@njit(cache=True)
def optical_reward(count, fast, slow, step, low, high, beta_fast, beta_slow, energy_scale, trend_scale):
    """The paper's count reward without the survival bonus, as in CavityCoolingEnv."""
    fast, slow = update_means(count, fast, slow, step, beta_fast, beta_slow)
    normalized = (fast-low)/(high-low)
    energy = 0.
    if step >= int(1/(1-beta_fast)):
        energy = 7*(min(max(normalized, 0.), 1.)-1.)**8*energy_scale
    return energy+7.5*(slow-fast)/(high-low)*trend_scale


class RewardNoiseEnv(BenchmarkEnv):
    def __init__(self, reward_mode="sampled", observation_mode="sampled", **kwargs):
        if reward_mode not in ("sampled", "mean_counts") or observation_mode not in ("sampled", "mean_counts"):
            raise ValueError((reward_mode, observation_mode))
        self.reward_mode, self.observation_mode = reward_mode, observation_mode
        super().__init__(**kwargs)

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        self.clean_fast = self.clean_slow = 0.
        self.clean_frames = [np.asarray(frame).copy() for frame in self.frame_stack]
        return observation, info

    def step(self, action):
        step = self.step_number
        clean_fast, clean_slow = self.clean_fast, self.clean_slow
        observation, reward, done, truncated, info = super().step(action)
        mean = float(self.photon_counts_array[step]*self.kappa*self.t_step*self.photon_detection_efficiency/
                     int(self.steps_per_us*self.t_step*1e6))
        low, high = self.expected_min_photon_number, self.expected_max_photon_number
        bf, bs = self.running_count_beta_fast, self.running_count_beta_slow
        self.clean_fast, self.clean_slow = update_means(mean, clean_fast, clean_slow, step, bf, bs)
        scale, bonus = self.reward_scale, self.reward_components["time_bonus"][-1]
        if scale and self.reward_mode == "mean_counts":   # the warm-up steps keep the paper's reward
            e_scale, t_scale = self.reward_component_scale[:2]
            reward = float(scale*optical_reward(mean, clean_fast, clean_slow, step, low, high, bf, bs,
                                                e_scale, t_scale)+bonus)
            self.reward_list[-1] = reward
        current = [float(observation[-4]), (mean-low)/(high-low)-.5,
                   (self.clean_fast-low)/(high-low)-.5, 2*(self.clean_slow-self.clean_fast)/(high-low)]
        self.clean_frames = self.clean_frames[1:]+[np.asarray(current)]
        if self.observation_mode == "mean_counts":
            observation = np.concatenate(self.clean_frames)
        return observation, reward, done, truncated, info
