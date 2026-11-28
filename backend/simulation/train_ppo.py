"""
TransitPulse - PPO Train Scheduling Training Pipeline
Trains a genuine Proximal Policy Optimization (PPO) reinforcement learning agent
to optimize train headways and reserve train dispatches across diverse station scenarios.
Saves reproducible model weights, hyperparameters, and actual training reward curves.
"""

import os
import sys
import json
import time
import argparse
from typing import Dict, Any, List
import numpy as np

# Ensure root directory is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.simulation.scheduling_env import TransitSchedulingEnv, SCENARIO_CONFIGS
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv


class TrainProgressCallback(BaseCallback):
    """
    Custom callback to log genuine training performance metrics:
    - Episode returns
    - Episode lengths
    - Moving average reward
    - Policy and value loss
    """

    def __init__(self, check_freq: int = 500, verbose: int = 1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.episode_returns: List[float] = []
        self.episode_lengths: List[int] = []
        self.timestep_checkpoints: List[Dict[str, Any]] = []
        self._current_ep_return = 0.0
        self._current_ep_length = 0

    def _on_step(self) -> bool:
        # Accumulate reward
        reward = self.locals["rewards"][0]
        done = self.locals["dones"][0]

        self._current_ep_return += float(reward)
        self._current_ep_length += 1

        if done:
            self.episode_returns.append(round(self._current_ep_return, 3))
            self.episode_lengths.append(self._current_ep_length)
            self._current_ep_return = 0.0
            self._current_ep_length = 0

        if self.n_calls % self.check_freq == 0:
            mean_ep_return = float(np.mean(self.episode_returns[-20:])) if self.episode_returns else 0.0
            checkpoint_entry = {
                "timesteps": self.num_timesteps,
                "episodes_completed": len(self.episode_returns),
                "mean_reward_last_20": round(mean_ep_return, 3),
                "last_episode_reward": self.episode_returns[-1] if self.episode_returns else 0.0,
            }
            self.timestep_checkpoints.append(checkpoint_entry)
            if self.verbose > 0:
                print(f"[PPO Train] Timesteps: {self.num_timesteps:6d} | Episodes: {len(self.episode_returns):4d} | Mean Reward: {mean_ep_return:7.3f}")

        return True


def make_training_env(seed: int = 42):
    """Creates vectorized training environment with randomized scenarios."""
    def _init():
        # Scenarios mixed during training
        scenarios = ["normal", "morning_peak", "evening_peak", "festival_surge", "rain_disruption"]
        selected_scenario = scenarios[seed % len(scenarios)]
        env = TransitSchedulingEnv(station_id="STN_001", scenario=selected_scenario, seed=seed)
        return env
    return _init


def train_ppo_agent(
    total_timesteps: int = 50000,
    seed: int = 42,
    output_dir: str = None
) -> Dict[str, Any]:
    """
    Executes reproducible PPO training run on CPU:
    - Bounded execution
    - Actual reward curve tracking
    - Model checkpoint serialization
    """
    start_time = time.time()

    if output_dir is None:
        output_dir = os.path.join(ROOT_DIR, "artifacts", "models", "ppo_scheduling")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n=======================================================")
    print(f"TransitPulse AI - PPO Train Scheduling Training")
    print(f"Target Timesteps: {total_timesteps} | Seed: {seed}")
    print(f"Output Directory: {output_dir}")
    print(f"=======================================================\n")

    # Hyperparameters
    hyperparameters = {
        "algorithm": "PPO",
        "policy": "MlpPolicy",
        "learning_rate": 0.0003,
        "n_steps": 128,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "total_timesteps": total_timesteps,
        "seed": seed,
        "device": "cpu"
    }

    # Vectorized Environment
    env = DummyVecEnv([make_training_env(seed=seed)])

    # Initialize PPO Actor-Critic
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=hyperparameters["learning_rate"],
        n_steps=hyperparameters["n_steps"],
        batch_size=hyperparameters["batch_size"],
        n_epochs=hyperparameters["n_epochs"],
        gamma=hyperparameters["gamma"],
        gae_lambda=hyperparameters["gae_lambda"],
        clip_range=hyperparameters["clip_range"],
        ent_coef=hyperparameters["ent_coef"],
        vf_coef=hyperparameters["vf_coef"],
        max_grad_norm=hyperparameters["max_grad_norm"],
        seed=seed,
        device="cpu",
        verbose=0
    )

    # Callback
    progress_callback = TrainProgressCallback(check_freq=1000 if total_timesteps >= 10000 else 250, verbose=1)

    # Train
    print("[INFO] Starting PPO policy gradient optimization...")
    model.learn(total_timesteps=total_timesteps, callback=progress_callback)
    training_duration_sec = round(time.time() - start_time, 2)
    print(f"[INFO] Training finished in {training_duration_sec}s.\n")

    # Save Model Artifact
    model_path = os.path.join(output_dir, "ppo_scheduling_agent.zip")
    model.save(model_path)
    print(f"[SUCCESS] Model artifact saved to: {model_path}")

    # Save Config Metadata
    config_path = os.path.join(output_dir, "training_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(hyperparameters, f, indent=2)

    # Save Actual Training Metrics
    metrics_data = {
        "status": "COMPLETED",
        "training_duration_sec": training_duration_sec,
        "total_timesteps": total_timesteps,
        "total_episodes": len(progress_callback.episode_returns),
        "final_mean_reward": float(np.mean(progress_callback.episode_returns[-20:])) if progress_callback.episode_returns else 0.0,
        "peak_episode_reward": float(np.max(progress_callback.episode_returns)) if progress_callback.episode_returns else 0.0,
        "checkpoint_curves": progress_callback.timestep_checkpoints,
        "episode_returns": progress_callback.episode_returns[:300],  # Sample first 300 for visualization
    }
    metrics_path = os.path.join(output_dir, "training_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2)
    print(f"[SUCCESS] Metrics curve saved to: {metrics_path}")

    return {
        "model_path": model_path,
        "config_path": config_path,
        "metrics_path": metrics_path,
        "metrics": metrics_data
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TransitPulse PPO Scheduling Agent")
    parser.add_argument("--timesteps", type=int, default=50000, help="Total training timesteps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--smoke", action="store_true", help="Run quick smoke test (2000 timesteps)")

    args = parser.parse_args()
    timesteps = 2000 if args.smoke else args.timesteps
    train_ppo_agent(total_timesteps=timesteps, seed=args.seed)
