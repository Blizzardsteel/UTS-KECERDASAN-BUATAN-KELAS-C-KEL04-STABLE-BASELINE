

import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.evaluation import evaluate_policy
import gymnasium as gym
import argparse
import torch

from rocket_env import SimpleRocketEnv



class GymnasiumToGymWrapper(gym.Wrapper):
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        return obs, reward, done, info



class RewardShapingWrapper(gym.Wrapper):

    def __init__(self, env, dense_coef=1.0, step_penalty=-0.01, hit_bonus=10.0):
        super().__init__(env)
        self.dense_coef = dense_coef
        self.step_penalty = step_penalty
        self.hit_bonus = hit_bonus
        self.prev_dist = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_dist = None
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        shaped = self.step_penalty

        try:
            x, y = self.env.state[:2]
            tx, ty = self.env.target_pos
            dist = np.hypot(x - tx, y - ty)
            if self.prev_dist is None:
                self.prev_dist = dist
            delta = self.prev_dist - dist
            shaped += self.dense_coef * delta
            self.prev_dist = dist
        except Exception:
            pass

        try:
            tx, ty = self.env.target_pos
            half_w, half_h = self.env.target_w/2, self.env.target_h/2
            x, y = self.env.state[:2]
            if tx - half_w <= x <= tx + half_w and ty - half_h <= y <= ty + half_h:
                shaped += self.hit_bonus
        except Exception:
            pass

        return obs, reward + shaped, terminated, truncated, info


def make_env(use_shaping=False, seed=0):
    def _init():
        env = SimpleRocketEnv(render_mode=None)
        if use_shaping:
            env = RewardShapingWrapper(env, dense_coef=0.5, step_penalty=-0.01, hit_bonus=15.0)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--use_shaping", action="store_true")
    parser.add_argument("--save_dir", type=str, default="models")
    parser.add_argument("--eval_freq", type=int, default=50_000)
    parser.add_argument("--eval_episodes", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"✅ Using device: {device}")

    n_envs = 4
    vec_env = DummyVecEnv([make_env(args.use_shaping, seed=i) for i in range(n_envs)])
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.)

    policy_kwargs = dict(
        activation_fn=torch.nn.ReLU,
        net_arch=[dict(pi=[256, 256], vf=[256, 256])]
    )

    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        tensorboard_log=os.path.join(args.save_dir, "tb"),
        learning_rate=3e-4,
        n_steps=2048 // n_envs,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.0,
        clip_range=0.2,
        policy_kwargs=policy_kwargs,
        device=device
    )

    eval_env = DummyVecEnv([make_env(args.use_shaping, seed=999)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.)
    eval_env.obs_rms = vec_env.obs_rms

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(args.save_dir, "best_model"),
        log_path=os.path.join(args.save_dir, "eval_logs"),
        eval_freq=args.eval_freq,
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        render=False
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=200_000,
        save_path=args.save_dir,
        name_prefix="rl_model"
    )

    print("🚀 Starting training...")
    model.learn(total_timesteps=args.timesteps, callback=[eval_callback, checkpoint_callback])

    model.save(os.path.join(args.save_dir, "ppo_rocket_final"))
    vec_env.save(os.path.join(args.save_dir, "vecnormalize.pkl"))

    print("💾 Model and normalization saved!")

    print("🔍 Evaluating final policy...")
    eval_env_single = make_env(use_shaping=False, seed=123)()
    mean_reward, std_reward = evaluate_policy(model, eval_env_single, n_eval_episodes=8, deterministic=True)
    print(f"✅ Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")

    print("🎬 Rendering one demo episode...")
    render_env = SimpleRocketEnv(render_mode="human")
    obs, info = render_env.reset(seed=42)
    for step in range(500):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = render_env.step(action)
        if terminated or truncated:
            break
    render_env.close()
    print("✅ Demo finished.")


if __name__ == "__main__":
    main()
