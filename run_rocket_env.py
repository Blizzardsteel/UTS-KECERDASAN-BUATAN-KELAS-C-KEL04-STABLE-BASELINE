from rocket_env import SimpleRocketEnv
from stable_baselines3 import PPO
import pygame
import torch
import os

if __name__ == "__main__":
    model_path = "models/ppo_rocket_final.zip"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model tidak ditemukan di: {model_path}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"📦 Memuat model dari {model_path} ke device: {device}")
    model = PPO.load(model_path, device=device)

    env = SimpleRocketEnv(render_mode="human")
    obs, _ = env.reset()
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        action = int(action) 

        obs, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)

        env.render()


    env.close()
