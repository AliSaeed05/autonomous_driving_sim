import os
import glob
import io
import base64
from IPython.display import HTML, display
import matplotlib.pyplot as plt
import numpy as np
import torch
# from tqdm import tqdm
# from rich.progress import track
# from rich import print as rprint


import gymnasium as gym
import highway_env

from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common import results_plotter
from stable_baselines3.common.vec_env import DummyVecEnv, VecVideoRecorder
from stable_baselines3.common.monitor import load_results
from stable_baselines3.common.results_plotter import ts2xy, window_func
from tqdm.rich import tqdm
import stable_baselines3.common.callbacks as sb3_callbacks
from tqdm.rich import tqdm as rich_tqdm

env_id = "highway-v0"
base_env = gym.make("highway-v0",
                    config={
                        "obseravation": {
                            "type": "OccupancyGrid",
                            "vehicles_count": 10,
                            "features": ["presence", "x", "y", "vx", "vy"],
                            "features_range": {
                                "x": [-100, 100],
                                "y": [-100, 100],
                                "vx": [-20, 20],
                                "vy": [-20, 20]
                            },
                            "grid_size": [[-16, 16], [-8, 8]],
                            "grid_step": [4, 4],
                            "absolute": False
                        },
                        "simulation_frequency": 10, # Also increase when more confident in training
                        "vehicle_count": 10 # TODO: Increase to 50 after training is more sucessful
                    }
    )

## (HYPER) PARAMS
video_length = 500
TIMESTEP = 10000
log_dir = "./logs/"
W_COLLISION = 10


os.makedirs(log_dir, exist_ok=True)
video_dir = log_dir + "videos/"
# Custom wrapper using observations or info
class CustomRewardWrapper(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        # Observation space is tentatively set to occupancy grid https://highway-env.farama.org/observations/#occupancy-grid
        # in a (5 x) 8 x 4 grid, we can see 
        #   - vehicle presence (1 or 0)
        #   - vehicle x and y position (relative to ego vehicle)
        #   - vehicle x and y velocity
        custom_reward = (
            reward
            - (W_COLLISION * int(info["crashed"]))
        )

        return obs, custom_reward, terminated, truncated, info

new_rew_env = CustomRewardWrapper(base_env)
monitored_env = Monitor(new_rew_env, log_dir)

print("starting training...")
timesteps = TIMESTEP
model = PPO(
    "MlpPolicy",
    monitored_env,
    verbose=1,
    n_steps=512,
    batch_size=64,
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
model.learn(total_timesteps=timesteps, progress_bar=True)

monitored_env.close()



##                                                      Logging 
# Load the results
df = load_results(log_dir)

# Convert dataframe (x=timesteps (episodes), y=episodic return)
tsargs = ["timesteps","episodes"]
x, y = ts2xy(df, tsargs[1])

# Plot smoothed data with custom window
N_s = 10
if len(x) >= N_s:  # Only smooth if we have enough data
    x_smooth, y_smooth = window_func(x, y, N_s, np.mean)

fig, ax = plt.subplots()

# Initial scatter plot
ax.scatter(x, y, s=2, alpha=0.6, label="Raw Episode Rewards")

# Add a second line to the same plot
ax.plot(x_smooth, y_smooth, linestyle="-", color="orange", label="Average Episode Reward (" + str(N_s) + "-episode window)")

ax.legend()
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("Training Curve")

plt.tight_layout()
plt.show()

# record and save video
# Create a vectorized evaluation environment with render_mode="rgb_array"
eval_env = DummyVecEnv([lambda: gym.make(base_env.spec.id, render_mode="rgb_array")])

eval_env = VecVideoRecorder(
    eval_env, # this was user-defined, above
    video_folder=video_dir, # this can be changed as well, above
    record_video_trigger=lambda x: x == 0,
    video_length=video_length,
    name_prefix=f"trained-agent-{env_id}",
)

obs = eval_env.reset()
for _ in range(video_length + 1):
    action, _ = model.predict(obs, deterministic=True)
    obs, _, _, _ = eval_env.step(action)

# Close the environment to finalize and save the MP4 file
eval_env.close()