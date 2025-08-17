from gymnasium.envs.registration import register

from robosim import utils

register(
    id="PickAndPlace-v0",
    entry_point="robosim.envs.tasks.pick_and_place:PickAndPlaceEnv",
    max_episode_steps=5000,
)
