from typing import Tuple

import numpy as np

from robosim.envs.manipulation_env import BaseManipulationEnv
from robosim.envs.rewards import tolerance


class PickAndPlaceEnv(BaseManipulationEnv):
    metadata = {
        "render_modes": ["rgb_array", "human"],
        "hand_ids": ["panda"],
        "render_fps": 50,
    }

    def __init__(
        self,
        render_mode: str = None,
        hand_id: str = "panda",
        render_size: list[int, int] = [480, 480],
    ):
        assert hand_id in self.metadata["hand_ids"]
        self.hand_id = hand_id

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.render_size = render_size

        # Set configs
        self.set_task_config()
        self.set_action_config()
        self.set_reset_config()

        # Initialize BaseManipulationEnv
        super().__init__(self.task_config)

        # Initialize Observation Space
        self.set_observation_space()

        # Initialize Action Space
        self.set_action_space(self.action_config)

    def set_task_config(self):
        """Set the task configuration."""
        self.task_config = {
            "render_mode": self.render_mode,
            "render_size": self.render_size,
            "task_model": "pick_cube",
            "robot_id": "panda",
            "hand_id": self.hand_id,
            "object_config": self.set_object_config(),
            "robot_config": self.set_robot_config(),
        }

    def set_object_config(self):
        """Set the object configuration."""
        object_configs = {"red_cube": {"object_qpos": " ".join(["0 0 0"] * 8)}}
        return object_configs["red_cube"]

    def set_robot_config(self):
        """Set the robot configuration."""
        # Define robot qpos and ctrlconfigs based on hand_id
        robot_configs = {
            "panda": {  # Default Panda hand configuration
                "robot_qpos": "0 -0.292 0 -2.76 0 2.47 0.787",
                "robot_ctrl": "0 -0.292 0 -2.76 0 2.47 0.787",
                "hand_qpos": "0.04 0.04",
                "hand_ctrl": "255",
            },
        }

        # Set the configuration based on the selected hand
        return robot_configs[self.hand_id]

    def set_action_config(self):
        """Set the action configuration."""
        # Define action configuration
        self.action_config = {
            "scale": 0.01,
            "dims": [0, 1, 2],
            "bounds": {0: (0.38, 0.8), 1: (-0.25, 0.25), 2: (0.62, 1.2)},
        }

    def set_reset_config(self):
        """Set the reset configuration."""
        # Define randomizations for objects
        self.reset_config = {
            # Cubes
            "red_cube": {
                "pos": {
                    "low": [-0.025, -0.025],
                    "high": [0.025, 0.025],
                    "dims": [0, 1],
                }
            },
            "green_cube": {
                "pos": {
                    "low": [-0.025, -0.025],
                    "high": [0.025, 0.025],
                    "dims": [0, 1],
                }
            },
            "blue_cube": {
                "pos": {
                    "low": [-0.025, -0.025],
                    "high": [0.025, 0.025],
                    "dims": [0, 1],
                }
            },
            "yellow_cube": {
                "pos": {
                    "low": [-0.025, -0.025],
                    "high": [0.025, 0.025],
                    "dims": [0, 1],
                }
            },
            "brown_cube": {
                "pos": {
                    "low": [-0.025, -0.025],
                    "high": [0.025, 0.025],
                    "dims": [0, 1],
                }
            },
            "orange_cube": {
                "pos": {
                    "low": [-0.025, -0.025],
                    "high": [0.025, 0.025],
                    "dims": [0, 1],
                }
            },
            "black_cube": {
                "pos": {
                    "low": [-0.025, -0.025],
                    "high": [0.025, 0.025],
                    "dims": [0, 1],
                }
            },
            "gray_cube": {
                "pos": {
                    "low": [-0.025, -0.025],
                    "high": [0.025, 0.025],
                    "dims": [0, 1],
                }
            },
        }

    def set_observation_space(self):
        """Set the observation space as a dictionary."""
        from gymnasium import spaces

        # Define the observation space as a dictionary
        self.observation_space = spaces.Dict(
            {
                # cubes
                "red_cube": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                ),
                "green_cube": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                ),
                "blue_cube": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                ),
                "yellow_cube": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                ),
                "brown_cube": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                ),
                "orange_cube": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                ),
                "black_cube": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                ),
                "gray_cube": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                ),
                # goals
                # "red_goal": spaces.Box(
                #     low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                # ),
                # "green_goal": spaces.Box(
                #     low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                # ),
                # "blue_goal": spaces.Box(
                #     low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                # ),
                # "yellow_goal": spaces.Box(
                #     low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                # ),
                # "brown_goal": spaces.Box(
                #     low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                # ),
                # "orange_goal": spaces.Box(
                #     low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                # ),
                # "black_goal": spaces.Box(
                #     low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                # ),
                # "gray_goal": spaces.Box(
                #     low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
                # ),
            }
        )

    def _get_observation(self) -> dict:
        """Get the observation from the environment."""
        obs_dict = {
            "red_cube": self.data.body("red_cube").xpos.astype(np.float32),
            "green_cube": self.data.body("green_cube").xpos.astype(np.float32),
            "blue_cube": self.data.body("blue_cube").xpos.astype(np.float32),
            "yellow_cube": self.data.body("yellow_cube").xpos.astype(np.float32),
            "brown_cube": self.data.body("brown_cube").xpos.astype(np.float32),
            "orange_cube": self.data.body("orange_cube").xpos.astype(np.float32),
            "black_cube": self.data.body("black_cube").xpos.astype(np.float32),
            "gray_cube": self.data.body("gray_cube").xpos.astype(np.float32),
            # goals
            # "red_goal": self.data.body("red_cube").xpos + np.array([0.0, 0.08, 0.0]),
            # "green_goal": self.data.body("green_cube").xpos
            # + np.array([0.0, 0.08, 0.0]),
            # "blue_goal": self.data.body("blue_cube").xpos + np.array([0.0, 0.08, 0.0]),
            # "yellow_goal": self.data.body("yellow_cube").xpos
            # + np.array([0.0, 0.08, 0.0]),
            # "brown_goal": self.data.body("brown_cube").xpos
            # + np.array([0.0, -0.08, 0.0]),
            # "orange_goal": self.data.body("orange_cube").xpos
            # + np.array([0.0, -0.08, 0.0]),
            # "black_goal": self.data.body("black_cube").xpos
            # + np.array([0.0, -0.08, 0.0]),
            # "gray_goal": self.data.body("gray_cube").xpos + np.array([0.0, -0.08, 0.0]),
        }
        return obs_dict

    def _get_reward(self) -> float:
        """Returns a reward to the agent."""
        reward = 0
        success = False

        return reward, success

    def reset(self, seed: int = None, options: dict = {}):
        """Reset the environment."""
        # Add randomizations to options
        options["randomizations"] = self.reset_config

        # Reset the environment
        super().reset(seed=seed, options=options)

        # Generate observation and info for RL
        observation = self._get_observation()
        info = self._get_info()

        return observation, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Step the environment."""
        # Apply action
        self._apply_action(action)

        # Generate observation and info for RL
        observation = self._get_observation()
        reward, success = self._get_reward()
        terminated = False
        truncated = False
        info = self._get_info()
        info["success"] = success

        return observation, reward, terminated, truncated, info
