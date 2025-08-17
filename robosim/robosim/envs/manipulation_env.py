from typing import Any, Dict

import gymnasium as gym
import mink
import mujoco
import mujoco.viewer
import numpy as np
from dm_control import mjcf
from gymnasium import spaces
from loop_rate_limiters import RateLimiter

from robosim.envs.task_builder import TaskBuilder
from robosim.utils.demo_collector import DemoCollector


class BaseManipulationEnv(gym.Env):
    """Base class for robotic manipulation environments."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the Manipulation Environment for Gymnasium.

        Args:
            config (Dict[str, Any]): Configuration for the environment.
                render_mode (str): Render mode to use.
                render_size (list[int, int]): Render size to use.
                task_model (str): Task model to use.
                robot_id (str): Robot ID to use.
                hand_id (str): Hand ID to use.
                robot_config (dict): Robot configuration to use.
        """
        self.render_mode = config["render_mode"]
        self.render_size = config["render_size"]
        self.task_model = config["task_model"]
        self.robot_id = config["robot_id"]
        self.hand_id = config["hand_id"]
        self.object_config = config["object_config"]
        self.robot_config = config["robot_config"]

        # Initialize Task Builder and Task Model
        self.task_builder = TaskBuilder(
            self.task_model,
            self.robot_id,
            self.hand_id,
            self.object_config,
            self.robot_config,
        )
        self.mjcf_model = self.task_builder.task_model

        if self.render_mode == "human":
            self.task_builder.add_mocap_body(
                self.mjcf_model, pos="0.5 0 0.5", show_mocap=True
            )
        else:
            self.task_builder.add_mocap_body(self.mjcf_model, pos="0.5 0 0.5")

        self.model = mjcf.Physics.from_mjcf_model(self.mjcf_model).model.ptr
        self.data = mujoco.MjData(self.model)

        # Initialize IK.
        self.set_mink()

        # Initialize Renderer
        if self.render_mode == "rgb_array":
            self.renderer = mujoco.Renderer(
                self.model, height=self.render_size[0], width=self.render_size[1]
            )

        # Initialize Episode Length and Frame Skip
        self.episode_length = 200
        self.duration = self.episode_length / self.metadata["render_fps"]
        self.frame_skip = int(
            (self.duration / self.model.opt.timestep) / self.episode_length
        )

    def set_mink(self):
        ## =================== ##
        ## Setup IK.
        ## =================== ##

        self.configuration = mink.Configuration(self.model)
        self.end_effector_task = mink.FrameTask(
            frame_name=f"{self.robot_id}/attachment_site",
            frame_type="site",
            position_cost=1.0,
            orientation_cost=1.0,
            lm_damping=1.0,
        )
        self.posture_task = mink.PostureTask(model=self.model, cost=1e-2)

        self.tasks = [self.end_effector_task, self.end_effector_task]

        # IK settings.
        self.solver = "quadprog"
        self.pos_threshold = 1e-4
        self.ori_threshold = 1e-4
        self.max_iters = 20
        self.rate = RateLimiter(frequency=50.0, warn=False)

        # Set environment to home configuration.
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        self.configuration.update(self.data.qpos)
        self.posture_task.set_target_from_configuration(self.configuration)
        mujoco.mj_forward(self.model, self.data)

        # Initialize the mocap target at the end-effector site.
        mink.move_mocap_to_frame(
            self.model, self.data, "target", f"{self.robot_id}/attachment_site", "site"
        )

    def run_mink(self):
        # Update task target.
        T_wt = mink.SE3.from_mocap_name(self.model, self.data, "target")
        self.end_effector_task.set_target(T_wt)

        # Compute velocity and integrate into the next configuration.
        for i in range(self.max_iters):
            vel = mink.solve_ik(
                self.configuration, self.tasks, self.rate.dt, self.solver, 1e-3
            )
            self.configuration.integrate_inplace(vel, self.rate.dt)
            err = self.end_effector_task.compute_error(self.configuration)
            pos_achieved = np.linalg.norm(err[:3]) <= self.pos_threshold
            ori_achieved = np.linalg.norm(err[3:]) <= self.ori_threshold
            if pos_achieved and ori_achieved:
                break

        # Set the Robot Arm Control
        # Note: We need to offset the robot arm control by the object qpos length,
        # which is stored in the task_builder. The robot has 7 DOF, hence why we
        # offset by 7 + object_qpos_length.
        self.data.ctrl[:7] = self.configuration.q[
            self.task_builder.object_qpos_length : 7
            + self.task_builder.object_qpos_length
        ]

    def set_action_space(self, action_config: dict):
        # Define action configuration
        self.action_config = action_config

        # Add gripper control to action space
        self.action_space = spaces.Box(
            low=-1,
            high=1,
            shape=(len(self.action_config["dims"]) + 1,),
            dtype=np.float32,
        )

    def render(self):
        """Render the environment."""
        if self.render_mode == "rgb_array":
            self.renderer.update_scene(self.data, camera="default")
            rgb = self.renderer.render()
            return rgb
        elif self.render_mode == "human" or self.render_mode == "demo":
            DemoCollector(
                self.robot_id,
                self.render_mode,
                self.model,
                self.data,
                self.configuration,
                self.posture_task,
                self.end_effector_task,
                self.max_iters,
                self.solver,
                self.pos_threshold,
                self.ori_threshold,
                self.tasks,
            ).run()

    def reset(self, seed: int = None, options: dict = None):
        """Reset the environment."""
        super().reset(seed=seed)

        # Create RNG
        self.rng = np.random.default_rng(seed)

        # Load the MJCF model
        mjcf_model = self.task_builder.task_model

        # Apply randomizations if specified
        if options and "randomizations" in options:
            self._apply_randomizations(mjcf_model, options["randomizations"])

        # Convert the MJCF model into a MuJoCo model with a data instance
        self.model = mjcf.Physics.from_mjcf_model(mjcf_model).model.ptr
        self.data = mujoco.MjData(self.model)

        # Reset IK controller.
        self.set_mink()

        # Reset Renderer (applicable when "rgb_array" rendering is set)
        if self.render_mode == "rgb_array":
            self.renderer.close()
            self.renderer = mujoco.Renderer(
                self.model, height=self.render_size[0], width=self.render_size[1]
            )

    def _apply_randomizations(self, mjcf_model: mjcf.RootElement, randomizations: dict):
        """Apply randomizations to the MJCF model."""
        for body_name, rand_config in randomizations.items():
            if "pos" in rand_config:
                pos_config = rand_config["pos"]
                rand_values = self.rng.uniform(
                    pos_config["low"], pos_config["high"], size=len(pos_config["dims"])
                )

                for i, dim in enumerate(pos_config["dims"]):
                    mjcf_model.worldbody.body[body_name].pos[dim] += rand_values[i]

    def _apply_action(self, action: np.ndarray):
        """Apply the action to the environment."""
        # Get current mocap position
        current_pos = self.data.mocap_pos[0].copy()

        # Initialize position control
        pos_ctrl = np.zeros(3)

        # Process action for specified dimensions
        for i, dim in enumerate(self.action_config["dims"]):
            pos_ctrl[dim] = np.clip(action[i], -1, 1) * self.action_config["scale"]

        # Apply bounds and calculate new position
        new_pos = current_pos.copy()

        for dim in range(3):
            if self.action_config["bounds"].get(dim) is None:
                new_pos[dim] = current_pos[dim]
            else:
                min_bound, max_bound = self.action_config["bounds"][dim]
                new_pos[dim] = np.clip(
                    current_pos[dim] + pos_ctrl[dim], min_bound, max_bound
                )

        np.copyto(self.data.mocap_pos[0], new_pos)

        # Apply binary gripper control (last action)
        if len(action) > len(self.action_config["dims"]):
            # Convert the last action to binary (0 or 1)
            gripper_action = 75 if action[-1] > 0 else 255
            self.data.ctrl[-1] = gripper_action

        # Run IK and step simulation
        self.run_mink()
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)

    def _get_info(self):
        if self.render_mode == "rgb_array":
            return {"rgb_array": self.render()}
        else:
            return {}

    def close(self):
        """Close the environment."""
        if self.render_mode == "rgb_array":
            self.renderer.close()
