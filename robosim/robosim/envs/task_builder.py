import pathlib

import numpy as np
from dm_control import mjcf

BASE_PATH = pathlib.Path(__file__).parent.parent / "models"


class TaskBuilder:
    """Builds a task model with a robot and hand."""

    def __init__(
        self,
        task_id: str,
        robot_id: str,
        hand_id: str,
        object_config: dict,
        robot_config: dict,
    ):
        """
        Args:
            `task_id` (str): The id of the task model.
            `robot_id` (str): The id of the robot model.
            `hand_id` (str): The id of the hand model.
            `object_config` (dict): The configuration of the object.
            `robot_config` (dict): The configuration of the robot.
        """
        self.set_task(task_id, object_config)
        self.set_robot(robot_id, robot_config)
        self.set_hand(hand_id, robot_config)
        self.set_keyframe()

    def set_task(self, task_id: str, object_config: dict):
        # Step 1: Load the task model
        task_path = str(BASE_PATH / "tasks" / f"{task_id}.xml")
        self.task_model = mjcf.from_path(task_path, escape_separators=True)

        # Step 2: Set the initial object position
        self.object_qpos = object_config["object_qpos"]
        self.qpos = self.object_qpos

        # Get length of object qpos -- important for manipulation_env.py
        self.object_qpos_length = (
            len(self.object_qpos.split()) if self.object_qpos else 0
        )

    def set_robot(self, robot_id: str, robot_config: dict):
        # Step 1: Load the robot model
        robot_path = str(BASE_PATH / "common" / "robots" / robot_id / f"{robot_id}.xml")
        self.robot = mjcf.from_path(robot_path, escape_separators=True)

        # Step 2: Set the initial joint positions and control values
        self.robot_qpos = robot_config["robot_qpos"]
        self.robot_ctrl = robot_config["robot_ctrl"]
        self.qpos += f" {self.robot_qpos}"
        self.ctrl = self.robot_ctrl

    def set_hand(self, hand_id: str, hand_config: dict):
        # Step 1: Load the hand model
        hand_path = str(BASE_PATH / "common" / "hands" / hand_id / f"{hand_id}.xml")
        self.hand = mjcf.from_path(hand_path, escape_separators=True)

        # Step 2: Set the initial joint positions and control values
        self.hand_qpos = hand_config["hand_qpos"]
        self.hand_ctrl = hand_config["hand_ctrl"]
        self.qpos += f" {self.hand_qpos}"
        self.ctrl += f" {self.hand_ctrl}"

        # Step 3: Attach the hand to the robot
        self.attach_hand_to_arm(self.robot, self.hand)

        # Step 4: Attach the robot to the task model
        self.task_model.attach(self.robot)

    def set_keyframe(self):
        self.task_model.keyframe.add("key", name="home", qpos=self.qpos, ctrl=self.ctrl)

    def attach_hand_to_arm(
        self,
        arm_mjcf: mjcf.RootElement,
        hand_mjcf: mjcf.RootElement,
    ) -> None:
        """Attaches a hand to an arm.

        The arm must have a site named "attachment_site".

        Args:
        arm_mjcf: The mjcf.RootElement of the arm.
        hand_mjcf: The mjcf.RootElement of the hand.

        Raises:
        ValueError: If the arm does not have a site named "attachment_site".

        Reference:
        We thank the authors of the MuJoCo Menagerie for providing this function
        https://github.com/google-deepmind/mujoco_menagerie/blob/main/FAQ.md
        """
        physics = mjcf.Physics.from_mjcf_model(hand_mjcf)

        attachment_site = arm_mjcf.find("site", "attachment_site")
        if attachment_site is None:
            raise ValueError("No attachment site found in the arm model.")

        # Expand the ctrl and qpos keyframes to account for the new hand DoFs.
        arm_key = arm_mjcf.find("key", "home")
        if arm_key is not None:
            hand_key = hand_mjcf.find("key", "home")
            if hand_key is None:
                arm_key.ctrl = np.concatenate(
                    [arm_key.ctrl, np.zeros(physics.model.nu)]
                )
                arm_key.qpos = np.concatenate(
                    [arm_key.qpos, np.zeros(physics.model.nq)]
                )
            else:
                arm_key.ctrl = np.concatenate([arm_key.ctrl, hand_key.ctrl])
                arm_key.qpos = np.concatenate([arm_key.qpos, hand_key.qpos])

        attachment_site.attach(hand_mjcf)

    def add_mocap_body(
        self, model: mjcf.RootElement, pos: str, show_mocap=False
    ) -> None:
        """Add a mocap body to the model."""
        if show_mocap:
            rgba = "0.5 0.5 0.5 0.2"
        else:
            rgba = "0.5 0.5 0.5 0"
        mocap_body = model.worldbody.add("body", name="target", mocap="true", pos=pos)
        mocap_body.add(
            "geom",
            name="target",
            type="box",
            size="0.05 0.05 0.05",
            rgba=rgba,
            contype="0",
            conaffinity="0",
        )
