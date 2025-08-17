from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import tyro

import robosim


@dataclass
class Args:
    env_id: str = "PickAndPlace-v0"
    """environment id for your task"""
    render_mode: str = "rgb_array"
    """render mode for your task. Options are ['rgb_array', 'human']"""
    num_episodes: int = 1
    """number of episodes to run"""
    max_steps: int = 1000
    """maximum number of steps per episode"""


def move_hand_to(env, observation, object_name: str):
    # Get positions
    object_position = observation[object_name]
    end_effector_position = env.data.geom("panda/panda/tcp_marker").xpos

    # Determine target position based on horizontal distance
    horizontal_distance = np.linalg.norm(
        np.array([object_position[0], object_position[1]])
        - np.array([end_effector_position[0], end_effector_position[1]])
    )

    # If not aligned horizontally, hover above object; otherwise move directly to it
    hover_height = 0.1  # 10cm above the cube
    target_position = object_position.copy()
    if horizontal_distance > 0.03:  # 3cm tolerance
        target_position[2] += hover_height

    # Calculate direction and create action
    direction = target_position - end_effector_position
    action = np.clip(
        5 * direction[:3], env.action_space.low[:3], env.action_space.high[:3]
    )

    return action


def close_gripper():
    return np.array([0.0, 0.0, 0.0, 1.0])


def open_gripper():
    return np.array([0.0, 0.0, 0.0, 0.0])


def create_action_with_gripper(position_action, gripper_state):
    """Combine position action with current gripper state"""
    full_action = np.zeros(4)
    full_action[:3] = position_action
    full_action[3] = gripper_state
    return full_action


if __name__ == "__main__":
    # Parse command line args
    args = tyro.cli(Args)

    # Initialize the environment
    env = gym.make(args.env_id, render_mode=args.render_mode)

    # Reset the environment to generate the first observation
    observation, info = env.reset()
    rgbs = []

    # Initialize gripper state (0.0 = open, 1.0 = closed)
    gripper_state = 0.0

    # Run episodes of the environment
    for episode in range(args.num_episodes):
        observation, info = env.reset()

        # Reset gripper state at the beginning of each episode
        gripper_state = 0.0

        for step in range(args.max_steps):
            # Determine the action based on the current step
            if step < 100:
                # Move to the red cube
                position_action = move_hand_to(env, observation, "red_cube")
                action = create_action_with_gripper(position_action, gripper_state)
            elif step >= 100 and step < 150:
                # Close the gripper when we reach the cube
                # Closing takes multiple timesteps
                action = close_gripper()
                gripper_state = 1.0  # Update persistent gripper state
            elif step >= 150 and step < 300:
                # Move to the blue goal with the cube
                position_action = move_hand_to(env, observation, "black_goal")
                action = create_action_with_gripper(position_action, gripper_state)
            elif step >= 300 and step < 350:
                # Open the gripper to release the cube
                # Opening also takes multiple timesteps
                action = open_gripper()
                gripper_state = 0.0  # Update persistent gripper state
            else:
                # Stay in place with gripper open
                position_action = np.zeros(3)
                action = create_action_with_gripper(position_action, gripper_state)

            # Take the action in the environment
            observation, reward, terminated, truncated, info = env.step(action)

            if args.render_mode == "rgb_array":
                rgbs.append(info["rgb_array"])

            if terminated or truncated:
                break

    # Close the environment
    env.close()

    # Save a video if using rgb_array render mode
    if args.render_mode == "rgb_array":
        robosim.utils.save_video(args.env_id, rgbs)
