import ctypes
import os
import time
from typing import Tuple

import mediapy as media
import mujoco


def save_video(
    video_name: str, frames: list = None, video_dir: str = "videos", fps: int = 50
):
    """Save a video of the environment."""
    # Define the directory
    video_dir = "videos"
    os.makedirs(video_dir, exist_ok=True)  # Create the directory if it doesn't exist

    # Save the video in the "videos" directory
    video_path = os.path.join(video_dir, f"{video_name}.mp4")
    media.write_video(video_path, frames, fps=fps)
    print(f"Video saved at: {video_path}")


def load_hidapi_macos():
    hidapi_path = "/opt/homebrew/lib/libhidapi.dylib"
    ctypes.CDLL(hidapi_path)

    # Optionally, add to environment temporarily
    os.environ["DYLD_LIBRARY_PATH"] = "/opt/homebrew/lib:" + os.environ.get(
        "DYLD_LIBRARY_PATH", ""
    )


def load_model(path: str) -> Tuple[mujoco.MjModel, mujoco.MjData]:
    """Load a MuJoCo model and data."""
    # Create the model and data instances for MuJoCo
    model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)

    return model, data


def visualize(model: mujoco.MjModel, data: mujoco.MjData):
    """Visualize a MuJoCo model using MuJoCo's Passive Viewer."""
    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Initialize viewer to "default" camera
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = model.cam("default").id

        while viewer.is_running():
            step_start = time.time()

            # mj_step can be replaced with code that also evaluates
            # a policy and applies a control signal before stepping the physics
            mujoco.mj_step(model, data)

            # Pick up changes to the physics state, apply perturbations, update options from GUI.
            viewer.sync()

            # Rudimentary time keeping, will drift relative to wall clock
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
