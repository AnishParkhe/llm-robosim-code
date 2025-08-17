import platform
import time

import mink
import mujoco
import numpy as np
from loop_rate_limiters import RateLimiter

from robosim.utils.utils import load_hidapi_macos


class DemoCollector:
    def __init__(
        self,
        robot_id,
        render_mode,
        model,
        data,
        configuration,
        posture_task,
        end_effector_task,
        max_iters,
        solver,
        pos_threshold,
        ori_threshold,
        tasks,
        episode_length=10_000,
    ):
        self.robot_id = robot_id
        self.episode_length = episode_length
        self.render_mode = render_mode
        self.model = model
        self.data = data
        self.configuration = configuration
        self.posture_task = posture_task
        self.end_effector_task = end_effector_task
        self.max_iters = max_iters
        self.solver = solver
        self.pos_threshold = pos_threshold
        self.ori_threshold = ori_threshold
        self.tasks = tasks
        self.episode_length = episode_length

    def check_os(self):
        # Check operating system
        current_os = platform.system()
        if current_os == "Darwin":  # macOS
            print("macOS detected! Loading hidapi")
            load_hidapi_macos()
        elif current_os == "Linux":
            print("Linux detected! No need to load hidapi")
            # Linux doesn't need special handling for hidapi
            pass
        else:
            raise RuntimeError(
                f"Unsupported operating system: {current_os}. Only macOS and Linux are supported."
            )

    def run(self):
        self.check_os()

        if self.render_mode == "dualsense":
            from pydualsense import pydualsense

            dualsense = pydualsense()
            dualsense.init()
            prev_cross_state = False

        with mujoco.viewer.launch_passive(
            model=self.model, data=self.data, show_left_ui=False, show_right_ui=False
        ) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = self.model.cam("default").id

            mujoco.mj_resetDataKeyframe(
                self.model, self.data, self.model.key("home").id
            )
            self.configuration.update(self.data.qpos)
            self.posture_task.set_target_from_configuration(self.configuration)
            mujoco.mj_forward(self.model, self.data)

            # Initialize the mocap target at the end-effector site.
            mink.move_mocap_to_frame(
                self.model,
                self.data,
                "target",
                f"{self.robot_id}/attachment_site",
                "site",
            )

            rate = RateLimiter(frequency=50.0, warn=False)

            # calculate simulation steps per control cycle
            sim_steps_per_control = int(1.0 / (50.0 * self.model.opt.timestep))

            iteration = 0
            start_time = time.time()

            while viewer.is_running() and (
                not dualsense.state.options if self.render_mode == "dualsense" else True
            ):
                # Update task target.
                T_wt = mink.SE3.from_mocap_name(self.model, self.data, "target")
                self.end_effector_task.set_target(T_wt)

                # Compute velocity and integrate into the next configuration.
                for i in range(self.max_iters):
                    vel = mink.solve_ik(
                        self.configuration, self.tasks, rate.dt, self.solver, 1e-3
                    )
                    self.configuration.integrate_inplace(vel, rate.dt)
                    err = self.end_effector_task.compute_error(self.configuration)
                    pos_achieved = np.linalg.norm(err[:3]) <= self.pos_threshold
                    ori_achieved = np.linalg.norm(err[3:]) <= self.ori_threshold
                    if pos_achieved and ori_achieved:
                        break

                self.data.ctrl[:7] = self.configuration.q[24:31]
                mujoco.mj_step(self.model, self.data, nstep=sim_steps_per_control)

                # Dualsense Controls
                if self.render_mode == "dualsense":
                    if dualsense.state.DpadUp:
                        self.data.mocap_pos[0][0] -= 0.005
                    elif dualsense.state.DpadDown:
                        self.data.mocap_pos[0][0] += 0.005
                    elif dualsense.state.DpadLeft:
                        self.data.mocap_pos[0][1] -= 0.005
                    elif dualsense.state.DpadRight:
                        self.data.mocap_pos[0][1] += 0.005
                    elif dualsense.state.L1:
                        self.data.mocap_quat[0][1] += 0.02
                    elif dualsense.state.R1:
                        self.data.mocap_quat[0][1] -= 0.02
                    elif dualsense.state.L2:
                        self.data.mocap_quat[0][0] -= 0.02
                    elif dualsense.state.R2:
                        self.data.mocap_quat[0][0] += 0.02
                    elif dualsense.state.square:
                        self.data.mocap_quat[0][3] -= 0.02
                    elif dualsense.state.circle:
                        self.data.mocap_quat[0][3] += 0.02

                    # Case 1: Handle left/right motion (prioritized)
                    if abs(dualsense.state.LX) > 7:
                        self.data.mocap_pos[0][1] += 0.005 * dualsense.state.LX / 128

                    # Case 2: Handle forward/backward motion (only if left/right is inactive)
                    if abs(dualsense.state.LY) > 7:
                        self.data.mocap_pos[0][0] += 0.005 * dualsense.state.LY / 128

                    # Case 3: Handle up/down motion (only if left/right and forward/backward are inactive)
                    if abs(dualsense.state.RY) > 7:
                        self.data.mocap_pos[0][2] -= 0.005 * dualsense.state.RY / 128

                    # Open/Close Gripper
                    if (
                        dualsense.state.cross
                        and not prev_cross_state
                        and len(self.data.ctrl) == 8
                    ):
                        self.data.ctrl[7] = 255 if self.data.ctrl[7] == 0 else 0
                        prev_cross_state = dualsense.state.cross
                    elif not dualsense.state.cross:
                        prev_cross_state = False

                # Visualize at fixed FPS.
                viewer.sync()
                rate.sleep()

                # Display the current time
                print(
                    f"Iteration: {iteration} | Time: {self.data.time:.2f} | Current Time: {(time.time() - start_time):.2f}"
                )
                iteration += 1

                if iteration == self.episode_length:
                    break

        if self.render_mode == "dualsense":
            dualsense.close()
