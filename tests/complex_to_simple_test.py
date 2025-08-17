from dataclasses import dataclass
import re
import time
import json
import numpy as np
import tyro
import gymnasium as gym
import sounddevice as sd
import scipy.io.wavfile as wav
import openai
from transformers import pipeline
import robosim

# OpenAI API key and model configuration
openai.api_key = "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"
model_id = "ft:gpt-3.5-turbo-0125:personal::BM4YBi5j"

# Speech-to-text settings
SAMPLING_RATE = 16000
DURATION = 10  # seconds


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


def record_audio(duration):
    """Record audio from the microphone."""
    print(f"\n🎙️ Recording for {duration} seconds... (Speak now)")
    audio = sd.rec(
        int(SAMPLING_RATE * duration),
        samplerate=SAMPLING_RATE,
        channels=1,
        dtype="int16",
    )
    sd.wait()
    return audio


def transcribe_audio():
    """Record and transcribe audio from the microphone."""
    # Load ASR pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small")

    # Record and save temporary file
    audio = record_audio(DURATION)
    wav.write("temp.wav", SAMPLING_RATE, audio)

    # Transcribe
    print("📝 Transcribing...")
    result = asr("temp.wav")
    transcribed_text = result["text"]
    print("📢 You said:", transcribed_text)

    return transcribed_text


def format_observations(observation):
    """Format observation dictionary to a string representation."""
    obs_dict = {}
    for key, value in observation.items():
        # Convert numpy arrays to lists for JSON serialization
        if isinstance(value, np.ndarray):
            obs_dict[key] = value.tolist()
        else:
            obs_dict[key] = value

    return json.dumps(obs_dict, indent=2)


def decompose_complex_query(query, observation):
    """Break down a complex query into simpler individual queries."""
    system_message = """You are an assistant that decomposes complex robotic tasks into simpler subtasks.
Your job is to take a potentially complex instruction involving multiple cube manipulations and break it into individual simple instructions.

Requirements:
1. Each simple instruction should involve at most 2 objects (e.g., "place the red cube at the blue goal").
2. If the original instruction is already simple (involves at most 2 objects), return it unchanged as a single-item list.
3. Output must be a valid Python list of strings, each string being a simple instruction.
4. Return subtasks in the logical order they need to be executed.
5. Use the same language and terminology as the original instruction.
6. For complex queries with multiple steps, break them down in a way that ensures each step is executable independently.

Return ONLY the Python list, nothing else."""

    user_message = f"""
I have a robotic environment with the following objects and their positions:
{format_observations(observation)}

The user gave me this instruction: "{query}"

Please decompose this into a list of simple instructions if needed, with each instruction involving exactly 2 objects at a time."""

    print("\n🧩 Checking if query needs to be decomposed...")

    try:
        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",  # Using a standard model for query decomposition is sufficient
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
        )

        # Extract the response text
        response_text = response.choices[0].message.content.strip()

        # Try to parse the response as a Python list
        try:
            # Check if the response is surrounded by triple backticks
            if response_text.startswith("```python"):
                code_block = response_text.split("```")[1]
                if code_block.startswith("python"):
                    code_block = code_block[6:]
                response_text = code_block.strip()

            # Check if it's a valid Python list
            subtasks = eval(response_text)
            if not isinstance(subtasks, list):
                subtasks = [query]  # Fallback to original query

            if len(subtasks) > 1:
                print(f"📋 Decomposed into {len(subtasks)} subtasks:")
                for i, subtask in enumerate(subtasks):
                    print(f"  {i + 1}. {subtask}")
            else:
                print("📋 Query is already simple, no decomposition needed.")

            return subtasks

        except Exception as e:
            print(f"⚠️ Error parsing decomposition response: {e}")
            # Fallback to the original query if parsing fails
            return [query]

    except Exception as e:
        print(f"⚠️ Error in query decomposition: {e}")
        # Fallback to the original query if API call fails
        return [query]


def generate_llm_plan(observation, query):
    """Generate a plan using the LLM based on observations and query."""
    # Construct the user message in the specified format
    user_message = f"""
Object Positions: {{
{format_observations(observation)}
}}

Query: {query}
"""

    # Define the system message to guide the LLM
    system_message = "You are a robot task planner. You will receive a scene with 3D coordinates of the robot arm and objects. Based on the user query, return a list of actions in the format: move_hand_to([x, y, z]), close_gripper(), open_gripper(). Include step comments."

    # Get response from the LLM
    print("\n🤖 Generating plan...")
    response = openai.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
    )

    # Extract the response content (robot task list)
    response_text = response.choices[0].message.content
    print("📊 Generated Plan:")
    print(response_text)

    return response_text


def parse_plan(plan_text):
    """Parse the LLM's plan text into executable steps."""
    # Use regular expression to find all function calls
    function_calls = re.findall(
        r"(move_hand_to\(\[(.*?)\]\)|close_gripper\(\)|open_gripper\(\))", plan_text
    )

    parsed_steps = []
    for full_match, coords in function_calls:
        if "move_hand_to" in full_match:
            # Extract coordinates from the matched string
            coord_values = [float(x.strip()) for x in coords.split(",")]
            parsed_steps.append(("move_hand_to", coord_values))
        elif "close_gripper" in full_match:
            parsed_steps.append(("close_gripper", None))
        elif "open_gripper" in full_match:
            parsed_steps.append(("open_gripper", None))

    return parsed_steps


def move_hand_to_position(env, current_position, target_position):
    """Move the end effector to a specific 3D position."""
    # Calculate direction and create action
    direction = np.array(target_position) - current_position
    action = np.clip(
        5 * direction[:3], env.action_space.low[:3], env.action_space.high[:3]
    )
    return action


def close_gripper():
    """Close the gripper."""
    return np.array([0.0, 0.0, 0.0, 1.0])


def open_gripper():
    """Open the gripper."""
    return np.array([0.0, 0.0, 0.0, 0.0])


def create_action_with_gripper(position_action, gripper_state):
    """Combine position action with current gripper state."""
    full_action = np.zeros(4)
    full_action[:3] = position_action
    full_action[3] = gripper_state
    return full_action


def execute_plan(env, plan_steps):
    """Execute the parsed plan in the environment. Returns frames."""
    # Store frames if using rgb_array render mode
    rgbs = []

    # Get the current gripper state (needed for proper state tracking between plans)
    try:
        # Try to get the current gripper position from the environment
        gripper_pos = env.data.qpos[
            -2:
        ]  # Last two joint positions are usually for the gripper
        gripper_state = (
            1.0 if np.mean(gripper_pos) < 0.01 else 0.0
        )  # Closed if close to 0
    except:
        # Fallback to default open gripper if we can't get the current state
        gripper_state = 0.0

    print(
        f"🔧 Starting execution with gripper {'closed' if gripper_state > 0.5 else 'open'}"
    )

    step_count = 0
    current_plan_step = 0
    steps_in_current_action = 0
    max_steps_per_action = 50  # Maximum steps to spend on a single action

    while step_count < args.max_steps and current_plan_step < len(plan_steps):
        # Get the current action to execute
        action_type, action_params = plan_steps[current_plan_step]

        # Determine the action based on the current plan step
        if action_type == "move_hand_to":
            # Get current end effector position
            end_effector_position = env.data.geom("panda/panda/tcp_marker").xpos

            # Generate position action
            position_action = move_hand_to_position(
                env, end_effector_position, action_params
            )
            action = create_action_with_gripper(position_action, gripper_state)

            # Check if we've reached the target position (with some tolerance)
            distance = np.linalg.norm(np.array(action_params) - end_effector_position)
            if distance < 0.02 or steps_in_current_action >= max_steps_per_action:
                # Move to the next action if we're close enough or have spent too long
                current_plan_step += 1
                steps_in_current_action = 0
                print(
                    f"✅ Completed step {current_plan_step}: {action_type} {action_params}"
                )

        elif action_type == "close_gripper":
            action = close_gripper()
            gripper_state = 1.0  # Update persistent gripper state

            # Move to the next action after a few steps (gripper actions take time)
            steps_in_current_action += 1
            if steps_in_current_action >= 20:
                current_plan_step += 1
                steps_in_current_action = 0
                print(f"✅ Completed step {current_plan_step}: {action_type}")

        elif action_type == "open_gripper":
            action = open_gripper()
            gripper_state = 0.0  # Update persistent gripper state

            # Move to the next action after a few steps (gripper actions take time)
            steps_in_current_action += 1
            if steps_in_current_action >= 20:
                current_plan_step += 1
                steps_in_current_action = 0
                print(f"✅ Completed step {current_plan_step}: {action_type}")

        # Take the action in the environment
        observation, reward, terminated, truncated, info = env.step(action)

        if args.render_mode == "rgb_array":
            rgbs.append(info["rgb_array"])

        steps_in_current_action += 1
        step_count += 1

        if terminated or truncated:
            print("⚠️ Environment terminated early")
            break

    if current_plan_step >= len(plan_steps):
        print("🎉 All plan steps completed successfully!")
    else:
        print(
            f"⚠️ Plan execution stopped at step {current_plan_step + 1}/{len(plan_steps)}"
        )

    # Return recorded frames
    return rgbs, observation


def execute_complex_instruction(env, observation, user_query, all_rgbs):
    """Execute a potentially complex instruction by breaking it down into simpler steps."""
    # Decompose the complex query into simpler subtasks
    subtasks = decompose_complex_query(user_query, observation)

    # Execute each subtask sequentially
    for i, subtask in enumerate(subtasks):
        print(f'\n🔄 Executing subtask {i + 1}/{len(subtasks)}: "{subtask}"')

        # Generate a plan for this subtask
        plan_text = generate_llm_plan(observation, subtask)

        # Parse the plan into executable steps
        plan_steps = parse_plan(plan_text)
        print("\n⚡ Parsed plan steps:")
        for j, (action_type, params) in enumerate(plan_steps):
            print(f"  {j + 1}. {action_type}{' ' + str(params) if params else ''}")

        # Execute the plan
        print("\n🤖 Executing plan...")
        rgbs, observation = execute_plan(env, plan_steps)

        # Add frames to our collection
        if args.render_mode == "rgb_array" and rgbs:
            all_rgbs.extend(rgbs)

    return observation, all_rgbs


if __name__ == "__main__":
    # Parse command line args
    args = tyro.cli(Args)

    # Initialize the environment
    env = gym.make(args.env_id, render_mode=args.render_mode)

    # Reset the environment to get initial observation
    observation, info = env.reset()

    # Store all frames for the final video
    all_rgbs = []

    # Interactive loop to allow multiple instructions
    continue_episode = True

    while continue_episode:
        # Get speech command from user
        print("\nPlease speak your robot command when prompted.")
        user_query = transcribe_audio()

        # Execute the potentially complex instruction
        observation, all_rgbs = execute_complex_instruction(
            env, observation, user_query, all_rgbs
        )

        # Ask if the user wants to continue with another instruction
        user_response = (
            input("\n⏭️ Do you want to add another instruction? (y/n): ").strip().lower()
        )
        continue_episode = user_response == "y"

    # Save a video of the entire episode if using rgb_array render mode
    if args.render_mode == "rgb_array" and all_rgbs:
        print("\n📹 Saving video of the complete episode...")
        robosim.utils.save_video(args.env_id, all_rgbs)
        print("✅ Video saved!")

    # Close the environment
    env.close()
    print("\n✅ Episode completed!")
