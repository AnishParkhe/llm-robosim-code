import re

import openai

openai.api_key = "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"

# Set up your fine-tuned model ID (replace this with your actual model ID)
model_id = "ft:gpt-3.5-turbo-0125:personal::BM4YBi5j"

# Construct the user message in the specified format
user_message = """
Object Positions: {{
'red_cube': array([ 0.5  , -0.2  ,  0.515], dtype=float32), 
'green_cube': array([ 0.575, -0.2  ,  0.515], dtype=float32), 
'blue_cube': array([ 0.65 , -0.2  ,  0.515], dtype=float32), 
'yellow_cube': array([ 0.725, -0.2  ,  0.515], dtype=float32), 
'brown_cube': array([0.5  , 0.2  , 0.515], dtype=float32),
'orange_cube': array([0.575, 0.2  , 0.515], dtype=float32),
'black_cube': array([0.65 , 0.2  , 0.515], dtype=float32),
'gray_cube': array([0.725, 0.2  , 0.515], dtype=float32),
'red_goal': array([ 0.5  , -0.12 ,  0.515], dtype=float32),
'green_goal': array([ 0.575, -0.12 ,  0.515], dtype=float32),
'blue_goal': array([ 0.65 , -0.12 ,  0.515], dtype=float32),
'yellow_goal': array([ 0.725, -0.12 ,  0.515], dtype=float32),
'brown_goal': array([0.5  , 0.12 , 0.515], dtype=float32),
'orange_goal': array([0.575, 0.12 , 0.515], dtype=float32),
'black_goal': array([0.65 , 0.12 , 0.515], dtype=float32),
'gray_goal': array([0.725, 0.12 , 0.515], dtype=float32)
}}

Query: Place the blue cube at the blue goal.
"""

# Define the system message to guide the LLM
system_message = "You are a robot task planner. You will receive a scene with 3D coordinates of the robot arm and objects. Based on the user query, return a list of actions in the format: move_hand_to([x, y, z]), close_gripper(), open_gripper(). Include step comments."

# Run the test query with the updated format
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

# Use regular expression to match both move and gripper function calls
function_calls = re.findall(r"\w+\([^\)]*\)", response_text)

# Print the response
print("\n🤖 Test Response:")
print(response_text)
