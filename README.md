# CSCI 544 Final Project

## Installation

1. Download [conda-forge installer](https://conda-forge.org/download/) and complete the installation instructions
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), a faster alternative to `pip`
3. Create and activate a virtual environment:

```bash
mamba create -n csci544 python=3.11
mamba activate csci544
```

4. Install Speech-to-Text dependencies:

```bash
cd modules
uv pip install -r requirements.txt
```

5. Install Robot Simulator:

```bash
cd ../robosim
uv pip install -e .

# Verify Installation
python -c "import robosim"
```

## Getting Started

We have 3 tests in the `tests` directory.

1. Simple Test: You can provide a single instruction at a time for either "Pick and Place" or "Stacking" of objects
2. Complex to Simple Test: You can provide a complex instruction which is decomposed into simple instructions for "Pick and Place" or "Stacking" of objects
3. Live Test: Creates a live window of the environment which you can speak to and provide complex instructions for "Pick and Place" or "Stacking"

## Dataset
The dataset used to finetune the large language model is in [this repository](https://github.com/AnishParkhe/language-instructed-robot-arm)
