# Improving Model Expressivity and Speaker Matching in Low-Latency Voice Conversion

This repository contains the accompanying code for the paper: Improving Model Expressivity and Speaker Matching in Low-Latency Voice Conversion.
Due to ethical considerations we do not open source training nor model code. Rather we provide a Torchscript export, a conversion demonstration script and evaluation scripts for reproducibility.

## Setup Instructions
### 1. Create a Conda Environment

It is recommended to use **Python 3.9**:

```bash
conda create -n l-rt-vc python=3.9
conda activate l-rt-vc
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Retrieve Target Files
```bash
bash ./download_datasets.sh
```

## Reproduce Results

One can create metrics from the included subset of the test-set used in the paper ([input audio folder](audio/input-audio/)).
Change the arguments to match your desired input and target audio folders as well as targets to convert to.
```bash
python eval/metrics.py --target_speaker_folder audio/VCTK-Corpus/wav48 --device cpu
```

## Demonstration

To render audio and test the model please see the [demo notebook](demo.ipynb).

