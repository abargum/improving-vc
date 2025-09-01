import random
import numpy as np
import torch
import sys
import os
import os
import json

import pickle
import torch
import torch.nn as nn

# Add root directory to path for imports
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, root_dir)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # Set seed for CPU
    torch.cuda.manual_seed(seed)  # Set seed for CUDA
    torch.cuda.manual_seed_all(seed)  # Set seed for all CUDA devices
    torch.backends.cudnn.deterministic = True  # Ensures deterministic behavior on GPU
    torch.backends.cudnn.benchmark = False  # Disable optimizations for non-deterministic algorithms
    print(f"Random seed {seed} has been set for reproducibility.")


def get_speaker_embeddings_json(targets, json_path='speaker_dict.json'):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Speaker embedding JSON not found at: {json_path}")
    
    with open(json_path, 'r') as f:
        speaker_dict = json.load(f)

    emb_list = nn.ParameterList()
    one_emb_list = nn.ParameterList()
    f0_mean_list = []
    f0_median_list = []
    f0_std_list = []
    

    for speaker in targets:
        if speaker not in speaker_dict:
            raise KeyError(f"Speaker '{speaker}' not found in speaker dictionary. "
                           f"Available speakers: {list(speaker_dict.keys())}")
        
        stats = speaker_dict[speaker]

        try:
            emb = torch.tensor(stats['avg_emb'], dtype=torch.float32).unsqueeze(0)
            emb_list.append(nn.Parameter(emb))
            one_emb = torch.tensor(stats['one_emb'], dtype=torch.float32).unsqueeze(0)
            one_emb_list.append(nn.Parameter(one_emb))

            f0_mean_list.append(stats['f0_mean'])
            f0_median_list.append(stats['f0_median'])
            f0_std_list.append(stats['f0_std'])

        except KeyError as e:
            raise KeyError(f"Missing required field in speaker '{speaker}': {e}")

    return emb_list, f0_mean_list, f0_median_list, f0_std_list


def get_cents(f0_hz):
    voiced_f0 = f0_hz[f0_hz != 0]
    return 1200 * np.log2(voiced_f0 / 440)


def get_pitch_sub_median(f0_hz):
    f0_cent = get_cents(f0_hz)
    return f0_cent - np.median(f0_cent)