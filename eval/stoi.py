import os
import numpy as np
import librosa
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from tqdm import tqdm
from scipy.stats import pearsonr
from torchmetrics.functional.audio.stoi import short_time_objective_intelligibility
from torchmetrics.functional.audio.pesq import perceptual_evaluation_speech_quality
from torchmetrics import PearsonCorrCoef
import torchcrepe
from torchfcpe import spawn_bundled_infer_model

try: 
    from utils import get_pitch_sub_median
except:
    from .utils import get_pitch_sub_median
    

def plot_and_save_pitch_contours(f0_orig, f0_proc, filename, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(10, 4))

    frames = np.arange(len(f0_orig))
    plt.plot(frames, f0_orig, label='Original Pitch', color='blue')
    plt.plot(frames, f0_proc, label='Processed Pitch', color='orange')

    plt.xlabel("Frame Index")
    plt.ylabel("Pitch (Hz)")
    plt.title("Pitch Contours")
    plt.legend()
    plt.grid(True)

    output_path = os.path.join(output_dir, f"{filename}_pitch.png")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def get_pitch_contour_crepe(audio_tensor, sr, hop_size, device):
    # Reshape to [batch, time]
    audio_tensor = audio_tensor[:, 6000:, :]
    audio = audio_tensor.squeeze(0).squeeze(-1).to(device)  # [T]
    audio = audio.unsqueeze(0)  # [1, T]

    # Define time resolution
    hop_length = hop_size
    f0 = torchcrepe.predict(
        audio,
        sample_rate=sr,
        hop_length=hop_length,
        fmin=40.0,
        fmax=880.0,
        model='tiny',               # or 'tiny'
        batch_size=128,
        device=device,
        return_periodicity=False,   # only pitch needed
    )
    return f0.squeeze().cpu().numpy()


def get_pitch_contour_fcpe(audio_tensor, sr, model, hop_size, device):
    f0_target_length = (audio_tensor.shape[-2] // hop_size) + 1
    f0 = model.infer(
        audio_tensor,
        sr=sr,
        decoder_mode='local_argmax',
        threshold=0.006,
        f0_min=30,
        f0_max=880,
        interp_uv=False,
        output_interp_target_length=f0_target_length,
    )
    return f0.squeeze().cpu().numpy()


def compute_f0_pcc(f0_ref, f0_deg, method="cut", subtract_median=True):

    if subtract_median:
        f0_ref = torch.from_numpy(f0_ref)
        f0_deg = torch.from_numpy(f0_deg)

        f0_ref = get_pitch_sub_median(f0_ref).numpy()
        f0_deg = get_pitch_sub_median(f0_deg).numpy()

    if method == "cut":
        min_len = min(len(f0_ref), len(f0_deg))
        f0_ref = f0_ref[:min_len]
        f0_deg = f0_deg[:min_len]
    elif method == "dtw":
        _, wp = librosa.sequence.dtw(f0_ref, f0_deg, backtrack=True)
        f0_ref = np.array([f0_ref[i] for i, _ in wp])
        f0_deg = np.array([f0_deg[j] for _, j in wp])

    # Avoid invalid correlation
    if len(f0_ref) < 2 or np.std(f0_ref) == 0 or np.std(f0_deg) == 0:
        return 0.0

    # Pearson correlation using torch
    f0_ref_tensor = torch.from_numpy(f0_ref).float()
    f0_deg_tensor = torch.from_numpy(f0_deg).float()
    return PearsonCorrCoef()(f0_ref_tensor, f0_deg_tensor).item()


def calculate_stoi_scores(processed_folder, targets, input_audio_folder):
    results = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load FCPE model once
    fcpe_model = spawn_bundled_infer_model(device=device)
    hop_size = 160
    sr = 16000

    for speaker in tqdm(targets, desc="Calculating STOI scores"):
        speaker_scores = {
            'stoi': [],
            'pesq': [],
            'pitch_corr': [],
        }

        processed_speaker_path = os.path.join(processed_folder, speaker)
        if not os.path.exists(processed_speaker_path):
            print(f"Warning: Processed folder for {speaker} not found at {processed_speaker_path}")
            continue

        processed_files = list(Path(processed_speaker_path).glob("**/*.wav"))
        if not processed_files:
            print(f"Warning: No processed files found for {speaker}")
            continue

        for processed_file in tqdm(processed_files, desc=f"Processing {speaker} files", leave=False):
            try:
                # Load audio
                filename = Path(processed_file).name
                original_path = os.path.join(input_audio_folder, filename)
                original, _ = librosa.load(str(original_path), sr=sr)
                processed, _ = librosa.load(str(processed_file), sr=sr)

                if len(processed) == 0:
                    print(f"Warning: Empty audio file {processed_file}, skipping...")
                    continue

                # Crop to same length
                min_len = min(len(original), len(processed))
                original = original[:min_len]
                processed = processed[:min_len]

                # Convert to tensor
                original_tensor = torch.tensor(original, device=device).float().unsqueeze(0).unsqueeze(-1)
                processed_tensor = torch.tensor(processed, device=device).float().unsqueeze(0).unsqueeze(-1)

                # Compute STOI & PESQ
                scores_stoi = short_time_objective_intelligibility(
                    processed_tensor.squeeze(), original_tensor.squeeze(), sr
                )
                scores_pesq = perceptual_evaluation_speech_quality(
                    processed_tensor.squeeze(), original_tensor.squeeze(), sr, 'nb'
                )

                f0_original = get_pitch_contour_crepe(original_tensor, sr, hop_size * 2, device)
                f0_processed = get_pitch_contour_crepe(processed_tensor, sr, hop_size * 2, device)

                # Trim to same length
                min_len = min(len(f0_original), len(f0_processed))
                f0_original = f0_original[:min_len]
                f0_processed = f0_processed[:min_len]

                plot_and_save_pitch_contours(
                    f0_original,
                    f0_processed,
                    filename=Path(processed_file).stem,
                    output_dir=os.path.join("pitch_plots", speaker)
                )

                corr = compute_f0_pcc(f0_original, f0_processed, method="dtw", subtract_median=True)

                speaker_scores['stoi'].append(scores_stoi.item())
                speaker_scores['pesq'].append(scores_pesq.item())
                speaker_scores['pitch_corr'].append(corr)

            except Exception as e:
                print(f"Error processing {processed_file}: {e}")

        # Aggregate
        results[speaker] = {
            'mean_stoi': np.mean(speaker_scores['stoi']) if speaker_scores['stoi'] else 0,
            'mean_pesq': np.mean(speaker_scores['pesq']) if speaker_scores['pesq'] else 0,
            'mean_pitch_corr': np.mean(speaker_scores['pitch_corr']) if speaker_scores['pitch_corr'] else 0,
        }

    return results


def print_stoi_report(stoi_results):
    print("\n===== STOI EVALUATION REPORT =====\n")

    all_stoi = []
    all_pesq = []
    all_pitch_corr = []

    for speaker, data in stoi_results.items():
        print(f"\n== Speaker: {speaker} ==")
        print(f"STOI: {data['mean_stoi']:.4f}")
        print(f"PESQ: {data['mean_pesq']:.4f}")
        print(f"Pitch Correlation: {data['mean_pitch_corr']:.4f}")

        all_stoi.append(data['mean_stoi'])
        all_pesq.append(data['mean_pesq'])
        all_pitch_corr.append(data['mean_pitch_corr'])

    print("\n== Overall Average Scores ==")
    print(f"Average STOI: {np.mean(all_stoi):.4f}")
    print(f"Average PESQ: {np.mean(all_pesq):.4f}")
    print(f"Average Pitch Correlation: {np.mean(all_pitch_corr):.4f}")

    print("\n===========================================")
