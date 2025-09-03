import warnings
warnings.filterwarnings("ignore")

import argparse
import os
import torch
import shutil
from pathlib import Path

from utils import set_seed, get_speaker_embeddings_json
from audio_process import process_audio_files
from similarity import calculate_similarity_scores
from stoi import calculate_stoi_scores
from intelligibility import calculate_wer_cer
from report import save_metrics_to_file

def setup_argument_parser():
    """Setup command line argument parser."""
    parser = argparse.ArgumentParser(description='Voice model processing script')
    parser.add_argument('--input_audio_folder', type=str, default="audio/input-audio", 
                       help='Path to the input audio folder')
    parser.add_argument('--processed_audio_folder', type=str, default="audio/processed",  
                       help='Path to the processed audio folder')
    parser.add_argument('--target_speaker_folder', type=str, default="audio/VCTK-Corpus/wav48",  
                       help='Path to the target audio folder')
    parser.add_argument('--device', type=str, default="cuda", 
                       help='Device to run the model on (cuda or cpu)')
    parser.add_argument('--seed', type=int, default=42, 
                       help='Random seed for reproducibility')
    parser.add_argument('--targets', nargs='+', default=['p231', 'p334', 'p345', 'p360', 'p361', 'p362'],
                       help='List of target speakers')
    return parser

def cleanup_previous_results(args):
    """Clean up previous evaluation results."""
    processed_folder_wer = args.processed_audio_folder + "_wer"
    
    folders_to_clean = [
        args.processed_audio_folder,
        processed_folder_wer
    ]
    
    for folder in folders_to_clean:
        if os.path.exists(folder):
            print(f"Cleaning up: {folder}")
            shutil.rmtree(folder)

def main():
    """Main evaluation pipeline."""
    # Parse arguments
    parser = setup_argument_parser()
    args = parser.parse_args()

    processed_folder_wer = args.processed_audio_folder + "_wer"
    
    # Set random seed
    set_seed(args.seed)
    
    # Load model
    print("Loading voice model...")
    generator = torch.load("model.ts", weights_only=False)
    generator.to('cpu')
    
    # Get speaker embeddings
    print("Loading speaker embeddings...")
    speaker_embeddings, speaker_means, speaker_medians, speaker_stds = get_speaker_embeddings_json(args.targets, json_path="speaker_dict.json")

    # Clean up previous results
    cleanup_previous_results(args)

    # Process audio files
    print("\nProcessing audio files...")
    process_audio_files(
        generator=generator,
        targets=args.targets,
        embeddings=speaker_embeddings,
        means=speaker_means,
        stds=speaker_stds,
        medians=speaker_medians, 
        input_folder=args.input_audio_folder,
        processed_folder=args.processed_audio_folder,
        target_audio_folder=args.target_speaker_folder,
        device=args.device
    )

    # Calculate similarity scores
    print("\nCalculating similarity scores...")
    similarity_results = calculate_similarity_scores(
        processed_folder=args.processed_audio_folder,
        target_speaker_folder=args.target_speaker_folder,
        targets=args.targets
    )

    # Calculate STOI scores
    print("\nCalculating STOI scores...")
    stoi_results = calculate_stoi_scores(
        processed_folder=args.processed_audio_folder,
        targets=args.targets,
        input_audio_folder=args.input_audio_folder
    )

    # Calculate WER and CER
    print("\nCalculating WER and CER...")
    wer_cer_results = calculate_wer_cer(
        input_folder=args.input_audio_folder,
        targets=args.targets,
        processed_audio_folder=processed_folder_wer
    )
    
    # Save metrics to file
    print("\nSaving metrics to file...")
    metrics_file = save_metrics_to_file(
        args=args,
        similarity_results=similarity_results,
        stoi_results=stoi_results,
        wer_cer_results=wer_cer_results
    )
    
    print(f"\nEvaluation complete! Results saved to: {metrics_file}")

if __name__ == "__main__":
    main()
