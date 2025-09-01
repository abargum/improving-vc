"""
Generate comprehensive evaluation reports with all metrics.
"""
import os
import datetime
import random
import string

def calculate_overall_metrics(similarity_results, stoi_results, wer_cer_results):

    overall_metrics = {}
    
    # Similarity metrics
    if similarity_results:
        avg_similarities = [data['average_similarity'] for speaker, data in similarity_results.items() 
                           if speaker != 'cross_speaker_similarity']
        if avg_similarities:
            overall_metrics['overall_similarity'] = sum(avg_similarities) / len(avg_similarities)

    if stoi_results:
        all_stoi = [data['mean_stoi'] for data in stoi_results.values()]
        all_pesq = [data['mean_pesq'] for data in stoi_results.values()]
        all_f0 = [data['mean_pitch_corr'] for data in stoi_results.values()]
        
        if all_stoi:
            overall_metrics['overall_stoi'] = sum(all_stoi) / len(all_stoi)
            overall_metrics['overall_pesq'] = sum(all_pesq) / len(all_pesq)
            overall_metrics['overall_f0'] = sum(all_f0) / len(all_f0)
    
    # WER/CER metrics
    if wer_cer_results:
        all_wers = [data['mean_wer'] for data in wer_cer_results.values()]
        all_cers = [data['mean_cer'] for data in wer_cer_results.values()]

        all_corpus_wers = [data['corpus_wer'] for data in wer_cer_results.values()]
        all_corpus_cers = [data['corpus_cer'] for data in wer_cer_results.values()]
        
        if all_wers:
            overall_metrics['overall_wer'] = sum(all_wers) / len(all_wers)
        if all_cers:
            overall_metrics['overall_cer'] = sum(all_cers) / len(all_cers)
        if all_corpus_wers:
            overall_metrics['corpus_wer'] = sum(all_corpus_wers) / len(all_corpus_wers)
        if all_corpus_cers:
            overall_metrics['corpus_cer'] = sum(all_corpus_cers) / len(all_corpus_cers)
    
    return overall_metrics

def write_similarity_metrics(f, similarity_results):
    """Write similarity metrics to file."""
    f.write("=== VOICE SIMILARITY METRICS ===\n")
    for speaker, data in similarity_results.items():
        if speaker != 'cross_speaker_similarity':
            f.write(f"\nSpeaker: {speaker}\n")
            f.write(f"Average similarity score: {data['average_similarity']:.4f}\n")
            
            # Add top 3 and bottom 3 files if there are enough samples
            if len(data['individual_scores']) >= 6:
                f.write("\nTop 3 most similar files:\n")
                for i, (filename, score) in enumerate(data['individual_scores'][:3]):
                    f.write(f"{i+1}. {filename}: {score:.4f}\n")
                
                f.write("\nBottom 3 least similar files:\n")
                for i, (filename, score) in enumerate(data['individual_scores'][-3:]):
                    f.write(f"{i+1}. {filename}: {score:.4f}\n")

def write_stoi_metrics(f, stoi_results):
    """Write STOI metrics to file."""
    f.write("\n\n=== STOI METRICS ===\n")
    
    for speaker, data in stoi_results.items():
        f.write(f"\nSpeaker: {speaker}\n")
        f.write(f"STOI (Short-Time Objective Intelligibility): {data['mean_stoi']:.4f}\n")
        f.write(f"PESQ (Perceptual Evaluation of Speech Quality): {data['mean_pesq']:.4f}\n")
        f.write(f"F0 PCC (Person Correlation Coefficient): {data['mean_pitch_corr']:.4f}\n")

def write_wer_cer_metrics(f, wer_cer_results):
    """Write WER/CER metrics to file."""
    f.write("\n\n=== WORD ERROR RATE (WER) AND CHARACTER ERROR RATE (CER) METRICS ===\n")
    
    for speaker, data in wer_cer_results.items():
        f.write(f"\nSpeaker: {speaker}\n")
        f.write(f"Mean WER: {data['mean_wer']:.4f}\n")
        f.write(f"Mean CER: {data['mean_cer']:.4f}\n")
        f.write(f"Corpus WER: {data['corpus_wer']:.4f}\n")
        f.write(f"Corpus CER: {data['corpus_cer']:.4f}\n")
        f.write(f"Min WER: {data['min_wer']:.4f}\n")
        f.write(f"Max WER: {data['max_wer']:.4f}\n")
        f.write(f"Min CER: {data['min_cer']:.4f}\n")
        f.write(f"Max CER: {data['max_cer']:.4f}\n")
        f.write(f"Files evaluated: {data['file_count']}\n")

def write_overall_summary(f, overall_metrics):
    """Write overall summary metrics to file."""
    f.write("\n\n=== OVERALL METRICS SUMMARY ===\n")
    
    if 'overall_similarity' in overall_metrics:
        f.write(f"Overall Average Voice Similarity: {overall_metrics['overall_similarity']:.4f}\n")

    if 'overall_stoi' in overall_metrics:
        f.write(f"Overall Average STOI: {overall_metrics['overall_stoi']:.4f}\n")
        f.write(f"Overall Average PESQ: {overall_metrics['overall_pesq']:.4f}\n")
        f.write(f"Overall Average F0 PCC: {overall_metrics['overall_f0']:.4f}\n")
    
    if 'overall_wer' in overall_metrics:
        f.write(f"Overall Average WER: {overall_metrics['overall_wer']:.4f}\n")
    
    if 'overall_cer' in overall_metrics:
        f.write(f"Overall Average CER: {overall_metrics['overall_cer']:.4f}\n")

    if 'corpus_wer' in overall_metrics:
        f.write(f"Overall Corpus WER: {overall_metrics['corpus_wer']:.4f}\n")
    
    if 'corpus_cer' in overall_metrics:
        f.write(f"Overall Corpus CER: {overall_metrics['corpus_cer']:.4f}\n")

def save_metrics_to_file(args, similarity_results, stoi_results, wer_cer_results=None):
    # Extract model name from the model path
    model_name = os.path.basename("icassp_export")

    data_path = args.input_audio_folder.rstrip('/')  # Remove trailing slash if present
    
    # Create metrics folder next to processed audio folder
    base_dir = os.path.dirname(args.processed_audio_folder)
    metrics_folder = os.path.join(base_dir, "metrics")
    os.makedirs(metrics_folder, exist_ok=True)
    
    # Create metrics file path
    chars = string.ascii_letters + string.digits  # A-Z, a-z, 0-9
    random_chars = ''.join(random.choices(chars, k=4))
    metrics_file = os.path.join(metrics_folder, f"{model_name}_evaluation_report_{random_chars}.txt")
    
    # Current datetime
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Calculate overall metrics
    overall_metrics = calculate_overall_metrics(similarity_results, stoi_results, wer_cer_results)
    
    # Write metrics to file
    with open(metrics_file, 'w') as f:
        # Header
        f.write(f"=== VOICE MODEL EVALUATION REPORT: {model_name} ===\n")
        f.write(f"Evaluation date: {now}\n")
        f.write(f"Data path: {data_path}\n")
        f.write(f"Target speakers: {', '.join(args.targets)}\n")
        f.write(f"Device used: {args.device}\n")
        f.write(f"Random seed: {args.seed}\n\n")
        
        # Write individual metric sections
        if similarity_results:
            write_similarity_metrics(f, similarity_results)

        if stoi_results:
            write_stoi_metrics(f, stoi_results)
        
        if wer_cer_results:
            write_wer_cer_metrics(f, wer_cer_results)
        
        # Write overall summary
        write_overall_summary(f, overall_metrics)
        
        f.write("\n=== END OF EVALUATION REPORT ===\n")
    
    print(f"\nComprehensive evaluation report saved to: {metrics_file}")
    
    # Print summary to console
    print("\n=== EVALUATION SUMMARY ===")
    for key, value in overall_metrics.items():
        metric_name = key.replace('overall_', '').replace('_', ' ').title()
        print(f"{metric_name}: {value:.4f}")
    
    return metrics_file