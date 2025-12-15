"""
Utility functions for Flickr8k image captioning project
"""

import os
import json
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import pandas as pd


def check_gpu_memory():
    """Check and print GPU memory information."""
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        print(f"GPU Device: {torch.cuda.get_device_name(device)}")
        print(f"Total Memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.1f} GB")
        print(f"Allocated Memory: {torch.cuda.memory_allocated(device) / 1e9:.2f} GB")
        print(f"Cached Memory: {torch.cuda.memory_reserved(device) / 1e9:.2f} GB")
        print(f"Free Memory: {(torch.cuda.get_device_properties(device).total_memory - torch.cuda.memory_reserved(device)) / 1e9:.2f} GB")
    else:
        print("CUDA not available")


def clear_gpu_memory():
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("GPU memory cache cleared")


def count_parameters(model):
    """Count total and trainable parameters in a model."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {total_params - trainable_params:,}")
    
    return total_params, trainable_params


def plot_training_history(history_file: str, save_path: Optional[str] = None):
    """
    Plot training history from JSON file.
    
    Args:
        history_file: Path to training history JSON file
        save_path: Optional path to save the plot
    """
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    epochs = history['epochs']
    train_losses = history['train_losses']
    val_losses = history.get('val_losses', [])
    
    plt.figure(figsize=(10, 6))
    
    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    if val_losses:
        # Validation might not be recorded for every epoch
        val_epochs = epochs[:len(val_losses)]
        plt.plot(val_epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training History')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved: {save_path}")
    
    plt.show()


def visualize_sample_predictions(images_dir: str,
                               captions_dict: Dict[str, str],
                               reference_captions: Dict[str, List[str]],
                               num_samples: int = 6,
                               save_path: Optional[str] = None):
    """
    Visualize sample predictions with images and captions.
    
    Args:
        images_dir: Directory containing images
        captions_dict: Dictionary of image_name -> generated_caption
        reference_captions: Dictionary of image_name -> list_of_reference_captions
        num_samples: Number of samples to visualize
        save_path: Optional path to save the plot
    """
    # Select random samples
    image_names = list(captions_dict.keys())[:num_samples]
    
    # Create subplot grid
    cols = 2
    rows = (num_samples + 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for i, img_name in enumerate(image_names):
        row = i // cols
        col = i % cols
        ax = axes[row, col]
        
        # Load and display image
        img_path = os.path.join(images_dir, img_name)
        if os.path.exists(img_path):
            image = Image.open(img_path).convert("RGB")
            ax.imshow(image)
        
        # Set title with captions
        generated = captions_dict[img_name]
        reference = reference_captions.get(img_name, ["No reference"])[0]
        
        title = f"Generated: {generated}\nReference: {reference}"
        ax.set_title(title, fontsize=10, wrap=True)
        ax.axis('off')
    
    # Hide unused subplots
    for i in range(num_samples, rows * cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Sample predictions plot saved: {save_path}")
    
    plt.show()


def create_metrics_comparison_plot(comparison_results: Dict, save_path: Optional[str] = None):
    """
    Create a bar plot comparing metrics before and after fine-tuning.
    
    Args:
        comparison_results: Results from model comparison
        save_path: Optional path to save the plot
    """
    original_metrics = comparison_results['original_metrics']
    finetuned_metrics = comparison_results['finetuned_metrics']
    
    # Prepare data for plotting
    metrics = ['bleu', 'rouge1', 'rouge2', 'rougeL']
    original_scores = [original_metrics.get(m, 0) for m in metrics]
    finetuned_scores = [finetuned_metrics.get(m, 0) for m in metrics]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars1 = ax.bar(x - width/2, original_scores, width, label='Original Model', alpha=0.8)
    bars2 = ax.bar(x + width/2, finetuned_scores, width, label='Fine-tuned Model', alpha=0.8)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom',
                       fontsize=9)
    
    ax.set_xlabel('Metrics')
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in metrics])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Metrics comparison plot saved: {save_path}")
    
    plt.show()


def analyze_caption_lengths(captions_dict: Dict[str, List[str]]) -> Dict:
    """
    Analyze caption length statistics.
    
    Args:
        captions_dict: Dictionary of image_name -> list_of_captions
        
    Returns:
        Dictionary with length statistics
    """
    all_lengths = []
    
    for captions in captions_dict.values():
        for caption in captions:
            all_lengths.append(len(caption.split()))
    
    stats = {
        'mean_length': np.mean(all_lengths),
        'median_length': np.median(all_lengths),
        'std_length': np.std(all_lengths),
        'min_length': np.min(all_lengths),
        'max_length': np.max(all_lengths),
        'total_captions': len(all_lengths)
    }
    
    return stats


def plot_caption_length_distribution(captions_dict: Dict[str, List[str]], 
                                   save_path: Optional[str] = None):
    """
    Plot distribution of caption lengths.
    
    Args:
        captions_dict: Dictionary of image_name -> list_of_captions
        save_path: Optional path to save the plot
    """
    all_lengths = []
    
    for captions in captions_dict.values():
        for caption in captions:
            all_lengths.append(len(caption.split()))
    
    plt.figure(figsize=(10, 6))
    
    plt.hist(all_lengths, bins=30, alpha=0.7, edgecolor='black')
    plt.axvline(np.mean(all_lengths), color='red', linestyle='--', 
                label=f'Mean: {np.mean(all_lengths):.1f}')
    plt.axvline(np.median(all_lengths), color='green', linestyle='--', 
                label=f'Median: {np.median(all_lengths):.1f}')
    
    plt.xlabel('Caption Length (words)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Caption Lengths')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Caption length distribution plot saved: {save_path}")
    
    plt.show()


def create_dataset_summary(data_dir: str) -> Dict:
    """
    Create a summary of the dataset.
    
    Args:
        data_dir: Directory containing dataset files
        
    Returns:
        Dictionary with dataset summary
    """
    summary = {}
    
    # Check for caption files
    caption_files = ['train_captions.json', 'val_captions.json', 'test_captions.json', 'sample_captions.json']
    
    for file_name in caption_files:
        file_path = os.path.join(data_dir, file_name)
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                captions = json.load(f)
            
            split_name = file_name.replace('_captions.json', '')
            summary[split_name] = {
                'num_images': len(captions),
                'total_captions': sum(len(caps) for caps in captions.values()),
                'avg_captions_per_image': np.mean([len(caps) for caps in captions.values()]),
                'length_stats': analyze_caption_lengths(captions)
            }
    
    # Check images directory
    images_dir = os.path.join(data_dir, 'images')
    if os.path.exists(images_dir):
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        image_files = [f for f in os.listdir(images_dir) 
                      if os.path.splitext(f.lower())[1] in valid_extensions]
        summary['images'] = {
            'total_images': len(image_files),
            'directory_size_mb': get_directory_size(images_dir) / (1024 * 1024)
        }
    
    return summary


def get_directory_size(directory: str) -> int:
    """Get total size of directory in bytes."""
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(directory):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            if os.path.exists(filepath):
                total_size += os.path.getsize(filepath)
    return total_size


def print_dataset_summary(summary: Dict):
    """Print dataset summary in a formatted way."""
    print("="*60)
    print("DATASET SUMMARY")
    print("="*60)
    
    for split_name, split_info in summary.items():
        if split_name == 'images':
            print(f"\nImages:")
            print(f"  Total images: {split_info['total_images']:,}")
            print(f"  Directory size: {split_info['directory_size_mb']:.1f} MB")
        else:
            print(f"\n{split_name.title()} Split:")
            print(f"  Images: {split_info['num_images']:,}")
            print(f"  Total captions: {split_info['total_captions']:,}")
            print(f"  Avg captions per image: {split_info['avg_captions_per_image']:.1f}")
            
            length_stats = split_info['length_stats']
            print(f"  Caption length (words):")
            print(f"    Mean: {length_stats['mean_length']:.1f}")
            print(f"    Median: {length_stats['median_length']:.1f}")
            print(f"    Range: {length_stats['min_length']}-{length_stats['max_length']}")


def save_model_info(model, processor, save_path: str):
    """
    Save model information to a text file.
    
    Args:
        model: The model to analyze
        processor: The processor used with the model
        save_path: Path to save the information
    """
    with open(save_path, 'w') as f:
        f.write("MODEL INFORMATION\n")
        f.write("="*50 + "\n\n")
        
        # Model architecture
        f.write("Model Architecture:\n")
        f.write(str(model) + "\n\n")
        
        # Parameter counts
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        f.write("Parameter Counts:\n")
        f.write(f"  Total parameters: {total_params:,}\n")
        f.write(f"  Trainable parameters: {trainable_params:,}\n")
        f.write(f"  Non-trainable parameters: {total_params - trainable_params:,}\n\n")
        
        # Processor info
        f.write("Processor Information:\n")
        f.write(f"  Processor type: {type(processor).__name__}\n")
        if hasattr(processor, 'tokenizer'):
            f.write(f"  Tokenizer vocab size: {len(processor.tokenizer)}\n")
        if hasattr(processor, 'image_processor'):
            f.write(f"  Image processor: {type(processor.image_processor).__name__}\n")
    
    print(f"Model information saved: {save_path}")


def create_quick_test_script():
    """Create a quick test script for the project."""
    script_content = '''#!/usr/bin/env python3
"""
Quick test script for Flickr8k captioning project
"""

import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocess import main as preprocess_main
from src.dataset import test_dataset
from src.utils import check_gpu_memory, create_dataset_summary, print_dataset_summary

def main():
    print("="*60)
    print("FLICKR8K CAPTIONING PROJECT - QUICK TEST")
    print("="*60)
    
    # Check GPU
    print("\\n1. Checking GPU availability...")
    check_gpu_memory()
    
    # Check data directory
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    print(f"\\n2. Checking data directory: {data_dir}")
    
    if not os.path.exists(data_dir):
        print("❌ Data directory not found!")
        return
    
    # Check for required files
    required_files = ['Flickr8k.token.txt']
    images_dir = os.path.join(data_dir, 'images')
    
    missing_files = []
    for file_name in required_files:
        if not os.path.exists(os.path.join(data_dir, file_name)):
            missing_files.append(file_name)
    
    if not os.path.exists(images_dir):
        missing_files.append('images/ directory')
    
    if missing_files:
        print("❌ Missing required files:")
        for file_name in missing_files:
            print(f"   - {file_name}")
        print("\\nPlease download Flickr8k dataset and place files in data/ directory")
        return
    
    print("✅ Required files found!")
    
    # Test preprocessing
    print("\\n3. Testing preprocessing...")
    try:
        # Check if already preprocessed
        if os.path.exists(os.path.join(data_dir, 'sample_captions.json')):
            print("✅ Preprocessed files already exist")
        else:
            print("Running preprocessing...")
            preprocess_main()
            print("✅ Preprocessing completed")
    except Exception as e:
        print(f"❌ Preprocessing failed: {e}")
        return
    
    # Test dataset loading
    print("\\n4. Testing dataset loading...")
    try:
        test_dataset()
        print("✅ Dataset loading test passed")
    except Exception as e:
        print(f"❌ Dataset loading failed: {e}")
        return
    
    # Show dataset summary
    print("\\n5. Dataset summary:")
    try:
        summary = create_dataset_summary(data_dir)
        print_dataset_summary(summary)
    except Exception as e:
        print(f"❌ Failed to create summary: {e}")
    
    print("\\n" + "="*60)
    print("✅ ALL TESTS PASSED! Ready to start training.")
    print("="*60)
    
    print("\\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Start training: python src/train.py --use_sample --num_epochs 2")
    print("3. Evaluate results: python src/evaluate.py --use_sample --finetuned_model outputs/models/[model_dir]/best_model")

if __name__ == "__main__":
    main()
'''
    
    return script_content


# Create the quick test script
def create_project_scripts(base_dir: str):
    """Create additional project scripts."""
    
    # Quick test script
    test_script = create_quick_test_script()
    test_script_path = os.path.join(base_dir, 'quick_test.py')
    
    with open(test_script_path, 'w') as f:
        f.write(test_script)
    
    print(f"Created quick test script: {test_script_path}")
    
    # Setup script
    setup_script = '''#!/usr/bin/env python3
"""
Setup script for Flickr8k captioning project
"""

import os
import subprocess
import sys

def install_requirements():
    """Install required packages."""
    print("Installing requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False
    return True

def setup_directories():
    """Ensure all directories exist."""
    dirs = [
        'data/images',
        'outputs/before_finetune',
        'outputs/after_finetune', 
        'outputs/models',
        'notebooks'
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"✅ Created directory: {dir_path}")

def main():
    print("="*60)
    print("FLICKR8K CAPTIONING PROJECT SETUP")
    print("="*60)
    
    # Setup directories
    print("\\n1. Setting up directories...")
    setup_directories()
    
    # Install requirements
    print("\\n2. Installing requirements...")
    if not install_requirements():
        return
    
    print("\\n" + "="*60)
    print("✅ SETUP COMPLETED!")
    print("="*60)
    
    print("\\nNext steps:")
    print("1. Download Flickr8k dataset")
    print("2. Place Flickr8k.token.txt in data/")
    print("3. Place images in data/images/")
    print("4. Run: python quick_test.py")

if __name__ == "__main__":
    main()
'''
    
    setup_script_path = os.path.join(base_dir, 'setup.py')
    with open(setup_script_path, 'w') as f:
        f.write(setup_script)
    
    print(f"Created setup script: {setup_script_path}")


if __name__ == "__main__":
    # Example usage
    print("Utility functions for Flickr8k captioning project")
    check_gpu_memory()
