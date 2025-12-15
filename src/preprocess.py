"""
Flickr8k Dataset Preprocessing Script
Handles loading and cleaning of Flickr8k captions and images
"""

import os
import json
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple
import re


def load_flickr8k_captions(caption_file: str, images_dir: str) -> Dict[str, List[str]]:
    """
    Load and parse Flickr8k captions from the token file.
    
    Args:
        caption_file: Path to Flickr8k.token.txt file
        images_dir: Path to directory containing images
        
    Returns:
        Dictionary mapping image filenames to list of captions
    """
    captions = defaultdict(list)
    
    if not os.path.exists(caption_file):
        raise FileNotFoundError(f"Caption file not found: {caption_file}")
    
    with open(caption_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Detect format: CSV (image,caption) vs Flickr8k.token.txt (img#n\tcaption)
    first_nonempty = next((ln.strip() for ln in lines if ln.strip()), "")
    is_csv = False
    if first_nonempty:
        ln_lower = first_nonempty.lower()
        if ln_lower.startswith('image,caption'):
            is_csv = True
        elif ('\t' not in first_nonempty) and (',' in first_nonempty) and ('#' not in first_nonempty):
            # Likely CSV with image,caption
            is_csv = True
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        try:
            if is_csv:
                # Skip header if present
                if line.lower().startswith('image,caption'):
                    continue
                parts = line.split(',', 1)
                if len(parts) != 2:
                    continue
                img_name, caption = parts[0].strip(), parts[1].strip()
            else:
                # Flickr8k.token.txt format: img#n\tcaption
                parts = line.split('\t', 1)
                if len(parts) != 2:
                    continue
                img_id, caption = parts
                img_name = img_id.split('#')[0]
            
            # Clean caption
            caption = clean_caption(caption)
            
            # Only add if image exists
            img_path = os.path.join(images_dir, img_name)
            if os.path.exists(img_path):
                captions[img_name].append(caption)
        except Exception as e:
            print(f"Error processing line: {line[:50]}... Error: {e}")
            continue
    
    # Convert defaultdict to regular dict
    captions = dict(captions)
    
    print(f"Loaded {len(captions)} images with captions")
    print(f"Total captions: {sum(len(caps) for caps in captions.values())}")
    
    return captions


def clean_caption(caption: str) -> str:
    """
    Clean and normalize caption text.
    
    Args:
        caption: Raw caption text
        
    Returns:
        Cleaned caption text
    """
    # Convert to lowercase
    caption = caption.lower().strip()
    
    # Remove extra whitespace
    caption = re.sub(r'\s+', ' ', caption)
    
    # Remove special characters but keep basic punctuation
    caption = re.sub(r'[^\w\s\.\,\!\?]', '', caption)
    
    # Ensure caption ends with period if no punctuation
    if caption and caption[-1] not in '.!?':
        caption += '.'
    
    return caption


def split_dataset(captions: Dict[str, List[str]], 
                 train_ratio: float = 0.8, 
                 val_ratio: float = 0.1) -> Tuple[Dict, Dict, Dict]:
    """
    Split dataset into train/validation/test sets.
    
    Args:
        captions: Dictionary of image->captions mapping
        train_ratio: Fraction for training set
        val_ratio: Fraction for validation set (rest goes to test)
        
    Returns:
        Tuple of (train_captions, val_captions, test_captions)
    """
    import random
    
    # Get list of image names
    image_names = list(captions.keys())
    random.shuffle(image_names)
    
    # Calculate split indices
    n_total = len(image_names)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    # Split image names
    train_names = image_names[:n_train]
    val_names = image_names[n_train:n_train + n_val]
    test_names = image_names[n_train + n_val:]
    
    # Create split dictionaries
    train_captions = {name: captions[name] for name in train_names}
    val_captions = {name: captions[name] for name in val_names}
    test_captions = {name: captions[name] for name in test_names}
    
    print(f"Dataset split:")
    print(f"  Train: {len(train_captions)} images")
    print(f"  Validation: {len(val_captions)} images")
    print(f"  Test: {len(test_captions)} images")
    
    return train_captions, val_captions, test_captions


def save_captions_json(captions: Dict[str, List[str]], output_path: str):
    """Save captions dictionary to JSON file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(captions, f, indent=2, ensure_ascii=False)
    print(f"Saved captions to {output_path}")


def create_sample_dataset(captions: Dict[str, List[str]], 
                         images_dir: str, 
                         n_samples: int = 100) -> Dict[str, List[str]]:
    """
    Create a smaller sample dataset for quick testing.
    
    Args:
        captions: Full captions dictionary
        images_dir: Path to images directory
        n_samples: Number of images to sample
        
    Returns:
        Sampled captions dictionary
    """
    import random
    
    # Get available images
    available_images = [img for img in captions.keys() 
                       if os.path.exists(os.path.join(images_dir, img))]
    
    # Sample random images
    if len(available_images) > n_samples:
        sampled_images = random.sample(available_images, n_samples)
    else:
        sampled_images = available_images
    
    # Create sample dictionary
    sample_captions = {img: captions[img] for img in sampled_images}
    
    print(f"Created sample dataset with {len(sample_captions)} images")
    return sample_captions


def main():
    """Main preprocessing function."""
    # Set paths for Mac M1 setup
    data_dir = '/Users/soumitra/Downloads/AML_Main/flickr8k_captioning/data'
    
    # Resolve captions file: support either Flickr8k.token.txt or captions.txt
    caption_candidates = [
        os.path.join(data_dir, 'Flickr8k.token.txt'),
        os.path.join(data_dir, 'captions.txt'),
    ]
    caption_file = next((p for p in caption_candidates if os.path.exists(p)), None)
    
    # Resolve images dir: support data/images or data/Images
    images_candidates = [
        os.path.join(data_dir, 'images'),
        os.path.join(data_dir, 'Images'),
    ]
    images_dir = next((p for p in images_candidates if os.path.exists(p)), images_candidates[0])
    
    print("Starting Flickr8k preprocessing...")
    print(f"Looking for captions at: {caption_file or 'NOT FOUND'}")
    print(f"Looking for images at: {images_dir}")
    
    # Check if files exist
    if not caption_file:
        print("ERROR: Caption file not found. Expected one of:")
        for p in caption_candidates:
            print(f"  - {p}")
        print("Place the captions file in the data/ directory")
        return
    
    if not os.path.exists(images_dir):
        print("ERROR: Images directory not found. Expected one of:")
        for p in images_candidates:
            print(f"  - {p}")
        print("Please create the images directory and place Flickr8k images there")
        return
    
    # Load captions
    try:
        captions = load_flickr8k_captions(caption_file, images_dir)
        
        if not captions:
            print("No valid captions found. Please check your data setup.")
            return
        
        # Split dataset
        train_captions, val_captions, test_captions = split_dataset(captions)
        
        # Save splits
        save_captions_json(train_captions, os.path.join(data_dir, 'train_captions.json'))
        save_captions_json(val_captions, os.path.join(data_dir, 'val_captions.json'))
        save_captions_json(test_captions, os.path.join(data_dir, 'test_captions.json'))
        
        # Create sample dataset for quick testing
        sample_captions = create_sample_dataset(captions, images_dir, n_samples=50)
        save_captions_json(sample_captions, os.path.join(data_dir, 'sample_captions.json'))
        
        print("\nPreprocessing completed successfully!")
        print("Generated files:")
        print("  - train_captions.json")
        print("  - val_captions.json") 
        print("  - test_captions.json")
        print("  - sample_captions.json (50 images for quick testing)")
        
    except Exception as e:
        print(f"Error during preprocessing: {e}")
        raise


if __name__ == "__main__":
    main()
