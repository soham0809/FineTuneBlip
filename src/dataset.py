"""
PyTorch Dataset class for Flickr8k image captioning
"""

import os
import json
import random
from typing import Dict, List, Optional, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np


class Flickr8kDataset(Dataset):
    """
    PyTorch Dataset for Flickr8k image captioning.
    """
    
    def __init__(self, 
                 captions_file: str,
                 images_dir: str, 
                 processor,
                 max_length: int = 128,
                 transform=None,
                 max_images: Optional[int] = None):
        """
        Initialize the dataset.
        
        Args:
            captions_file: Path to JSON file containing captions
            images_dir: Directory containing images
            processor: BLIP processor for tokenization
            max_length: Maximum sequence length for captions
            transform: Optional image transforms
            max_images: Optional maximum number of images to use
        """
        self.images_dir = images_dir
        self.processor = processor
        self.max_length = max_length
        self.transform = transform
        
        # Load captions
        with open(captions_file, 'r', encoding='utf-8') as f:
            self.captions_dict = json.load(f)
        
        # Create list of (image_name, caption) pairs
        self.data = []
        for img_name, captions in self.captions_dict.items():
            for caption in captions:
                self.data.append((img_name, caption))
        
        # Limit number of images if specified
        if max_images is not None and max_images < len(self.captions_dict):
            # Get unique image names and limit them
            unique_images = list(set([item[0] for item in self.data]))
            limited_images = unique_images[:max_images]
            
            # Filter data to only include limited images
            self.data = [item for item in self.data if item[0] in limited_images]
            
            print(f"Limited to {max_images} images: {len(self.data)} image-caption pairs")
        else:
            print(f"Loaded {len(self.data)} image-caption pairs from {len(self.captions_dict)} images")
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single item from the dataset.
        
        Args:
            idx: Index of the item
            
        Returns:
            Dictionary containing processed image and text data
        """
        img_name, caption = self.data[idx]
        img_path = os.path.join(self.images_dir, img_name)
        
        # Load and process image
        try:
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a blank image if loading fails
            image = Image.new('RGB', (224, 224), color='white')
        
        # Process image and text with BLIP processor
        encoding = self.processor(
            images=image,
            text=caption,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length
        )
        
        # Squeeze to remove batch dimension added by processor
        item = {}
        for key, value in encoding.items():
            if isinstance(value, torch.Tensor):
                item[key] = value.squeeze(0)
            else:
                item[key] = value
        
        # Add metadata
        item['image_name'] = img_name
        item['caption_text'] = caption
        
        return item


class Flickr8kInferenceDataset(Dataset):
    """
    Dataset for inference (generating captions for images without ground truth).
    """
    
    def __init__(self, 
                 images_dir: str,
                 processor,
                 image_names: Optional[List[str]] = None,
                 transform=None):
        """
        Initialize inference dataset.
        
        Args:
            images_dir: Directory containing images
            processor: BLIP processor
            image_names: Optional list of specific image names to use
            transform: Optional image transforms
        """
        self.images_dir = images_dir
        self.processor = processor
        self.transform = transform
        
        # Get list of images
        if image_names is not None:
            self.image_names = image_names
        else:
            # Get all images in directory
            valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
            self.image_names = [
                f for f in os.listdir(images_dir)
                if os.path.splitext(f.lower())[1] in valid_extensions
            ]
        
        print(f"Loaded {len(self.image_names)} images for inference")
    
    def __len__(self) -> int:
        return len(self.image_names)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single image for inference."""
        img_name = self.image_names[idx]
        img_path = os.path.join(self.images_dir, img_name)
        
        # Load and process image
        try:
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = Image.new('RGB', (224, 224), color='white')
        
        # Process image only (no text for inference)
        encoding = self.processor(
            images=image,
            return_tensors="pt"
        )
        
        # Squeeze batch dimension
        item = {}
        for key, value in encoding.items():
            if isinstance(value, torch.Tensor):
                item[key] = value.squeeze(0)
            else:
                item[key] = value
        
        item['image_name'] = img_name
        
        return item


def create_data_loaders(train_captions_file: str,
                       val_captions_file: str,
                       images_dir: str,
                       processor,
                       batch_size: int = 8,
                       num_workers: int = 2,
                       max_length: int = 128,
                       max_images: Optional[int] = None) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders.
    
    Args:
        train_captions_file: Path to training captions JSON
        val_captions_file: Path to validation captions JSON
        images_dir: Directory containing images
        processor: BLIP processor
        batch_size: Batch size for data loaders
        num_workers: Number of worker processes
        max_length: Maximum sequence length
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    
    # Create datasets
    train_dataset = Flickr8kDataset(
        captions_file=train_captions_file,
        images_dir=images_dir,
        processor=processor,
        max_length=max_length,
        max_images=max_images
    )
    
    val_dataset = Flickr8kDataset(
        captions_file=val_captions_file,
        images_dir=images_dir,
        processor=processor,
        max_length=max_length,
        max_images=max_images
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )
    
    return train_loader, val_loader


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for batching.
    
    Args:
        batch: List of dataset items
        
    Returns:
        Batched data dictionary
    """
    # Stack tensors
    pixel_values = torch.stack([item['pixel_values'] for item in batch])
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    
    # Collect metadata
    image_names = [item['image_name'] for item in batch]
    caption_texts = [item['caption_text'] for item in batch]
    
    return {
        'pixel_values': pixel_values,
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'image_names': image_names,
        'caption_texts': caption_texts
    }


def test_dataset():
    """Test function to verify dataset loading."""
    import sys
    import os
    
    # Add src to path
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    
    from transformers import BlipProcessor
    
    # Initialize processor
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    
    # Test paths for Mac M1 setup
    data_dir = '/Users/soumitra/Downloads/AML_Main/flickr8k_captioning/data'
    
    sample_captions_file = os.path.join(data_dir, 'sample_captions.json')
    images_dir = os.path.join(data_dir, 'Images')
    
    if not os.path.exists(sample_captions_file):
        print(f"Sample captions file not found: {sample_captions_file}")
        print("Please run preprocess.py first")
        return
    
    # Create dataset
    dataset = Flickr8kDataset(
        captions_file=sample_captions_file,
        images_dir=images_dir,
        processor=processor
    )
    
    # Test loading a few items
    print(f"Dataset size: {len(dataset)}")
    
    for i in range(min(3, len(dataset))):
        item = dataset[i]
        print(f"\nItem {i}:")
        print(f"  Image: {item['image_name']}")
        print(f"  Caption: {item['caption_text']}")
        print(f"  Pixel values shape: {item['pixel_values'].shape}")
        print(f"  Input IDs shape: {item['input_ids'].shape}")
        print(f"  Attention mask shape: {item['attention_mask'].shape}")
    
    # Test data loader
    loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate_fn)
    
    for batch in loader:
        print(f"\nBatch shapes:")
        print(f"  Pixel values: {batch['pixel_values'].shape}")
        print(f"  Input IDs: {batch['input_ids'].shape}")
        print(f"  Attention mask: {batch['attention_mask'].shape}")
        print(f"  Batch size: {len(batch['image_names'])}")
        break
    
    print("\nDataset test completed successfully!")


if __name__ == "__main__":
    test_dataset()
