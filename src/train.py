"""
Training script for fine-tuning BLIP on Flickr8k dataset
"""

import os
import json
import argparse
from datetime import datetime
from typing import Dict, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    BlipProcessor, 
    BlipForConditionalGeneration,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm
import numpy as np

from dataset import Flickr8kDataset, create_data_loaders, collate_fn


class BLIPTrainer:
    """Trainer class for BLIP fine-tuning."""
    
    def __init__(self, 
                 model_name: str = "Salesforce/blip-image-captioning-base",
                 learning_rate: float = 5e-5,
                 weight_decay: float = 0.01,
                 warmup_steps: int = 100,
                 max_length: int = 64,
                 device: Optional[str] = None,
                 train_text_layers: int = 1):
        """
        Initialize the trainer.
        
        Args:
            model_name: Pretrained model name from Hugging Face
            learning_rate: Learning rate for optimization
            weight_decay: Weight decay for regularization
            warmup_steps: Number of warmup steps for learning rate scheduler
            max_length: Maximum sequence length for captions
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
        """
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.max_length = max_length
        self.train_text_layers = max(0, int(train_text_layers))
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Initialize model and processor
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name)

        # Memory optimizations
        try:
            # Freeze vision encoder to reduce memory
            if hasattr(self.model, 'vision_model'):
                for p in self.model.vision_model.parameters():
                    p.requires_grad = False
            # Disable cache during training
            if hasattr(self.model, 'config'):
                self.model.config.use_cache = False
            # Enable gradient checkpointing on text decoder if available
            if hasattr(self.model, 'text_decoder') and hasattr(self.model.text_decoder, 'bert') and hasattr(self.model.text_decoder.bert, 'gradient_checkpointing_enable'):
                self.model.text_decoder.bert.gradient_checkpointing_enable()
            # Reduce processor image size if possible
            try:
                if hasattr(self.processor, 'image_processor') and hasattr(self.processor.image_processor, 'size'):
                    self.processor.image_processor.size = {'height': 224, 'width': 224}
            except Exception:
                pass
        except Exception as _:
            pass

        # Freeze all text decoder, then unfreeze last K layers and LM head
        try:
            if hasattr(self.model, 'text_decoder'):
                for p in self.model.text_decoder.parameters():
                    p.requires_grad = False
                # Unfreeze last K encoder layers
                if hasattr(self.model.text_decoder, 'bert') and hasattr(self.model.text_decoder.bert, 'encoder') and hasattr(self.model.text_decoder.bert.encoder, 'layer'):
                    layers = self.model.text_decoder.bert.encoder.layer
                    k = min(self.train_text_layers, len(layers)) if len(layers) else 0
                    if k > 0:
                        for lyr in layers[-k:]:
                            for p in lyr.parameters():
                                p.requires_grad = True
                # Unfreeze LM head
                if hasattr(self.model.text_decoder, 'cls'):
                    for p in self.model.text_decoder.cls.parameters():
                        p.requires_grad = True
                # Keep layer norms trainable in the last layers (often helpful)
                if hasattr(self.model.text_decoder.bert, 'encoder') and hasattr(self.model.text_decoder.bert.encoder, 'layer'):
                    layers = self.model.text_decoder.bert.encoder.layer
                    k = min(self.train_text_layers, len(layers)) if len(layers) else 0
                    if k > 0:
                        for lyr in layers[-k:]:
                            for name, module in lyr.named_modules():
                                if 'LayerNorm' in module.__class__.__name__:
                                    for p in module.parameters():
                                        p.requires_grad = True
        except Exception:
            pass

        self.model.to(self.device)
        
        # Training state
        self.optimizer = None
        self.scheduler = None
        self.train_losses = []
        self.val_losses = []
        # AMP scaler
        self.scaler = torch.cuda.amp.GradScaler(enabled=(self.device.type == 'cuda'))
        
        print(f"Loaded model: {model_name}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Trainable parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
    
    def setup_optimization(self, num_training_steps: int):
        """Setup optimizer and learning rate scheduler."""
        # Create optimizer
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            foreach=False
        )
        
        # Create learning rate scheduler
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=num_training_steps
        )
        
        print(f"Setup optimizer with lr={self.learning_rate}, weight_decay={self.weight_decay}")
        print(f"Setup scheduler with {self.warmup_steps} warmup steps, {num_training_steps} total steps")
    
    def train_epoch(self, train_loader: DataLoader, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = len(train_loader)
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            pixel_values = batch['pixel_values'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            
            # Forward pass
            with torch.cuda.amp.autocast(enabled=(self.device.type == 'cuda')):
                outputs = self.model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=input_ids  # For language modeling loss
                )
                loss = outputs.loss
            
            # Backward pass
            self.optimizer.zero_grad()
            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                # Update parameters
                self.optimizer.step()
            
            if self.scheduler:
                self.scheduler.step()
            
            # Update metrics
            total_loss += loss.item()
            avg_loss = total_loss / (batch_idx + 1)
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{avg_loss:.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
            })
        
        avg_epoch_loss = total_loss / num_batches
        self.train_losses.append(avg_epoch_loss)
        
        return avg_epoch_loss
    
    def validate_epoch(self, val_loader: DataLoader, epoch: int) -> float:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        num_batches = len(val_loader)
        
        with torch.no_grad():
            progress_bar = tqdm(val_loader, desc=f"Validation {epoch}")
            
            for batch_idx, batch in enumerate(progress_bar):
                # Move batch to device
                pixel_values = batch['pixel_values'].to(self.device)
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # Forward pass under autocast
                with torch.cuda.amp.autocast(enabled=(self.device.type == 'cuda')):
                    outputs = self.model(
                        pixel_values=pixel_values,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=input_ids
                    )
                    loss = outputs.loss
                total_loss += loss.item()
                
                # Update progress bar
                avg_loss = total_loss / (batch_idx + 1)
                progress_bar.set_postfix({'val_loss': f'{avg_loss:.4f}'})
        
        avg_val_loss = total_loss / num_batches
        self.val_losses.append(avg_val_loss)
        
        return avg_val_loss
    
    def train(self, 
              train_loader: DataLoader,
              val_loader: DataLoader,
              num_epochs: int,
              save_dir: str,
              save_every: int = 1,
              validate_every: int = 1) -> Dict:
        """
        Main training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs to train
            save_dir: Directory to save checkpoints
            save_every: Save checkpoint every N epochs
            validate_every: Run validation every N epochs
            
        Returns:
            Training history dictionary
        """
        # Setup optimization
        num_training_steps = len(train_loader) * num_epochs
        self.setup_optimization(num_training_steps)
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Training loop
        best_val_loss = float('inf')
        training_history = {
            'train_losses': [],
            'val_losses': [],
            'epochs': []
        }
        
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Training batches per epoch: {len(train_loader)}")
        print(f"Validation batches per epoch: {len(val_loader)}")
        
        for epoch in range(1, num_epochs + 1):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch}/{num_epochs}")
            print(f"{'='*50}")
            
            # Train
            train_loss = self.train_epoch(train_loader, epoch)
            print(f"Training loss: {train_loss:.4f}")
            
            # Validate
            if epoch % validate_every == 0:
                val_loss = self.validate_epoch(val_loader, epoch)
                print(f"Validation loss: {val_loss:.4f}")
                
                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_model(os.path.join(save_dir, 'best_model'))
                    print(f"New best model saved! (val_loss: {val_loss:.4f})")
            else:
                val_loss = None
            
            # Save checkpoint
            if epoch % save_every == 0:
                checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch}')
                self.save_model(checkpoint_path)
                print(f"Checkpoint saved: {checkpoint_path}")
            
            # Update history
            training_history['train_losses'].append(train_loss)
            if val_loss is not None:
                training_history['val_losses'].append(val_loss)
            training_history['epochs'].append(epoch)
            
            # Save training history
            history_path = os.path.join(save_dir, 'training_history.json')
            with open(history_path, 'w') as f:
                json.dump(training_history, f, indent=2)
        
        # Save final model
        final_model_path = os.path.join(save_dir, 'final_model')
        self.save_model(final_model_path)
        print(f"\nTraining completed! Final model saved: {final_model_path}")
        
        return training_history
    
    def save_model(self, save_path: str):
        """Save model and processor."""
        os.makedirs(save_path, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.processor.save_pretrained(save_path)
        
        # Save training state
        state = {
            'model_name': self.model_name,
            'learning_rate': self.learning_rate,
            'weight_decay': self.weight_decay,
            'warmup_steps': self.warmup_steps,
            'max_length': self.max_length,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
        
        with open(os.path.join(save_path, 'training_state.json'), 'w') as f:
            json.dump(state, f, indent=2)
    
    def load_model(self, load_path: str):
        """Load model and processor from checkpoint."""
        self.model = BlipForConditionalGeneration.from_pretrained(load_path)
        self.processor = BlipProcessor.from_pretrained(load_path)
        self.model.to(self.device)
        
        # Load training state if available
        state_path = os.path.join(load_path, 'training_state.json')
        if os.path.exists(state_path):
            with open(state_path, 'r') as f:
                state = json.load(f)
            
            self.train_losses = state.get('train_losses', [])
            self.val_losses = state.get('val_losses', [])
            
        print(f"Model loaded from: {load_path}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Fine-tune BLIP on Flickr8k')
    parser.add_argument('--data_dir', type=str, default='/Users/soumitra/Downloads/AML_Main/flickr8k_captioning/data', 
                       help='Directory containing preprocessed data')
    parser.add_argument('--output_dir', type=str, default='/Users/soumitra/Downloads/AML_Main/flickr8k_captioning/outputs/models',
                       help='Directory to save trained models')
    parser.add_argument('--model_name', type=str, default='Salesforce/blip-image-captioning-base',
                       help='Pretrained model name')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=3,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=5e-5,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                       help='Weight decay')
    parser.add_argument('--warmup_steps', type=int, default=100,
                       help='Number of warmup steps')
    parser.add_argument('--max_length', type=int, default=128,
                       help='Maximum sequence length')
    parser.add_argument('--num_workers', type=int, default=2,
                       help='Number of data loader workers')
    parser.add_argument('--use_sample', action='store_true',
                       help='Use sample dataset for quick testing')
    parser.add_argument('--max_images', type=int, default=None,
                       help='Maximum number of images to use for training (for testing with subset)')
    parser.add_argument('--images_dir', type=str, default='/Users/soumitra/Downloads/AML_Main/flickr8k_captioning/data/Images',
                       help='Explicit path to images directory (overrides data_dir/images)')
    parser.add_argument('--device', type=str, default=None,
                       help="Device to use: 'cuda', 'cpu', or leave empty for auto")
    parser.add_argument('--train_text_layers', type=int, default=1,
                       help='Number of last transformer layers in text decoder to train (0 freezes all except LM head)')
    
    args = parser.parse_args()
    
    # Set paths
    if args.use_sample:
        train_captions_file = os.path.join(args.data_dir, 'sample_captions.json')
        val_captions_file = os.path.join(args.data_dir, 'sample_captions.json')  # Use same for quick test
        print("Using sample dataset for quick testing")
    else:
        train_captions_file = os.path.join(args.data_dir, 'train_captions.json')
        val_captions_file = os.path.join(args.data_dir, 'val_captions.json')
    
    # Resolve images directory
    if args.images_dir:
        images_dir = args.images_dir
    else:
        images_candidates = [
            os.path.join(args.data_dir, 'images'),
            os.path.join(args.data_dir, 'Images'),
        ]
        images_dir = next((p for p in images_candidates if os.path.exists(p)), images_candidates[0])
    
    # Check if files exist
    for file_path in [train_captions_file, val_captions_file]:
        if not os.path.exists(file_path):
            print(f"Error: File not found: {file_path}")
            print("Please run preprocess.py first to prepare the data")
            return
    
    if not os.path.exists(images_dir):
        print(f"Error: Images directory not found: {images_dir}")
        return
    
    # Initialize trainer
    trainer = BLIPTrainer(
        model_name=args.model_name,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_length=args.max_length,
        device=args.device,
        train_text_layers=args.train_text_layers
    )

    # CUDA status
    if trainer.device.type == 'cuda':
        try:
            print(f"CUDA available: {torch.cuda.is_available()} | Using GPU: {torch.cuda.get_device_name(0)}")
        except Exception:
            print("Using CUDA device")
    else:
        print("WARNING: Using CPU. Set --device cuda if GPU is available.")
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader = create_data_loaders(
        train_captions_file=train_captions_file,
        val_captions_file=val_captions_file,
        images_dir=images_dir,
        processor=trainer.processor,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_length=args.max_length,
        max_images=args.max_images
    )
    
    # Create output directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"blip_flickr8k_{timestamp}")
    
    # Start training
    print(f"\nStarting training...")
    print(f"Output directory: {output_dir}")
    
    training_history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.num_epochs,
        save_dir=output_dir
    )
    
    print(f"\nTraining completed successfully!")
    print(f"Models saved in: {output_dir}")
    print(f"Best validation loss: {min(training_history['val_losses']):.4f}")


if __name__ == "__main__":
    main()
