#!/usr/bin/env python3
"""
Generate outputs with both pretrained and finetuned models
This script creates captions for test images using both models and saves results
"""

import os
import json
import argparse
from datetime import datetime
from typing import Dict, List, Optional
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from tqdm import tqdm
import numpy as np
import mlflow

# Import evaluation metrics
try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from rouge_score import rouge_scorer
    import nltk
    nltk.download('punkt', quiet=True)
    METRICS_AVAILABLE = True
except ImportError:
    print("Warning: NLTK or rouge-score not available. Install with: pip install nltk rouge-score")
    METRICS_AVAILABLE = False


class OutputGenerator:
    """Generate captions using both pretrained and finetuned models."""
    
    def __init__(self, device: Optional[str] = None):
        """
        Initialize the output generator.
        
        Args:
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Initialize metrics
        if METRICS_AVAILABLE:
            self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
            self.smoothing = SmoothingFunction().method1
    
    def load_model(self, model_path: str) -> tuple:
        """
        Load BLIP model and processor.
        
        Args:
            model_path: Path to model directory or Hugging Face model name
            
        Returns:
            Tuple of (model, processor)
        """
        print(f"Loading model from: {model_path}")
        
        processor = BlipProcessor.from_pretrained(model_path)
        model = BlipForConditionalGeneration.from_pretrained(model_path)
        model.to(self.device)
        model.eval()
        
        return model, processor
    
    def generate_caption(self, 
                        image_path: str, 
                        model: BlipForConditionalGeneration, 
                        processor: BlipProcessor,
                        max_length: int = 50,
                        num_beams: int = 5,
                        temperature: float = 1.0) -> str:
        """
        Generate caption for a single image.
        
        Args:
            image_path: Path to image file
            model: BLIP model
            processor: BLIP processor
            max_length: Maximum caption length
            num_beams: Number of beams for beam search
            temperature: Sampling temperature
            
        Returns:
            Generated caption text
        """
        try:
            # Load and process image
            image = Image.open(image_path).convert("RGB")
            inputs = processor(image, return_tensors="pt").to(self.device)
            
            # Generate caption
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_length=max_length,
                    num_beams=num_beams,
                    temperature=temperature,
                    do_sample=False,
                    early_stopping=True
                )
            
            # Decode caption
            caption = processor.decode(outputs[0], skip_special_tokens=True)
            
            return caption.strip()
            
        except Exception as e:
            print(f"Error generating caption for {image_path}: {e}")
            return "Error generating caption"
    
    def generate_captions_for_dataset(self,
                                    images_dir: str,
                                    model: BlipForConditionalGeneration,
                                    processor: BlipProcessor,
                                    image_names: Optional[List[str]] = None,
                                    max_length: int = 50,
                                    num_beams: int = 5) -> Dict[str, str]:
        """
        Generate captions for a dataset of images.
        
        Args:
            images_dir: Directory containing images
            model: BLIP model
            processor: BLIP processor
            image_names: Optional list of specific images to process
            max_length: Maximum caption length
            num_beams: Number of beams for beam search
            
        Returns:
            Dictionary mapping image names to generated captions
        """
        # Get list of images to process
        if image_names is None:
            valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
            image_names = [
                f for f in os.listdir(images_dir)
                if os.path.splitext(f.lower())[1] in valid_extensions
            ]
        
        print(f"Generating captions for {len(image_names)} images...")
        
        generated_captions = {}
        
        # Generate captions with progress bar
        for img_name in tqdm(image_names, desc="Generating captions"):
            img_path = os.path.join(images_dir, img_name)
            if os.path.exists(img_path):
                caption = self.generate_caption(
                    img_path, model, processor, max_length, num_beams
                )
                generated_captions[img_name] = caption
        
        return generated_captions
    
    def calculate_metrics(self, 
                        generated_captions: Dict[str, str],
                        reference_captions: Dict[str, List[str]]) -> Dict[str, float]:
        """
        Calculate evaluation metrics for generated captions.
        
        Args:
            generated_captions: Dictionary of image_name -> generated_caption
            reference_captions: Dictionary of image_name -> list_of_reference_captions
            
        Returns:
            Dictionary of evaluation metrics
        """
        if not METRICS_AVAILABLE:
            print("Warning: Evaluation metrics not available")
            return {}
        
        print("Calculating evaluation metrics...")
        
        bleu_scores = []
        rouge1_scores = []
        rouge2_scores = []
        rougeL_scores = []
        
        # Calculate metrics for each image
        for img_name in tqdm(generated_captions.keys(), desc="Evaluating"):
            if img_name in reference_captions:
                generated = generated_captions[img_name]
                references = reference_captions[img_name]
                
                # BLEU score
                reference_tokens = [caption.split() for caption in references]
                generated_tokens = generated.split()
                
                try:
                    bleu = sentence_bleu(
                        reference_tokens, 
                        generated_tokens, 
                        smoothing_function=self.smoothing
                    )
                    bleu_scores.append(bleu)
                except:
                    bleu_scores.append(0.0)
                
                # ROUGE scores
                max_scores = {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
                for ref_caption in references:
                    scores = self.rouge_scorer.score(ref_caption, generated)
                    for metric in max_scores:
                        max_scores[metric] = max(max_scores[metric], scores[metric].fmeasure)
                
                rouge1_scores.append(max_scores['rouge1'])
                rouge2_scores.append(max_scores['rouge2'])
                rougeL_scores.append(max_scores['rougeL'])
        
        # Calculate average scores
        metrics = {
            'bleu': np.mean(bleu_scores) if bleu_scores else 0.0,
            'rouge1': np.mean(rouge1_scores) if rouge1_scores else 0.0,
            'rouge2': np.mean(rouge2_scores) if rouge2_scores else 0.0,
            'rougeL': np.mean(rougeL_scores) if rougeL_scores else 0.0,
            'num_evaluated': len(bleu_scores)
        }
        
        return metrics
    
    def generate_comparison_outputs(self,
                                  pretrained_model_path: str,
                                  finetuned_model_path: str,
                                  test_captions_file: str,
                                  images_dir: str,
                                  output_dir: str,
                                  max_images: Optional[int] = None) -> Dict:
        """
        Generate outputs with both pretrained and finetuned models.
        
        Args:
            pretrained_model_path: Path to pretrained model
            finetuned_model_path: Path to finetuned model
            test_captions_file: Path to test captions JSON
            images_dir: Directory containing images
            output_dir: Directory to save results
            max_images: Maximum number of images to process
            
        Returns:
            Comparison results dictionary
        """
        # Load test captions
        with open(test_captions_file, 'r', encoding='utf-8') as f:
            reference_captions = json.load(f)
        
        # Limit images if specified
        if max_images is not None:
            image_names = list(reference_captions.keys())[:max_images]
            reference_captions = {name: reference_captions[name] for name in image_names}
        else:
            image_names = list(reference_captions.keys())
        
        print(f"Processing {len(image_names)} images")
        
        # Create output directories
        os.makedirs(output_dir, exist_ok=True)
        pretrained_dir = os.path.join(output_dir, 'pretrained_outputs')
        finetuned_dir = os.path.join(output_dir, 'finetuned_outputs')
        os.makedirs(pretrained_dir, exist_ok=True)
        os.makedirs(finetuned_dir, exist_ok=True)
        
        # Load pretrained model
        print("\n" + "="*50)
        print("GENERATING CAPTIONS WITH PRETRAINED MODEL")
        print("="*50)
        pretrained_model, pretrained_processor = self.load_model(pretrained_model_path)
        
        # Generate captions with pretrained model
        pretrained_captions = self.generate_captions_for_dataset(
            images_dir, pretrained_model, pretrained_processor, image_names
        )
        
        # Save pretrained captions
        with open(os.path.join(pretrained_dir, 'generated_captions.json'), 'w') as f:
            json.dump(pretrained_captions, f, indent=2)
        
        # Evaluate pretrained model
        pretrained_metrics = self.calculate_metrics(pretrained_captions, reference_captions)
        
        # Clear memory
        del pretrained_model, pretrained_processor
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        # Load finetuned model
        print("\n" + "="*50)
        print("GENERATING CAPTIONS WITH FINETUNED MODEL")
        print("="*50)
        finetuned_model, finetuned_processor = self.load_model(finetuned_model_path)
        
        # Generate captions with finetuned model
        finetuned_captions = self.generate_captions_for_dataset(
            images_dir, finetuned_model, finetuned_processor, image_names
        )
        
        # Save finetuned captions
        with open(os.path.join(finetuned_dir, 'generated_captions.json'), 'w') as f:
            json.dump(finetuned_captions, f, indent=2)
        
        # Evaluate finetuned model
        finetuned_metrics = self.calculate_metrics(finetuned_captions, reference_captions)
        
        # Create comparison results
        comparison_results = {
            'pretrained_metrics': pretrained_metrics,
            'finetuned_metrics': finetuned_metrics,
            'improvement': {},
            'sample_comparisons': []
        }
        
        # Calculate improvements
        for metric in pretrained_metrics:
            if metric != 'num_evaluated':
                pretrained_score = pretrained_metrics[metric]
                finetuned_score = finetuned_metrics[metric]
                improvement = finetuned_score - pretrained_score
                improvement_pct = (improvement / pretrained_score * 100) if pretrained_score > 0 else 0
                comparison_results['improvement'][metric] = {
                    'absolute': improvement,
                    'percentage': improvement_pct
                }
        
        # Create sample comparisons
        sample_images = list(image_names)[:10]  # Show first 10 images
        for img_name in sample_images:
            if img_name in pretrained_captions and img_name in finetuned_captions:
                comparison_results['sample_comparisons'].append({
                    'image': img_name,
                    'reference_captions': reference_captions[img_name],
                    'pretrained_caption': pretrained_captions[img_name],
                    'finetuned_caption': finetuned_captions[img_name]
                })
        
        # Save comparison results
        with open(os.path.join(output_dir, 'comparison_results.json'), 'w') as f:
            json.dump(comparison_results, f, indent=2)
        
        # Print results
        self.print_comparison_results(comparison_results)
        
        return comparison_results
    
    def print_comparison_results(self, results: Dict):
        """Print comparison results in a formatted way."""
        print("\n" + "="*60)
        print("OUTPUT GENERATION RESULTS")
        print("="*60)
        
        pretrained = results['pretrained_metrics']
        finetuned = results['finetuned_metrics']
        improvements = results['improvement']
        
        print(f"\nPretrained Model Performance:")
        for metric, score in pretrained.items():
            if metric != 'num_evaluated':
                print(f"  {metric.upper()}: {score:.4f}")
        
        print(f"\nFinetuned Model Performance:")
        for metric, score in finetuned.items():
            if metric != 'num_evaluated':
                print(f"  {metric.upper()}: {score:.4f}")
        
        print(f"\nImprovements:")
        for metric, improvement in improvements.items():
            abs_imp = improvement['absolute']
            pct_imp = improvement['percentage']
            direction = "↑" if abs_imp > 0 else "↓" if abs_imp < 0 else "="
            print(f"  {metric.upper()}: {abs_imp:+.4f} ({pct_imp:+.1f}%) {direction}")
        
        print(f"\nSample Comparisons:")
        for i, sample in enumerate(results['sample_comparisons'][:3]):
            print(f"\n  Image {i+1}: {sample['image']}")
            print(f"    Reference: {sample['reference_captions'][0]}")
            print(f"    Pretrained:  {sample['pretrained_caption']}")
            print(f"    Finetuned: {sample['finetuned_caption']}")


def main():
    """Main function to generate outputs."""
    parser = argparse.ArgumentParser(description='Generate outputs with pretrained and finetuned models')
    parser.add_argument('--data_dir', type=str, default='/Users/soumitra/Downloads/AML_Main/flickr8k_captioning/data',
                       help='Directory containing preprocessed data')
    parser.add_argument('--output_dir', type=str, default='/Users/soumitra/Downloads/AML_Main/flickr8k_captioning/outputs',
                       help='Directory to save output results')
    parser.add_argument('--pretrained_model', type=str, default='Salesforce/blip-image-captioning-base',
                       help='Pretrained model path or name')
    parser.add_argument('--finetuned_model', type=str, required=True,
                       help='Path to finetuned model')
    parser.add_argument('--max_images', type=int, default=50,
                       help='Maximum number of images to process')
    parser.add_argument('--use_sample', action='store_true',
                       help='Use sample dataset for quick testing')
    
    args = parser.parse_args()
    
    # Set paths
    if args.use_sample:
        test_captions_file = os.path.join(args.data_dir, 'sample_captions.json')
        print("Using sample dataset for output generation")
    else:
        test_captions_file = os.path.join(args.data_dir, 'test_captions.json')
    
    images_dir = os.path.join(args.data_dir, 'Images')
    
    # Check if files exist
    if not os.path.exists(test_captions_file):
        print(f"Error: Test captions file not found: {test_captions_file}")
        print("Please run preprocess.py first to prepare the data")
        return
    
    if not os.path.exists(images_dir):
        print(f"Error: Images directory not found: {images_dir}")
        return
    
    if not os.path.exists(args.finetuned_model):
        print(f"Error: Finetuned model not found: {args.finetuned_model}")
        return
    
    # Initialize generator
    generator = OutputGenerator()
    
    # Generate outputs
    results = generator.generate_comparison_outputs(
        pretrained_model_path=args.pretrained_model,
        finetuned_model_path=args.finetuned_model,
        test_captions_file=test_captions_file,
        images_dir=images_dir,
        output_dir=args.output_dir,
        max_images=args.max_images
    )

    # Log to MLflow (offline)
    try:
        mlflow.set_tracking_uri('sqlite:///mlruns.db')
        mlflow.set_experiment('offline-inference')
        with mlflow.start_run(run_name='generate_outputs'):
            mlflow.log_params({
                'task': 'generate_outputs',
                'pretrained_model': args.pretrained_model,
                'finetuned_model': args.finetuned_model,
                'max_images': args.max_images or -1,
                'device': str(generator.device)
            })
            for prefix, metrics in [('pretrained', results.get('pretrained_metrics', {})),
                                    ('finetuned', results.get('finetuned_metrics', {}))]:
                for k, v in metrics.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(f'{prefix}_{k}', float(v))
            # Log artifacts
            mlflow.log_dict(results, 'comparison_results_mlflow.json')
            comp_path = os.path.join(args.output_dir, 'comparison_results.json')
            if os.path.exists(comp_path):
                mlflow.log_artifact(comp_path)
            pre_caps = os.path.join(args.output_dir, 'pretrained_outputs', 'generated_captions.json')
            fin_caps = os.path.join(args.output_dir, 'finetuned_outputs', 'generated_captions.json')
            if os.path.exists(pre_caps):
                mlflow.log_artifact(pre_caps)
            if os.path.exists(fin_caps):
                mlflow.log_artifact(fin_caps)
    except Exception as e:
        print(f"MLflow logging skipped: {e}")
    
    print(f"\nOutput generation completed! Results saved in: {args.output_dir}")
    print(f"Pretrained outputs: {os.path.join(args.output_dir, 'pretrained_outputs')}")
    print(f"Finetuned outputs: {os.path.join(args.output_dir, 'finetuned_outputs')}")


if __name__ == "__main__":
    main()
