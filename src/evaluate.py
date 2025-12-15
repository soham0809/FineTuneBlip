"""
Evaluation script for comparing BLIP performance before and after fine-tuning
"""

import os
import json
import argparse
from typing import Dict, List, Tuple, Optional
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from tqdm import tqdm
import numpy as np
from collections import defaultdict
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

from dataset import Flickr8kInferenceDataset


class BLIPEvaluator:
    """Evaluator for BLIP image captioning models."""
    
    def __init__(self, device: Optional[str] = None):
        """
        Initialize evaluator.
        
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
        
    def load_model(self, model_path: str) -> Tuple[BlipForConditionalGeneration, BlipProcessor]:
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
    
    def calculate_bleu_score(self, 
                           reference_captions: List[str], 
                           generated_caption: str) -> float:
        """
        Calculate BLEU score for a single image.
        
        Args:
            reference_captions: List of reference captions
            generated_caption: Generated caption
            
        Returns:
            BLEU score
        """
        if not METRICS_AVAILABLE:
            return 0.0
        
        # Tokenize captions
        reference_tokens = [caption.split() for caption in reference_captions]
        generated_tokens = generated_caption.split()
        
        # Calculate BLEU score
        try:
            bleu_score = sentence_bleu(
                reference_tokens, 
                generated_tokens, 
                smoothing_function=self.smoothing
            )
            return bleu_score
        except:
            return 0.0
    
    def calculate_rouge_scores(self, 
                             reference_captions: List[str], 
                             generated_caption: str) -> Dict[str, float]:
        """
        Calculate ROUGE scores for a single image.
        
        Args:
            reference_captions: List of reference captions
            generated_caption: Generated caption
            
        Returns:
            Dictionary of ROUGE scores
        """
        if not METRICS_AVAILABLE:
            return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
        
        # Calculate ROUGE against each reference and take the maximum
        max_scores = {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
        
        for ref_caption in reference_captions:
            scores = self.rouge_scorer.score(ref_caption, generated_caption)
            for metric in max_scores:
                max_scores[metric] = max(max_scores[metric], scores[metric].fmeasure)
        
        return max_scores
    
    def evaluate_captions(self,
                         generated_captions: Dict[str, str],
                         reference_captions: Dict[str, List[str]]) -> Dict[str, float]:
        """
        Evaluate generated captions against references.
        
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
                bleu = self.calculate_bleu_score(references, generated)
                bleu_scores.append(bleu)
                
                # ROUGE scores
                rouge_scores = self.calculate_rouge_scores(references, generated)
                rouge1_scores.append(rouge_scores['rouge1'])
                rouge2_scores.append(rouge_scores['rouge2'])
                rougeL_scores.append(rouge_scores['rougeL'])
        
        # Calculate average scores
        metrics = {
            'bleu': np.mean(bleu_scores) if bleu_scores else 0.0,
            'rouge1': np.mean(rouge1_scores) if rouge1_scores else 0.0,
            'rouge2': np.mean(rouge2_scores) if rouge2_scores else 0.0,
            'rougeL': np.mean(rougeL_scores) if rougeL_scores else 0.0,
            'num_evaluated': len(bleu_scores)
        }
        
        return metrics
    
    def compare_models(self,
                      original_model_path: str,
                      finetuned_model_path: str,
                      test_captions_file: str,
                      images_dir: str,
                      output_dir: str,
                      max_images: Optional[int] = None) -> Dict:
        """
        Compare original and fine-tuned models.
        
        Args:
            original_model_path: Path to original model
            finetuned_model_path: Path to fine-tuned model
            test_captions_file: Path to test captions JSON
            images_dir: Directory containing images
            output_dir: Directory to save results
            max_images: Maximum number of images to evaluate (for quick testing)
            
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
        
        print(f"Evaluating on {len(image_names)} images")
        
        # Create output directories
        os.makedirs(output_dir, exist_ok=True)
        before_dir = os.path.join(output_dir, 'before_finetune')
        after_dir = os.path.join(output_dir, 'after_finetune')
        os.makedirs(before_dir, exist_ok=True)
        os.makedirs(after_dir, exist_ok=True)
        
        # Load models
        print("\n" + "="*50)
        print("EVALUATING ORIGINAL MODEL")
        print("="*50)
        original_model, original_processor = self.load_model(original_model_path)
        
        # Generate captions with original model
        original_captions = self.generate_captions_for_dataset(
            images_dir, original_model, original_processor, image_names
        )
        
        # Save original captions
        with open(os.path.join(before_dir, 'generated_captions.json'), 'w') as f:
            json.dump(original_captions, f, indent=2)
        
        # Evaluate original model
        original_metrics = self.evaluate_captions(original_captions, reference_captions)
        
        # Clear memory
        del original_model, original_processor
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        print("\n" + "="*50)
        print("EVALUATING FINE-TUNED MODEL")
        print("="*50)
        finetuned_model, finetuned_processor = self.load_model(finetuned_model_path)
        
        # Generate captions with fine-tuned model
        finetuned_captions = self.generate_captions_for_dataset(
            images_dir, finetuned_model, finetuned_processor, image_names
        )
        
        # Save fine-tuned captions
        with open(os.path.join(after_dir, 'generated_captions.json'), 'w') as f:
            json.dump(finetuned_captions, f, indent=2)
        
        # Evaluate fine-tuned model
        finetuned_metrics = self.evaluate_captions(finetuned_captions, reference_captions)
        
        # Create comparison results
        comparison_results = {
            'original_metrics': original_metrics,
            'finetuned_metrics': finetuned_metrics,
            'improvement': {},
            'sample_comparisons': []
        }
        
        # Calculate improvements
        for metric in original_metrics:
            if metric != 'num_evaluated':
                original_score = original_metrics[metric]
                finetuned_score = finetuned_metrics[metric]
                improvement = finetuned_score - original_score
                improvement_pct = (improvement / original_score * 100) if original_score > 0 else 0
                comparison_results['improvement'][metric] = {
                    'absolute': improvement,
                    'percentage': improvement_pct
                }
        
        # Create sample comparisons
        sample_images = list(image_names)[:10]  # Show first 10 images
        for img_name in sample_images:
            if img_name in original_captions and img_name in finetuned_captions:
                comparison_results['sample_comparisons'].append({
                    'image': img_name,
                    'reference_captions': reference_captions[img_name],
                    'original_caption': original_captions[img_name],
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
        print("COMPARISON RESULTS")
        print("="*60)
        
        original = results['original_metrics']
        finetuned = results['finetuned_metrics']
        improvements = results['improvement']
        
        print(f"\nOriginal Model Performance:")
        for metric, score in original.items():
            if metric != 'num_evaluated':
                print(f"  {metric.upper()}: {score:.4f}")
        
        print(f"\nFine-tuned Model Performance:")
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
            print(f"    Original:  {sample['original_caption']}")
            print(f"    Fine-tuned: {sample['finetuned_caption']}")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate BLIP models before and after fine-tuning')
    parser.add_argument('--data_dir', type=str, default='/Users/soumitra/Downloads/AML_Main/flickr8k_captioning/data',
                       help='Directory containing preprocessed data')
    parser.add_argument('--output_dir', type=str, default='/Users/soumitra/Downloads/AML_Main/flickr8k_captioning/outputs',
                       help='Directory to save evaluation results')
    parser.add_argument('--original_model', type=str, default='Salesforce/blip-image-captioning-base',
                       help='Original model path or name')
    parser.add_argument('--finetuned_model', type=str, required=True,
                       help='Path to fine-tuned model')
    parser.add_argument('--max_images', type=int, default=None,
                       help='Maximum number of images to evaluate (for quick testing)')
    parser.add_argument('--use_sample', action='store_true',
                       help='Use sample dataset for quick testing')
    
    args = parser.parse_args()
    
    # Set paths
    if args.use_sample:
        test_captions_file = os.path.join(args.data_dir, 'sample_captions.json')
        print("Using sample dataset for evaluation")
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
        print(f"Error: Fine-tuned model not found: {args.finetuned_model}")
        return
    
    # Initialize evaluator
    evaluator = BLIPEvaluator()
    
    # Run comparison
    results = evaluator.compare_models(
        original_model_path=args.original_model,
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
        with mlflow.start_run(run_name='evaluate'):
            mlflow.log_params({
                'task': 'evaluate',
                'original_model': args.original_model,
                'finetuned_model': args.finetuned_model,
                'max_images': args.max_images or -1,
                'device': str(evaluator.device)
            })
            for prefix, metrics in [('original', results.get('original_metrics', {})),
                                    ('finetuned', results.get('finetuned_metrics', {}))]:
                for k, v in metrics.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(f'{prefix}_{k}', float(v))
            mlflow.log_dict(results, 'evaluation_results_mlflow.json')
            comp_path = os.path.join(args.output_dir, 'comparison_results.json')
            if os.path.exists(comp_path):
                mlflow.log_artifact(comp_path)
    except Exception as e:
        print(f"MLflow logging skipped: {e}")
    
    print(f"\nEvaluation completed! Results saved in: {args.output_dir}")


if __name__ == "__main__":
    main()
