#!/usr/bin/env python3
"""
Evaluate model predictions against gold standard.
"""

import argparse
import pandas as pd
from pathlib import Path

from semantic_similarity.utils.evaluation import evaluate_predictions, compare_models


def evaluate_model(predictions_path, gold_standard_path, verbose=True):
    """
    Evaluate predictions against gold standard.
    
    Args:
        predictions_path: Path to predictions CSV
        gold_standard_path: Path to gold standard CSV
        verbose: Print detailed results
        
    Returns:
        dict: Evaluation metrics
    """
    if verbose:
        print("="*70)
        print("MODEL EVALUATION")
        print("="*70)
        print(f"\nPredictions: {predictions_path}")
        print(f"Gold Standard: {gold_standard_path}")
    
    # Evaluate
    metrics = evaluate_predictions(predictions_path, gold_standard_path)
    
    if verbose:
        print("\nResults:")
        print("-"*70)
        print(f"Spearman Correlation: {metrics['spearman_correlation']:.4f}")
        print(f"  p-value: {metrics['spearman_p_value']:.4e}")
        print(f"\nPearson Correlation:  {metrics['pearson_correlation']:.4f}")
        print(f"  p-value: {metrics['pearson_p_value']:.4e}")
        print(f"\nMean Absolute Error:  {metrics['mae']:.4f}")
        print(f"Mean Squared Error:   {metrics['mse']:.4f}")
        print(f"\nSamples evaluated: {metrics['n_samples']}")
        print("="*70)
    
    return metrics


def compare_multiple_models(predictions_paths, gold_standard_path, model_names=None):
    """
    Compare multiple model predictions.
    
    Args:
        predictions_paths: List of prediction file paths
        gold_standard_path: Path to gold standard
        model_names: Optional list of model names
        
    Returns:
        DataFrame with comparison results
    """
    if model_names is None:
        model_names = [Path(p).stem for p in predictions_paths]
    
    results = {}
    
    print("="*70)
    print("MODEL COMPARISON")
    print("="*70)
    
    for name, pred_path in zip(model_names, predictions_paths):
        print(f"\nEvaluating {name}...")
        metrics = evaluate_predictions(pred_path, gold_standard_path)
        results[name] = metrics
    
    # Create comparison DataFrame
    comparison = compare_models(results)
    
    print("\n" + "="*70)
    print("COMPARISON RESULTS")
    print("="*70)
    print(comparison[['spearman_correlation', 'pearson_correlation', 'mae']].to_string())
    print("="*70)
    
    return comparison


def main():
    parser = argparse.ArgumentParser(description='Evaluate semantic similarity predictions')
    parser.add_argument('predictions', type=str,
                       help='Path to predictions CSV (or multiple paths for comparison)')
    parser.add_argument('--gold', type=str, required=True,
                       help='Path to gold standard CSV')
    parser.add_argument('--compare', type=str, nargs='+',
                       help='Additional prediction files for comparison')
    parser.add_argument('--names', type=str, nargs='+',
                       help='Model names for comparison')
    parser.add_argument('--output', type=str, default=None,
                       help='Save comparison results to CSV')
    
    args = parser.parse_args()
    
    if args.compare:
        # Compare multiple models
        all_paths = [args.predictions] + args.compare
        comparison = compare_multiple_models(
            all_paths,
            args.gold,
            args.names
        )
        
        if args.output:
            comparison.to_csv(args.output)
            print(f"\nComparison saved to: {args.output}")
    else:
        # Single model evaluation
        evaluate_model(args.predictions, args.gold)


if __name__ == '__main__':
    main()
