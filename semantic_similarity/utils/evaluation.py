"""
Evaluation metrics and performance analysis.
"""

import pandas as pd
import numpy as np
from scipy.stats import spearmanr, pearsonr


def calculate_metrics(predictions, gold_standard):
    """
    Calculate correlation metrics between predictions and gold standard.
    
    Args:
        predictions: Array or Series of predicted similarities
        gold_standard: Array or Series of true similarities
        
    Returns:
        dict: Metrics including Spearman and Pearson correlations
    """
    # Remove any NaN values
    mask = ~(np.isnan(predictions) | np.isnan(gold_standard))
    pred_clean = np.array(predictions)[mask]
    gold_clean = np.array(gold_standard)[mask]
    
    spearman_corr, spearman_p = spearmanr(pred_clean, gold_clean)
    pearson_corr, pearson_p = pearsonr(pred_clean, gold_clean)
    
    metrics = {
        'spearman_correlation': spearman_corr,
        'spearman_p_value': spearman_p,
        'pearson_correlation': pearson_corr,
        'pearson_p_value': pearson_p,
        'mse': np.mean((pred_clean - gold_clean) ** 2),
        'mae': np.mean(np.abs(pred_clean - gold_clean)),
        'n_samples': len(pred_clean)
    }
    
    return metrics


def evaluate_predictions(predictions_path, gold_standard_path):
    """
    Evaluate predictions against gold standard.
    
    Args:
        predictions_path: Path to predictions CSV
        gold_standard_path: Path to gold standard CSV
        
    Returns:
        dict: Evaluation metrics
    """
    # Load files
    pred_df = pd.read_csv(predictions_path, header=None, 
                          names=['pair_id', 'term1', 'term2', 'similarity'])
    gold_df = pd.read_csv(gold_standard_path, header=None,
                          names=['pair_id', 'term1', 'term2', 'gold_similarity'])
    
    # Merge on pair_id
    merged = pred_df.merge(gold_df[['pair_id', 'gold_similarity']], on='pair_id')
    
    # Calculate metrics
    metrics = calculate_metrics(merged['similarity'], merged['gold_similarity'])
    
    return metrics


def compare_models(results_dict):
    """
    Compare multiple model results.
    
    Args:
        results_dict: Dict mapping model names to their metrics
        
    Returns:
        DataFrame with comparison
    """
    comparison = pd.DataFrame(results_dict).T
    comparison = comparison.sort_values('spearman_correlation', ascending=False)
    return comparison
