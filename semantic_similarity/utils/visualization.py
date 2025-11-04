"""
Visualization utilities for analysis and results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def plot_similarity_distribution(similarities, title='Similarity Score Distribution'):
    """
    Plot distribution of similarity scores.
    
    Args:
        similarities: Array or Series of similarity scores
        title: Plot title
    """
    plt.figure(figsize=(10, 6))
    plt.hist(similarities, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Similarity Score')
    plt.ylabel('Frequency')
    plt.title(title)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_prediction_scatter(predictions, gold_standard, model_name='Model'):
    """
    Scatter plot of predictions vs gold standard.
    
    Args:
        predictions: Predicted similarities
        gold_standard: True similarities
        model_name: Name for plot title
    """
    plt.figure(figsize=(10, 8))
    plt.scatter(gold_standard, predictions, alpha=0.5)
    
    # Add diagonal line
    min_val = min(min(predictions), min(gold_standard))
    max_val = max(max(predictions), max(gold_standard))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect prediction')
    
    plt.xlabel('Gold Standard Similarity')
    plt.ylabel('Predicted Similarity')
    plt.title(f'{model_name}: Predictions vs Gold Standard')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_model_comparison(metrics_df):
    """
    Bar plot comparing multiple models.
    
    Args:
        metrics_df: DataFrame with model metrics (from compare_models)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Spearman correlation
    metrics_df['spearman_correlation'].plot(kind='bar', ax=axes[0])
    axes[0].set_title('Spearman Correlation by Model')
    axes[0].set_ylabel('Correlation')
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].tick_params(axis='x', rotation=45)
    
    # MAE
    metrics_df['mae'].plot(kind='bar', ax=axes[1], color='coral')
    axes[1].set_title('Mean Absolute Error by Model')
    axes[1].set_ylabel('MAE')
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.show()


def plot_ranking_comparison(model1_scores, model2_scores, labels=None, 
                           model1_name='Model 1', model2_name='Model 2'):
    """
    Compare rankings between two models (more meaningful than absolute values).
    
    Args:
        model1_scores: Similarity scores from first model
        model2_scores: Similarity scores from second model
        labels: Optional list of labels for data points
        model1_name: Name of first model
        model2_name: Name of second model
    """
    # Calculate ranks (lower rank = higher similarity)
    model1_ranks = pd.Series(model1_scores).rank(ascending=False)
    model2_ranks = pd.Series(model2_scores).rank(ascending=False)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Ranking scatter
    axes[0].scatter(model1_ranks, model2_ranks, s=150, alpha=0.6, c='steelblue')
    axes[0].plot([1, len(model1_scores)], [1, len(model1_scores)], 
                 'r--', alpha=0.5, label='Perfect agreement')
    axes[0].set_xlabel(f'{model1_name} Rank')
    axes[0].set_ylabel(f'{model2_name} Rank')
    axes[0].set_title('Ranking Agreement (Lower Rank = More Similar)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Add labels if provided
    if labels is not None:
        for i, label in enumerate(labels):
            axes[0].annotate(label, (model1_ranks.iloc[i], model2_ranks.iloc[i]),
                           fontsize=9, alpha=0.7, ha='center')
    
    # Rank difference
    rank_diff = np.abs(model1_ranks - model2_ranks)
    colors = ['green' if d <= 1 else 'orange' if d <= 2 else 'red' for d in rank_diff]
    
    axes[1].bar(range(len(rank_diff)), rank_diff, alpha=0.7, color=colors)
    axes[1].set_xlabel('Data Points')
    axes[1].set_ylabel('Rank Difference')
    axes[1].set_title('Model Disagreement (Lower = Better Agreement)')
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].axhline(y=1, color='green', linestyle='--', alpha=0.5, label='≤1 rank diff')
    axes[1].legend()
    
    plt.tight_layout()
    plt.show()
    
    # Print statistics
    print(f"\nRanking Agreement Statistics:")
    print(f"  Mean rank difference: {rank_diff.mean():.2f}")
    print(f"  Median rank difference: {rank_diff.median():.2f}")
    print(f"  Perfect agreement (diff=0): {(rank_diff == 0).sum()} pairs")
    print(f"  Close agreement (diff≤1): {(rank_diff <= 1).sum()} pairs")


def plot_error_analysis(predictions, gold_standard, term_pairs=None, top_n=10):
    """
    Analyze and visualize largest prediction errors.
    
    Args:
        predictions: Predicted similarities
        gold_standard: True similarities
        term_pairs: Optional DataFrame with term pair info
        top_n: Number of top errors to show
    """
    errors = np.abs(predictions - gold_standard)
    
    # Create error DataFrame
    error_df = pd.DataFrame({
        'predicted': predictions,
        'gold': gold_standard,
        'error': errors
    })
    
    if term_pairs is not None:
        error_df = pd.concat([term_pairs.reset_index(drop=True), error_df], axis=1)
    
    # Sort by error
    error_df = error_df.sort_values('error', ascending=False)
    
    # Plot top errors
    plt.figure(figsize=(12, 6))
    top_errors = error_df.head(top_n)
    x = range(len(top_errors))
    
    plt.bar(x, top_errors['error'], alpha=0.7)
    plt.xlabel('Term Pair Index')
    plt.ylabel('Absolute Error')
    plt.title(f'Top {top_n} Prediction Errors')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    return error_df.head(top_n)
