"""
Utility functions for corpus loading, evaluation, and visualization.
"""

from semantic_similarity.utils.corpus_loader import load_corpus
from semantic_similarity.utils.evaluation import evaluate_predictions, calculate_metrics
from semantic_similarity.utils.visualization import (
    plot_similarity_distribution,
    plot_prediction_scatter,
    plot_ranking_comparison,
    plot_model_comparison,
    plot_error_analysis
)

__all__ = [
    'load_corpus',
    'evaluate_predictions',
    'calculate_metrics',
    'plot_similarity_distribution',
    'plot_prediction_scatter',
    'plot_ranking_comparison',
    'plot_model_comparison',
    'plot_error_analysis',
]
