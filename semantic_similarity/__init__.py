"""
Semantic similarity toolkit with TF-IDF and Word2Vec implementations.
"""

from semantic_similarity.models.tfidf_model import TFIDFModel
from semantic_similarity.models.word2vec_model import Word2VecModel
from semantic_similarity.similarity.calculator import SimilarityCalculator
from semantic_similarity.config import Config

__version__ = '0.1.0'

__all__ = [
    'TFIDFModel',
    'Word2VecModel',
    'SimilarityCalculator',
    'Config',
]
