"""
Tests for similarity computation.
"""

import pytest
import pandas as pd
from semantic_similarity.similarity.calculator import SimilarityCalculator
from semantic_similarity.similarity.oov_handler import OOVHandler
from semantic_similarity.models.tfidf_model import TFIDFModel
from semantic_similarity.preprocessing.normalizers import setup_preprocessing_tools


@pytest.fixture
def trained_model():
    """Create a simple trained model."""
    corpus = [
        ['cat', 'dog', 'animal'],
        ['cat', 'pet', 'home'],
        ['dog', 'pet', 'animal']
    ]
    tools = setup_preprocessing_tools()
    
    model = TFIDFModel()
    model.train(corpus, tools, min_df=1)
    return model


class TestSimilarityCalculator:
    """Test similarity calculator."""
    
    def test_compute_similarity(self, trained_model):
        calc = SimilarityCalculator(trained_model)
        sim = calc.compute_similarity('cat', 'dog')
        
        assert isinstance(sim, float)
        assert 0 <= sim <= 1
    
    def test_process_pairs(self, trained_model):
        calc = SimilarityCalculator(trained_model)
        
        pairs_df = pd.DataFrame({
            'pair_id': [1, 2],
            'term1': ['cat', 'dog'],
            'term2': ['dog', 'animal']
        })
        
        results = calc.process_pairs(pairs_df)
        
        assert 'similarity' in results.columns
        assert len(results) == 2
        assert all(results['similarity'] >= 0)


class TestOOVHandler:
    """Test OOV handling strategies."""
    
    def test_fuzzy_match(self):
        vocab = ['running', 'runner', 'run', 'computer', 'compute']
        
        matches = OOVHandler.fuzzy_match('runn', vocab, min_match_len=3)
        
        assert len(matches) > 0
        assert any('run' in m for m in matches)
    
    def test_fuzzy_match_short_token(self):
        vocab = ['cat', 'dog', 'pet']
        
        # Too short to match
        matches = OOVHandler.fuzzy_match('ca', vocab, min_match_len=4)
        assert len(matches) == 0
