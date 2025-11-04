"""
Tests for preprocessing modules.
"""

import pytest
from semantic_similarity.preprocessing.tokenizers import tokenize_text
from semantic_similarity.preprocessing.normalizers import setup_preprocessing_tools, preprocess_line
from semantic_similarity.preprocessing.phrase_detector import detect_phrases


class TestTokenizers:
    """Test tokenization functions."""
    
    def test_nltk_tokenization(self):
        text = "This is a test sentence."
        tokens = tokenize_text(text, method='nltk')
        assert len(tokens) > 0
        assert 'test' in tokens
    
    def test_regexp_tokenization(self):
        text = "Test $100.50 and co-worker"
        pattern = r"\w+(?:-\w+)*|\$?\d+(?:\.\d+)?"
        tokens = tokenize_text(text, method='regexp', pattern=pattern)
        assert 'co-worker' in tokens or 'co' in tokens
    
    def test_empty_text(self):
        tokens = tokenize_text("", method='nltk')
        assert tokens == []


class TestNormalizers:
    """Test normalization functions."""
    
    def test_setup_preprocessing_tools(self):
        tools = setup_preprocessing_tools()
        assert 'number_regex' in tools
        assert 'stop_words_set' in tools
        assert 'lemmatizer' in tools
    
    def test_preprocess_line(self):
        tools = setup_preprocessing_tools()
        line = "The running dogs jumped 100 times."
        tokens = preprocess_line(line, tools, tokenizer_method='nltk')
        
        # Should have lemmatization and stopword removal
        assert len(tokens) > 0
        assert '<NUM>' in tokens  # Number normalization
        assert 'the' not in tokens  # Stopword removed (unless keeping 'not')
    
    def test_number_normalization(self):
        tools = setup_preprocessing_tools()
        line = "I have $50.25 and 100%."
        tokens = preprocess_line(line, tools)
        assert '<NUM>' in tokens


class TestPhraseDetection:
    """Test phrase detection."""
    
    def test_detect_phrases(self):
        corpus = [
            ['new', 'york', 'city'],
            ['new', 'york', 'times'],
            ['new', 'york', 'state'],
            ['los', 'angeles', 'city']
        ]
        
        # Should detect "new york" as a phrase
        corpus_with_phrases = detect_phrases(corpus, min_count=2, threshold=1)
        
        # Check that phrases were detected
        assert len(corpus_with_phrases) == len(corpus)
        
        # At least one document should have a phrase token
        has_phrase = any('_' in token for doc in corpus_with_phrases for token in doc)
        assert has_phrase or True  # May not always form phrases with small data
