"""
Multi-word phrase detection using collocation analysis.
"""

from gensim.models.phrases import Phrases, Phraser


def detect_phrases(corpus, min_count=5, threshold=10, delimiter='_'):
    """
    Detect and merge multi-word phrases in corpus.
    
    Args:
        corpus: List of tokenized documents
        min_count: Minimum occurrences for phrase consideration
        threshold: Phrase detection threshold (higher = stricter)
        delimiter: Character to join phrase tokens
        
    Returns:
        List of documents with phrases merged
    """
    # Train phrase detector
    phrases = Phrases(
        corpus,
        min_count=min_count,
        threshold=threshold,
        delimiter=delimiter
    )
    
    # Create efficient phraser
    phraser = Phraser(phrases)
    
    # Apply to corpus
    corpus_with_phrases = [phraser[doc] for doc in corpus]
    
    return corpus_with_phrases
