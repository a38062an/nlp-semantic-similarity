"""
Tokenization strategies for text preprocessing.
"""

import re
from nltk.tokenize import word_tokenize, regexp_tokenize


def tokenize_text(text, method='nltk', pattern=None):
    """
    Tokenize text using specified method.
    
    Args:
        text: Input text string
        method: 'nltk' or 'regexp'
        pattern: Regex pattern for regexp tokenization
        
    Returns:
        List of tokens
    """
    if not text.strip():
        return []
    
    if method == 'nltk':
        return word_tokenize(text)
    elif method == 'regexp' and pattern:
        return regexp_tokenize(text, pattern)
    else:
        # Default pattern if none provided
        default_pattern = (
            r"(?:[A-Z]\.)+"
            r"|\w+(?:-\w+)*"
            r"|\$?\d+(?:\.\d+)?%?"
        )
        return regexp_tokenize(text, pattern or default_pattern)
