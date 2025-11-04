"""
Text normalization functions including stopword removal and lemmatization.
"""

import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import regexp_tokenize


def setup_preprocessing_tools(number_pattern=None, keep_not_stopword=True):
    """
    Initialize text preprocessing components.
    
    Returns:
        dict: Dictionary with preprocessing tools
    """
    # Default number pattern
    if number_pattern is None:
        number_pattern = re.compile(r'^\$?\d+(?:\.\d+)?%?$')
    
    # Setup stopwords
    stop_words_set = set(stopwords.words('english'))
    if keep_not_stopword:
        stop_words_set.discard('not')
    
    # Initialize lemmatizer
    lemmatizer = WordNetLemmatizer()
    
    tools = {
        'number_regex': number_pattern,
        'stop_words_set': stop_words_set,
        'lemmatizer': lemmatizer
    }
    return tools


def preprocess_line(line, tools, tokenizer_method='nltk', token_pattern=None, 
                   use_lemmatization=True):
    """
    Tokenize and normalize a single line of text.
    
    Args:
        line: Raw text string
        tools: Dict from setup_preprocessing_tools()
        tokenizer_method: 'nltk' or 'regexp'
        token_pattern: Regex pattern for tokenization
        use_lemmatization: Apply lemmatization
        
    Returns:
        List of normalized tokens
    """
    if not line.strip():
        return []
    
    # Tokenization
    if tokenizer_method == 'nltk':
        from nltk.tokenize import word_tokenize
        tokens = word_tokenize(line)
    else:
        if token_pattern is None:
            token_pattern = (
                r"(?:[A-Z]\.)+"
                r"|\w+(?:-\w+)*"
                r"|\$?\d+(?:\.\d+)?%?"
            )
        tokens = regexp_tokenize(line, token_pattern)
    
    processed_tokens = []
    for token in tokens:
        # Number normalization
        if tools['number_regex'].match(token):
            processed_token = '<NUM>'
        else:
            processed_token = token.lower()
        
        # Stopword filtering and lemmatization
        if processed_token not in tools['stop_words_set']:
            if use_lemmatization:
                lemmatized_token = tools['lemmatizer'].lemmatize(processed_token)
                processed_tokens.append(lemmatized_token)
            else:
                processed_tokens.append(processed_token)
    
    return processed_tokens
