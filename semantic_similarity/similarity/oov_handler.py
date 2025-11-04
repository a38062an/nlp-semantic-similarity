"""
Out-of-vocabulary handling strategies.
"""

import numpy as np


class OOVHandler:
    """Strategies for handling OOV terms."""
    
    @staticmethod
    def average_components(term_tokens, model_vocab, vector_getter):
        """
        Average vectors of component tokens.
        
        Args:
            term_tokens: List of tokens
            model_vocab: Vocabulary dict or KeyedVectors
            vector_getter: Function to get vector for a token
            
        Returns:
            np.ndarray or None
        """
        vectors = []
        for token in term_tokens:
            if token in model_vocab:
                vectors.append(vector_getter(token))
        
        if vectors:
            return np.mean(vectors, axis=0)
        return None
    
    @staticmethod
    def fuzzy_match(token, vocab, min_match_len=4, max_results=5):
        """
        Find similar vocabulary tokens using substring matching.
        
        Args:
            token: OOV token
            vocab: Vocabulary to search
            min_match_len: Minimum token length for matching
            max_results: Max number of matches
            
        Returns:
            List of matching vocabulary tokens
        """
        if len(token) < min_match_len:
            return []
        
        candidates = []
        
        for vtok in vocab:
            if len(vtok) < min_match_len:
                continue
            
            # Prefix/suffix matching
            if len(token) >= 5:
                if token[:5] == vtok[:5] or token[-5:] == vtok[-5:]:
                    candidates.append((vtok, 5))
            
            if len(token) >= 4:
                if token[:4] == vtok[:4] or token[-4:] == vtok[-4:]:
                    candidates.append((vtok, 4))
            
            # Substring matching
            if token in vtok or vtok in token:
                candidates.append((vtok, 3))
        
        # Sort by match quality and return top matches
        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            return [word for word, _ in candidates[:max_results]]
        
        return []
    
    @staticmethod
    def char_ngram_fallback(token, vocab_list, vector_getter, top_k=10000):
        """
        Character n-gram based fallback for complete OOV.
        
        Args:
            token: OOV token
            vocab_list: List of vocabulary tokens
            vector_getter: Function to get vector for a token
            top_k: Number of most frequent vocab words to search
            
        Returns:
            np.ndarray or None
        """
        candidates = []
        
        # Search top-k most frequent words
        for vocab_word in vocab_list[:top_k]:
            # Prefix/suffix match
            if len(token) >= 5:
                if token[:5] == vocab_word[:5] or token[-5:] == vocab_word[-5:]:
                    candidates.append((vocab_word, 5))
            
            if len(token) >= 4:
                if token[:4] == vocab_word[:4] or token[-4:] == vocab_word[-4:]:
                    candidates.append((vocab_word, 4))
            
            # Substring
            if len(token) >= 4 and token in vocab_word:
                candidates.append((vocab_word, 3))
        
        if candidates:
            # Sort by match strength, take top 5
            candidates.sort(key=lambda x: x[1], reverse=True)
            top_words = [w for w, _ in candidates[:5]]
            vectors = [vector_getter(w) for w in top_words]
            return np.mean(vectors, axis=0)
        
        return None
