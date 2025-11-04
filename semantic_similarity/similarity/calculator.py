"""
High-level similarity calculator interface.
"""

import pandas as pd


class SimilarityCalculator:
    """Unified interface for similarity computation."""
    
    def __init__(self, model):
        """
        Initialize calculator with a trained model.
        
        Args:
            model: Trained TFIDFModel or Word2VecModel instance
        """
        self.model = model
    
    def compute_similarity(self, term1, term2, **kwargs):
        """
        Compute similarity between two terms.
        
        Args:
            term1: First term
            term2: Second term
            **kwargs: Additional args passed to model
            
        Returns:
            float: Similarity score
        """
        return self.model.get_similarity(term1, term2, **kwargs)
    
    def process_pairs(self, pairs_df, output_path=None, **kwargs):
        """
        Process DataFrame of term pairs.
        
        Args:
            pairs_df: DataFrame with columns ['pair_id', 'term1', 'term2']
            output_path: Optional path to save results
            **kwargs: Additional args for similarity computation
            
        Returns:
            DataFrame with similarity scores
        """
        # Calculate similarities
        pairs_df['similarity'] = pairs_df.apply(
            lambda row: self.compute_similarity(row['term1'], row['term2'], **kwargs),
            axis=1
        )
        
        # Save if path provided
        if output_path:
            pairs_df[['pair_id', 'term1', 'term2', 'similarity']].to_csv(
                output_path,
                header=False,
                index=False
            )
        
        return pairs_df
    
    def process_file(self, input_path, output_path, **kwargs):
        """
        Process CSV file with term pairs.
        
        Args:
            input_path: Path to input CSV
            output_path: Path to save results
            **kwargs: Additional args for similarity computation
            
        Returns:
            DataFrame with results
        """
        # Load pairs
        df = pd.read_csv(input_path, header=None, names=['pair_id', 'term1', 'term2'])
        
        # Process
        return self.process_pairs(df, output_path, **kwargs)
