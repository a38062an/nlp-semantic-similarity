#!/usr/bin/env python3
"""
Train and save semantic similarity models.
"""

import argparse
import pickle
from pathlib import Path

from semantic_similarity.config import Config
from semantic_similarity.preprocessing.normalizers import setup_preprocessing_tools
from semantic_similarity.preprocessing.phrase_detector import detect_phrases
from semantic_similarity.utils.corpus_loader import load_corpus
from semantic_similarity.models.tfidf_model import TFIDFModel
from semantic_similarity.models.word2vec_model import Word2VecModel


def train_model(model_type='tfidf', config_path=None, save_path=None):
    """
    Train and save a semantic similarity model.
    
    Args:
        model_type: 'tfidf' or 'word2vec'
        config_path: Path to config file
        save_path: Path to save trained model
    """
    print(f"Training {model_type.upper()} model...")
    
    # Load config
    config = Config(config_path)
    
    # Setup preprocessing
    preprocess_config = config.preprocessing
    tools = setup_preprocessing_tools(
        keep_not_stopword=preprocess_config.get('keep_not_stopword', True)
    )
    
    # Load corpus
    print("\nLoading corpus...")
    corpus = load_corpus(
        config.get('paths.corpus'),
        tools,
        sentences_per_doc=preprocess_config.get('sentences_per_doc', 50),
        verbose=preprocess_config.get('verbose', True),
        tokenizer_method=preprocess_config.get('tokenizer_method', 'regexp'),
        token_pattern=preprocess_config.get('token_pattern'),
        use_lemmatization=preprocess_config.get('use_lemmatization', True)
    )
    
    # Phrase detection
    phrase_config = config.phrase_detection
    if phrase_config.get('enabled', False):
        print("\nDetecting phrases...")
        corpus = detect_phrases(
            corpus,
            min_count=phrase_config.get('min_count', 5),
            threshold=phrase_config.get('threshold', 10),
            delimiter=phrase_config.get('delimiter', '_')
        )
    
    # Train model
    print(f"\nTraining {model_type} model...")
    
    if model_type == 'tfidf':
        tfidf_config = config.tfidf
        model = TFIDFModel()
        model.train(
            corpus,
            tools,
            min_df=tfidf_config.get('min_df', 2),
            max_features=tfidf_config.get('max_features'),
            ngram_range=tuple(tfidf_config.get('ngram_range', [1, 2]))
        )
    elif model_type == 'word2vec':
        w2v_config = config.word2vec
        model = Word2VecModel()
        model.train(
            corpus,
            tools,
            vector_size=w2v_config.get('vector_size', 300),
            window=w2v_config.get('window', 10),
            min_count=w2v_config.get('min_count', 1),
            workers=w2v_config.get('workers'),
            sg=w2v_config.get('sg', 1),
            epochs=w2v_config.get('epochs', 15),
            negative=w2v_config.get('negative', 5),
            phrase_delimiter=phrase_config.get('delimiter', '_')
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Save model
    if save_path is None:
        save_path = f'./models/{model_type}_model.pkl'
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    
    print(f"\nModel saved to: {save_path}")
    print("Training complete!")


def main():
    parser = argparse.ArgumentParser(description='Train semantic similarity model')
    parser.add_argument('--model', type=str, default='tfidf',
                       choices=['tfidf', 'word2vec'],
                       help='Model type (default: tfidf)')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to config file')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save model')
    
    args = parser.parse_args()
    
    train_model(
        model_type=args.model,
        config_path=args.config,
        save_path=args.output
    )


if __name__ == '__main__':
    main()
