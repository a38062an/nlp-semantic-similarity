"""
Command-line interface for semantic similarity toolkit.
"""

import argparse
import sys
from pathlib import Path

from semantic_similarity.config import Config
from semantic_similarity.preprocessing.normalizers import setup_preprocessing_tools
from semantic_similarity.preprocessing.phrase_detector import detect_phrases
from semantic_similarity.utils.corpus_loader import load_corpus
from semantic_similarity.models.tfidf_model import TFIDFModel
from semantic_similarity.models.word2vec_model import Word2VecModel
from semantic_similarity.similarity.calculator import SimilarityCalculator
from semantic_similarity.utils.evaluation import evaluate_predictions


def run_pipeline(model_type='tfidf', config_path=None, input_path=None, 
                output_path=None, evaluate=False):
    """
    Run complete similarity computation pipeline.
    
    Args:
        model_type: 'tfidf' or 'word2vec'
        config_path: Path to config file
        input_path: Input CSV path
        output_path: Output CSV path
        evaluate: Run evaluation if gold standard available
    """
    print("="*70)
    print(f"SEMANTIC SIMILARITY PIPELINE - {model_type.upper()}")
    print("="*70)
    
    # Load config
    config = Config(config_path)
    
    # Set paths
    corpus_path = config.get('paths.corpus')
    if input_path is None:
        input_path = config.get('paths.example_input')
    if output_path is None:
        output_path = f'./results_{model_type}.csv'
    
    print(f"\nCorpus: {corpus_path}")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    
    # Setup preprocessing
    print("\n[1/5] Setting up preprocessing...")
    preprocess_config = config.preprocessing
    tools = setup_preprocessing_tools(
        keep_not_stopword=preprocess_config.get('keep_not_stopword', True)
    )
    
    # Load corpus
    print("\n[2/5] Loading and preprocessing corpus...")
    corpus = load_corpus(
        corpus_path,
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
        print("\n[3/5] Detecting phrases...")
        corpus = detect_phrases(
            corpus,
            min_count=phrase_config.get('min_count', 5),
            threshold=phrase_config.get('threshold', 10),
            delimiter=phrase_config.get('delimiter', '_')
        )
        print(f"  Phrase detection complete")
    else:
        print("\n[3/5] Skipping phrase detection")
    
    # Train model
    print(f"\n[4/5] Training {model_type.upper()} model...")
    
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
    
    print(f"  Model training complete")
    
    # Process test file
    print(f"\n[5/5] Computing similarities...")
    calculator = SimilarityCalculator(model)
    results = calculator.process_file(
        input_path,
        output_path,
        tokenizer_method=preprocess_config.get('tokenizer_method', 'regexp'),
        token_pattern=preprocess_config.get('token_pattern')
    )
    
    print(f"\n  Results saved to: {output_path}")
    print(f"  Processed {len(results)} term pairs")
    print(f"  Non-zero similarities: {(results['similarity'] > 0).sum()}")
    
    # Evaluation
    if evaluate:
        gold_path = config.get('paths.example_gold')
        if gold_path and Path(gold_path).exists():
            print(f"\n{'='*70}")
            print("EVALUATION")
            print("="*70)
            metrics = evaluate_predictions(output_path, gold_path)
            
            print(f"\nSpearman Correlation: {metrics['spearman_correlation']:.4f}")
            print(f"Pearson Correlation:  {metrics['pearson_correlation']:.4f}")
            print(f"MAE: {metrics['mae']:.4f}")
            print(f"MSE: {metrics['mse']:.4f}")
    
    print(f"\n{'='*70}")
    print("PIPELINE COMPLETE")
    print("="*70)


def run_hyperparameter_tuning(model_type='tfidf', config_path=None, n_iterations=20):
    """
    Run hyperparameter tuning using grid search.
    
    Args:
        model_type: 'tfidf' or 'word2vec'
        config_path: Path to config file
        n_iterations: Number of iterations
    """
    import itertools
    import pandas as pd
    
    print("="*70)
    print(f"HYPERPARAMETER TUNING - {model_type.upper()}")
    print("="*70)
    
    # Load config
    config = Config(config_path)
    
    # Setup
    corpus_path = config.get('paths.corpus')
    input_path = config.get('paths.example_input')
    gold_path = config.get('paths.example_gold')
    
    preprocess_config = config.preprocessing
    tools = setup_preprocessing_tools(
        keep_not_stopword=preprocess_config.get('keep_not_stopword', True)
    )
    
    print("\nLoading corpus...")
    corpus = load_corpus(
        corpus_path,
        tools,
        sentences_per_doc=preprocess_config.get('sentences_per_doc', 50),
        verbose=False,
        tokenizer_method=preprocess_config.get('tokenizer_method', 'regexp'),
        token_pattern=preprocess_config.get('token_pattern'),
        use_lemmatization=preprocess_config.get('use_lemmatization', True)
    )
    
    # Phrase detection
    phrase_config = config.phrase_detection
    if phrase_config.get('enabled', False):
        print("Detecting phrases...")
        corpus = detect_phrases(
            corpus,
            min_count=phrase_config.get('min_count', 5),
            threshold=phrase_config.get('threshold', 10),
            delimiter=phrase_config.get('delimiter', '_')
        )
    
    # Parameter search
    tuning_config = config.get_section('hyperparameter_tuning')
    
    if model_type == 'tfidf':
        search_space = tuning_config.get('tfidf_search', {})
        param_combinations = list(itertools.product(
            search_space.get('min_df', [2]),
            search_space.get('ngram_range', [[1, 2]])
        ))
        
        results = []
        print(f"\nTesting {len(param_combinations)} parameter combinations...\n")
        
        for i, (min_df, ngram_range) in enumerate(param_combinations, 1):
            print(f"[{i}/{len(param_combinations)}] min_df={min_df}, ngram_range={ngram_range}")
            
            model = TFIDFModel()
            model.train(corpus, tools, min_df=min_df, ngram_range=tuple(ngram_range))
            
            calculator = SimilarityCalculator(model)
            output_path = f'./temp_results_{i}.csv'
            calculator.process_file(input_path, output_path)
            
            metrics = evaluate_predictions(output_path, gold_path)
            
            results.append({
                'min_df': min_df,
                'ngram_range': str(ngram_range),
                'spearman': metrics['spearman_correlation'],
                'pearson': metrics['pearson_correlation'],
                'mae': metrics['mae']
            })
            
            print(f"  Spearman: {metrics['spearman_correlation']:.4f}")
    
    elif model_type == 'word2vec':
        search_space = tuning_config.get('word2vec_search', {})
        param_combinations = list(itertools.product(
            search_space.get('vector_size', [300]),
            search_space.get('window', [10]),
            search_space.get('min_count', [1]),
            search_space.get('epochs', [15])
        ))[:n_iterations]
        
        results = []
        print(f"\nTesting {len(param_combinations)} parameter combinations...\n")
        
        for i, (vector_size, window, min_count, epochs) in enumerate(param_combinations, 1):
            print(f"[{i}/{len(param_combinations)}] vector_size={vector_size}, "
                  f"window={window}, min_count={min_count}, epochs={epochs}")
            
            model = Word2VecModel()
            model.train(
                corpus, tools,
                vector_size=vector_size,
                window=window,
                min_count=min_count,
                epochs=epochs,
                phrase_delimiter=phrase_config.get('delimiter', '_')
            )
            
            calculator = SimilarityCalculator(model)
            output_path = f'./temp_results_{i}.csv'
            calculator.process_file(input_path, output_path)
            
            metrics = evaluate_predictions(output_path, gold_path)
            
            results.append({
                'vector_size': vector_size,
                'window': window,
                'min_count': min_count,
                'epochs': epochs,
                'spearman': metrics['spearman_correlation'],
                'pearson': metrics['pearson_correlation'],
                'mae': metrics['mae']
            })
            
            print(f"  Spearman: {metrics['spearman_correlation']:.4f}")
    
    # Show results
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('spearman', ascending=False)
    
    print("\n" + "="*70)
    print("TUNING RESULTS")
    print("="*70)
    print(results_df.to_string(index=False))
    
    print(f"\nBest parameters:")
    print(results_df.iloc[0].to_string())
    
    # Save results
    results_path = f'./tuning_results_{model_type}.csv'
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to: {results_path}")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Semantic Similarity Toolkit CLI',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Run pipeline command
    run_parser = subparsers.add_parser('run', help='Run similarity pipeline')
    run_parser.add_argument('--model', type=str, default='tfidf',
                           choices=['tfidf', 'word2vec'],
                           help='Model type (default: tfidf)')
    run_parser.add_argument('--config', type=str, default=None,
                           help='Path to config file')
    run_parser.add_argument('--input', type=str, default=None,
                           help='Input CSV path')
    run_parser.add_argument('--output', type=str, default=None,
                           help='Output CSV path')
    run_parser.add_argument('--evaluate', action='store_true',
                           help='Run evaluation against gold standard')
    
    # Hyperparameter tuning command
    tune_parser = subparsers.add_parser('tune', help='Run hyperparameter tuning')
    tune_parser.add_argument('--model', type=str, default='tfidf',
                            choices=['tfidf', 'word2vec'],
                            help='Model type (default: tfidf)')
    tune_parser.add_argument('--config', type=str, default=None,
                            help='Path to config file')
    tune_parser.add_argument('--iterations', type=int, default=20,
                            help='Number of iterations (default: 20)')
    
    args = parser.parse_args()
    
    if args.command == 'run':
        run_pipeline(
            model_type=args.model,
            config_path=args.config,
            input_path=args.input,
            output_path=args.output,
            evaluate=args.evaluate
        )
    elif args.command == 'tune':
        run_hyperparameter_tuning(
            model_type=args.model,
            config_path=args.config,
            n_iterations=args.iterations
        )
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
