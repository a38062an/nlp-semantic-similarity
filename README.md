# nlp-semantic-similarity

Semantic similarity toolkit implementing TF-IDF and Word2Vec approaches with OOV handling

## Background

This toolkit originated from a semantic similarity assignment where I achieved [79%]
accuracy. After completing the course, I refactored the codebase into a modular,
reusable package with:

- Clean API design
- Documentation  
- CLI interface
- Extended OOV handling
- Hyperparameter tuning framework
- Visualization tools

---

## Complete Modularization Structure

```

semantic-similarity-toolkit/
│
├── README.md                          # Professional overview
├                           
├── requirements.txt                   # Core dependencies
├── setup.py                          # Package installation
├── .gitignore
│
├── semantic_similarity/              # Main package
│   ├── __init__.py                   # Package exports
│   ├── config.py                     # Configuration management
│   │
│   ├── preprocessing/                # Preprocessing module
│   │   ├── __init__.py
│   │   ├── tokenizers.py            # Tokenization strategies
│   │   ├── normalizers.py           # Lemmatization, stopwords
│   │   └── phrase_detector.py       # Multi-word term detection
│   │
│   ├── models/                       # Model implementations
│   │   ├── __init__.py
│   │   ├── tfidf_model.py           # TF-IDF implementation
│   │   ├── word2vec_model.py        # Word2Vec implementation
│   │   └── base_model.py            # Abstract base class
│   │
│   ├── similarity/                   # Similarity computation
│   │   ├── __init__.py
│   │   ├── calculator.py            # Core similarity logic
│   │   └── oov_handler.py           # Out-of-vocabulary strategies
│   │
│   └── utils/                        # Utilities
│       ├── __init__.py
│       ├── corpus_loader.py         # Corpus I/O
│       ├── evaluation.py            # Metrics & evaluation
│       └── visualization.py         # (NEW) Plotting functions
│
├── cli/                              # Command-line interface
│   ├── __init__.py
│   └── main.py                       # CLI entry point
│
├── notebooks/                        # Demonstrations
│   ├── 01_quickstart.ipynb          # 5-minute demo
│   ├── 02_tfidf_deep_dive.ipynb     # TF-IDF methodology
│   ├── 03_word2vec_deep_dive.ipynb  # Word2Vec methodology
│   └── 04_comparison_analysis.ipynb # Model comparison (NEW)
│
├── tests/                            # Unit tests
│   ├── __init__.py
│   ├── test_preprocessing.py
│   ├── test_models.py
│   └── test_similarity.py
│
├── examples/                         # Sample data & outputs
│   ├── sample_corpus.txt            # Small demo corpus
│   ├── sample_pairs.csv             # Example term pairs
│   └── sample_results.csv           # Expected outputs
│
├── docs/                             # Extended documentation
│   ├── methodology.md               # Technical approach
│   ├── api_reference.md             # API docs
│   └── hyperparameter_tuning.md     # Tuning guide
│
└── scripts/                          # Utility scripts
    ├── train_model.py               # Training script
    └── evaluate_model.py            # Evaluation script
