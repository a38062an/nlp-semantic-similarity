# API Reference

## Core Modules

### Config

**`Config(config_path=None)`**

Configuration manager with YAML support.

```python
from semantic_similarity import Config

config = Config()  # Loads config.yaml from project root
corpus_path = config.get('paths.corpus')
```

**Properties:**

- `paths`: Path configuration
- `preprocessing`: Preprocessing settings
- `tfidf`: TF-IDF parameters
- `word2vec`: Word2Vec parameters

---

### Models

#### TFIDFModel

**`TFIDFModel(config=None)`**

TF-IDF based similarity model.

```python
from semantic_similarity.models import TFIDFModel

model = TFIDFModel()
model.train(corpus, tools, min_df=2, ngram_range=(1, 2))
similarity = model.get_similarity('cat', 'dog')
```

**Methods:**

- `train(corpus, tools, min_df=2, max_features=None, ngram_range=(1,2))`: Train model
- `get_similarity(term1, term2, **kwargs)`: Calculate similarity
- `save(path)`: Save to disk
- `load(path)`: Load from disk

---

#### Word2VecModel

**`Word2VecModel(config=None)`**

Word2Vec skip-gram model.

```python
from semantic_similarity.models import Word2VecModel

model = Word2VecModel()
model.train(corpus, tools, vector_size=300, window=10, epochs=15)
similarity = model.get_similarity('king', 'queen')
```

**Methods:**

- `train(corpus, tools, vector_size=300, window=10, min_count=1, sg=1, epochs=15, **kwargs)`: Train model
- `get_similarity(term1, term2, **kwargs)`: Calculate similarity
- `save(path)`: Save model
- `load(path)`: Load model

---

### Preprocessing

#### setup_preprocessing_tools

**`setup_preprocessing_tools(number_pattern=None, keep_not_stopword=True)`**

Initialize preprocessing components.

```python
from semantic_similarity.preprocessing import setup_preprocessing_tools

tools = setup_preprocessing_tools(keep_not_stopword=True)
```

**Returns:** Dictionary with `number_regex`, `stop_words_set`, `lemmatizer`

---

#### preprocess_line

**`preprocess_line(line, tools, tokenizer_method='nltk', token_pattern=None, use_lemmatization=True)`**

Process a single line of text.

```python
from semantic_similarity.preprocessing import preprocess_line

tokens = preprocess_line("The dogs are running.", tools)
# Returns: ['dog', 'running']
```

---

#### detect_phrases

**`detect_phrases(corpus, min_count=5, threshold=10, delimiter='_')`**

Detect and merge multi-word phrases.

```python
from semantic_similarity.preprocessing import detect_phrases

corpus_with_phrases = detect_phrases(corpus, min_count=5, threshold=10)
```

---

### Utils

#### load_corpus

**`load_corpus(corpus_path, tools, sentences_per_doc=50, verbose=True, **kwargs)`**

Load and preprocess corpus.

```python
from semantic_similarity.utils import load_corpus

corpus = load_corpus('./data/corpus.txt', tools, sentences_per_doc=50)
```

---

#### evaluate_predictions

**`evaluate_predictions(predictions_path, gold_standard_path)`**

Evaluate against gold standard.

```python
from semantic_similarity.utils import evaluate_predictions

metrics = evaluate_predictions('./results.csv', './gold.csv')
print(f"Spearman: {metrics['spearman_correlation']:.4f}")
```

**Returns:** Dictionary with metrics

---

### Similarity Calculator

**`SimilarityCalculator(model)`**

High-level interface for similarity computation.

```python
from semantic_similarity.similarity import SimilarityCalculator

calc = SimilarityCalculator(trained_model)
sim = calc.compute_similarity('cat', 'dog')

# Process entire file
results = calc.process_file('input.csv', 'output.csv')
```

**Methods:**

- `compute_similarity(term1, term2, **kwargs)`: Single pair
- `process_pairs(df, output_path=None, **kwargs)`: DataFrame of pairs
- `process_file(input_path, output_path, **kwargs)`: CSV file

---

## CLI Usage

### Run Pipeline

```bash
python -m cli.main run --model tfidf --evaluate
python -m cli.main run --model word2vec --input data.csv --output results.csv
```

### Hyperparameter Tuning

```bash
python -m cli.main tune --model tfidf --iterations 20
python -m cli.main tune --model word2vec --iterations 10
```

---

## Scripts

### Train Model

```bash
python scripts/train_model.py --model tfidf --output models/tfidf.pkl
```

### Evaluate Model

```bash
python scripts/evaluate_model.py results.csv --gold gold.csv
python scripts/evaluate_model.py results1.csv --gold gold.csv --compare results2.csv --names Model1 Model2
```
