# Quick Start Guide

Guide to running the NLP Semantic Similarity Toolkit

---

## Table of Contents

1. [Activate Environment](#activate-environment)
2. [Run the Pipeline](#run-the-pipeline)
3. [Use the CLI](#use-the-cli)
4. [Use the Python API](#use-the-python-api)
5. [Run Tests](#run-tests)
6. [Tune Hyperparameters](#tune-hyperparameters)

---

## 1. Activate Environment

```bash
# Always activate first!
source venv/bin/activate
```

---

## 2. Run the Pipeline

### Option A: TF-IDF Model (Sparse Vectors)

```bash
python -m cli.main run --model tfidf --evaluate
```

### Option B: Word2Vec Model (Dense Embeddings)

```bash
python -m cli.main run --model word2vec --evaluate
```

### With Custom Files

```bash
python -m cli.main run \
  --model tfidf \
  --config config.yaml \
  --input data/your_pairs.csv \
  --output results/predictions.csv \
  --evaluate
```

---

## 3. Use the CLI

### See All Commands

```bash
python -m cli.main --help
```

### Run Command Help

```bash
python -m cli.main run --help
```

### Tune Command Help

```bash
python -m cli.main tune --help
```

---

## 4. Use the Python API

### Basic Usage

```python
from semantic_similarity import TFIDFModel, Config
from semantic_similarity.utils.corpus_loader import load_corpus
from semantic_similarity.preprocessing.normalizers import setup_preprocessing_tools

# Load configuration
config = Config('config.yaml')

# Setup preprocessing
tools = setup_preprocessing_tools()

# Load and preprocess corpus
corpus = load_corpus('data/WikiText_103.txt', config)

# Train model
model = TFIDFModel(config)
model.train(corpus, tools)

# Calculate similarity
similarity = model.get_similarity('cat', 'dog')
print(f"Similarity: {similarity:.3f}")
```

### Advanced: With Similarity Calculator

```python
from semantic_similarity import TFIDFModel, Config
from semantic_similarity.similarity.calculator import SimilarityCalculator

# Initialize
config = Config()
model = TFIDFModel(config)

# Train model (corpus loaded inside)
calculator = SimilarityCalculator(model, config)

# Process CSV file
results = calculator.process_file(
    'data/CW1_testdata.csv',
    'results/predictions.csv'
)

# Evaluate against gold standard
metrics = calculator.evaluate_predictions(
    'results/predictions.csv',
    'data/CW1_examples_gold.csv'
)
print(f"Spearman: {metrics['spearman']:.3f}")
```

### Word2Vec Example

```python
from semantic_similarity import Word2VecModel, Config

config = Config()
model = Word2VecModel(config)

# Train with corpus
from semantic_similarity.utils.corpus_loader import load_corpus
corpus = load_corpus('data/WikiText_103.txt', config)
model.train(corpus)

# Get similarity
similarity = model.get_similarity('king', 'queen')
print(f"Similarity: {similarity:.3f}")

# Get word vector
vector = model.get_vector('computer')
print(f"Vector shape: {vector.shape}")
```

---

## 5. Run Tests

### Run All Tests

```bash
pytest tests/ -v
```

### Run Specific Test File

```bash
pytest tests/test_preprocessing.py -v
pytest tests/test_models.py -v
pytest tests/test_similarity.py -v
```

### Run with Coverage Report

```bash
pytest tests/ --cov=semantic_similarity --cov-report=html
open htmlcov/index.html  # View coverage report
```

### Run Single Test

```bash
pytest tests/test_models.py::TestTFIDFModel::test_train -v
```

---

## 6. Tune Hyperparameters

### TF-IDF Tuning

```bash
python -m cli.main tune --model tfidf
```

### Word2Vec Tuning

```bash
python -m cli.main tune --model word2vec
```

### Custom Configuration

Edit `config.yaml` first:

```yaml
hyperparameter_tuning:
  enabled: true
  tfidf_search:
    min_df: [1, 2, 3, 5]
    ngram_range: [[1, 1], [1, 2]]
  word2vec_search:
    vector_size: [100, 200, 300]
    window: [5, 10, 15]
```

Then run:

```bash
python -m cli.main tune --model tfidf --config config.yaml
```

---

## Understanding the Output

### Similarity Scores

- Range: 0.0 to 1.0
- 0.0: No similarity
- 1.0: Perfect similarity
- Typical good match: > 0.5

### Evaluation Metrics

```
Spearman Correlation: 0.752
Pearson Correlation: 0.698
```

- Spearman: Rank-based correlation (0-1, higher is better)
- Pearson: Linear correlation (-1 to 1, closer to 1 is better)

---

## Common Workflows

### Workflow 1: Train and Evaluate

```bash
# 1. Activate environment
source venv/bin/activate

# 2. Run TF-IDF model
python -m cli.main run --model tfidf --evaluate

# 3. Run Word2Vec model
python -m cli.main run --model word2vec --evaluate

# 4. Compare results (check output files)
```

### Workflow 2: Hyperparameter Search

```bash
# 1. Edit config.yaml (set search space)
nano config.yaml

# 2. Run grid search
python -m cli.main tune --model tfidf

# 3. Check best parameters in output
# 4. Update config.yaml with best params
# 5. Run final evaluation
python -m cli.main run --model tfidf --evaluate
```

### Workflow 3: Custom Data Processing

```python
# script.py
from semantic_similarity import TFIDFModel, Config

config = Config()
model = TFIDFModel(config)

# Your custom corpus
my_corpus = [
    ['this', 'is', 'doc', 'one'],
    ['this', 'is', 'doc', 'two'],
]

# Train
from semantic_similarity.preprocessing.normalizers import setup_preprocessing_tools
tools = setup_preprocessing_tools()
model.train(my_corpus, tools)

# Your custom pairs
pairs = [
    ('computer', 'laptop'),
    ('cat', 'dog'),
    ('happy', 'sad'),
]

# Calculate
for term1, term2 in pairs:
    sim = model.get_similarity(term1, term2)
    print(f"{term1} <-> {term2}: {sim:.3f}")
```

Run it:

```bash
python script.py
```

---

## 📂 Important File Locations

### Configuration

- **Main config**: `config.yaml`
- **Package setup**: `setup.py`
- **Dependencies**: `requirements.txt`

### Data

- **Corpus**: `data/WikiText_103.txt`
- **Example pairs**: `data/CW1_examples.csv`
- **Gold standard**: `data/CW1_examples_gold.csv`
- **Test data**: `data/CW1_testdata.csv`

### Code

- **Models**: `semantic_similarity/models/`
- **Preprocessing**: `semantic_similarity/preprocessing/`
- **Similarity**: `semantic_similarity/similarity/`
- **Utils**: `semantic_similarity/utils/`
- **CLI**: `cli/main.py`

### Tests

- **All tests**: `tests/`
- **Run with**: `pytest tests/ -v`

### Documentation

- **This guide**: `QUICK_START.md`
- **Main README**: `README.md`
- **Methodology**: `docs/methodology.md`
- **API docs**: `docs/api_reference.md`
- **Tuning guide**: `docs/hyperparameter_tuning.md`

---

## 🐛 Troubleshooting

### Import Errors

```bash
# Reinstall in editable mode
pip install -e .
```

### NLTK Data Missing

```python
import ssl, nltk
ssl._create_default_https_context = ssl._create_unverified_context
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

### Module Not Found

```bash
# Check installation
pip list | grep semantic

# Should show:
# semantic-similarity-toolkit    0.1.0
```

### Tests Failing

```bash
# Run with verbose output
pytest tests/ -v --tb=long
```

---

## Tips

1. Always activate venv first: `source venv/bin/activate`
2. Check config.yaml before running to understand settings
3. Start with TF-IDF - it's faster and simpler
4. Use `--evaluate` flag to see performance metrics
5. Run tests after making code changes: `pytest tests/ -v`

---

## Learn More

- How it works: Read `docs/methodology.md`
- All functions: See `docs/api_reference.md`
- Optimize performance: Check `docs/hyperparameter_tuning.md`
- Project structure: Review `README.md`

---

## Next Steps

1. Run basic pipeline: `python -m cli.main run --model tfidf --evaluate`
2. Try both models (TF-IDF and Word2Vec)
3. Experiment with your own term pairs
4. Tune hyperparameters for better results
5. Explore the code in `semantic_similarity/`
