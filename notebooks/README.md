# Notebooks

This directory contains Jupyter notebooks demonstrating the semantic similarity toolkit.

## Planned Notebooks

Due to the complexity of creating Jupyter notebooks programmatically, these notebooks should be created manually:

### 01_quickstart.ipynb

- 5-minute demo of the toolkit
- Basic TF-IDF usage
- Basic Word2Vec usage
- Quick similarity computation

### 02_tfidf_deep_dive.ipynb

- TF-IDF methodology explanation
- Preprocessing pipeline
- Vocabulary analysis
- OOV handling strategies
- Hyperparameter effects

### 03_word2vec_deep_dive.ipynb

- Word2Vec training walkthrough
- Embedding visualization
- Semantic relationship exploration
- Context window analysis
- Skip-gram vs CBOW comparison

### 04_comparison_analysis.ipynb

- Side-by-side TF-IDF vs Word2Vec
- Performance metrics
- Use case recommendations
- Visualization of results
- Error analysis

## Creating Notebooks

You can create these notebooks using the existing code:

```python
from semantic_similarity import Config
from semantic_similarity.preprocessing import setup_preprocessing_tools
from semantic_similarity.utils import load_corpus
from semantic_similarity.models import TFIDFModel, Word2VecModel

# Your notebook code here...
```

See `docs/api_reference.md` for complete API documentation.
