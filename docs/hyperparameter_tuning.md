# Hyperparameter Tuning Guide

## Overview

Both TF-IDF and Word2Vec models have several hyperparameters that significantly impact performance. This guide covers systematic tuning strategies.

---

## TF-IDF Hyperparameters

### Key Parameters

**`min_df` (Minimum Document Frequency)**

- Filters rare terms appearing in fewer than N documents
- **Range**: 1-10
- **Effect**: Higher = smaller vocabulary, less noise
- **Recommendation**: Start with 2-3 for medium corpora

**`max_features` (Vocabulary Size)**

- Limits vocabulary to most frequent terms
- **Range**: 1000-50000 or None
- **Effect**: Controls sparsity and memory
- **Recommendation**: Use None unless memory constrained

**`ngram_range` (N-gram Range)**

- Captures multi-word sequences
- **Options**: (1,1), (1,2), (1,3)
- **Effect**: (1,2) captures phrases like "machine_learning"
- **Recommendation**: (1,2) for most tasks

### Tuning Strategy

```yaml
# config.yaml
hyperparameter_tuning:
  enabled: true
  tfidf_search:
    min_df: [1, 2, 3, 5]
    ngram_range: [[1, 1], [1, 2], [1, 3]]
```

**Grid Search:**

```bash
python -m cli.main tune --model tfidf
```

**Typical Best Ranges:**

- `min_df`: 2-3
- `ngram_range`: (1, 2)

---

## Word2Vec Hyperparameters

### Key Parameters

**`vector_size` (Embedding Dimensions)**

- Dimensionality of learned vectors
- **Range**: 100-400
- **Effect**: Higher = more capacity but slower
- **Recommendation**: 200-300 for most tasks

**`window` (Context Window Size)**

- Words to left/right for context
- **Range**: 5-20
- **Effect**: Larger = broader semantic relationships
- **Recommendation**: 10-15 for general text

**`min_count` (Minimum Word Frequency)**

- Ignore words appearing less than N times
- **Range**: 1-5
- **Effect**: Higher = smaller vocabulary
- **Recommendation**: 1-2 for semantic similarity tasks

**`epochs` (Training Iterations)**

- Number of passes over corpus
- **Range**: 10-30
- **Effect**: More = better learning but slower
- **Recommendation**: 15-20

**`sg` (Architecture)**

- 1 = Skip-gram, 0 = CBOW
- **Effect**: Skip-gram better for rare words
- **Recommendation**: 1 (skip-gram) for most tasks

**`negative` (Negative Sampling)**

- Number of negative samples per positive
- **Range**: 5-20
- **Effect**: Higher = better quality but slower
- **Recommendation**: 5-15

### Tuning Strategy

```yaml
# config.yaml
hyperparameter_tuning:
  enabled: true
  word2vec_search:
    vector_size: [100, 200, 300, 400]
    window: [5, 10, 15, 20]
    min_count: [1, 2, 3]
    epochs: [10, 15, 20, 25]
```

**Grid Search:**

```bash
python -m cli.main tune --model word2vec --iterations 20
```

**Typical Best Ranges:**

- `vector_size`: 200-300
- `window`: 10-15
- `min_count`: 1-2
- `epochs`: 15-20
- `sg`: 1
- `negative`: 5-10

---

## Preprocessing Parameters

### Impact on Both Models

**`tokenizer_method`**

- NLTK vs. regex tokenization
- **Effect**: Regex preserves compounds (co-worker)
- **Recommendation**: 'regexp' for technical text

**`keep_not_stopword`**

- Whether to keep 'not' in stopwords
- **Effect**: Preserves negation context
- **Recommendation**: True for TF-IDF, False for Word2Vec

**`use_lemmatization`**

- Reduce words to base form
- **Effect**: Reduces vocabulary size
- **Recommendation**: True for TF-IDF, False for Word2Vec

**`sentences_per_doc`**

- Sentence grouping for pseudo-documents
- **Range**: 1-100
- **Effect**: Affects TF-IDF document statistics
- **Recommendation**: 50 for medium corpora

---

## Phrase Detection

**`min_count`**

- Minimum phrase occurrences
- **Range**: 2-10
- **Recommendation**: 5

**`threshold`**

- Phrase formation threshold
- **Range**: 5-20
- **Effect**: Higher = stricter phrase requirements
- **Recommendation**: 10

---

## Evaluation Workflow

1. **Baseline**: Run with default parameters
2. **Single param**: Vary one parameter at a time
3. **Grid search**: Test combinations of top performers
4. **Validation**: Evaluate on held-out test set

**Metrics Priority:**

1. Spearman correlation (primary)
2. Pearson correlation (secondary)
3. MAE (interpretability)

---

## Example Tuning Session

```bash
# Step 1: Baseline
python -m cli.main run --model tfidf --evaluate

# Step 2: Tune TF-IDF
python -m cli.main tune --model tfidf

# Step 3: Update config with best params
# Edit config.yaml with tuning results

# Step 4: Final evaluation
python -m cli.main run --model tfidf --evaluate --output final_results.csv
```

---

## Performance Tips

1. **Start simple**: Use defaults first
2. **One at a time**: Isolate parameter effects
3. **Use validation set**: Don't overfit to test data
4. **Consider tradeoffs**: Speed vs. accuracy
5. **Document results**: Track all experiments
