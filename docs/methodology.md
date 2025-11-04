# Methodology

## Overview

This toolkit implements two approaches for computing semantic similarity between terms:

1. **TF-IDF**: Sparse vector representation based on term frequency
2. **Word2Vec**: Dense embeddings learned from context windows

---

## TF-IDF Approach

### Core Concept

TF-IDF weighs terms by their importance in documents vs. the entire corpus:

- **TF (Term Frequency)**: How often a term appears in a document
- **IDF (Inverse Document Frequency)**: How rare a term is across all documents

### Implementation Details

**Preprocessing:**

- Tokenization (NLTK or regex-based)
- Lowercasing
- Number normalization (`<NUM>` token)
- Stopword removal (optional: keep 'not')
- Lemmatization (reduces words to base form)

**Vectorization:**

- Creates sparse document-term matrix
- Supports n-grams (unigrams, bigrams, trigrams)
- Min document frequency threshold filters rare terms

**Similarity Calculation:**

- Cosine similarity between TF-IDF vectors
- Range: [0, 1] (higher = more similar)

### OOV Handling

When terms aren't in the vocabulary:

1. **Multi-word decomposition**: Average component word vectors
2. **Fuzzy matching**: Find similar vocabulary terms via substring/prefix/suffix
3. **Fallback**: Return 0 if no representation possible

---

## Word2Vec Approach

### Core Concept

Word2Vec learns dense vector representations by predicting context words:

- **Skip-gram**: Predicts context from target word (used here)
- **CBOW**: Predicts target from context

### Implementation Details

**Preprocessing:**

- Similar to TF-IDF but less aggressive
- Stopwords often kept (provide useful context)
- Lemmatization optional

**Training:**

- Neural network with single hidden layer
- Context window (e.g., 10 words each side)
- Negative sampling for efficiency
- Multiple epochs over corpus

**Similarity Calculation:**

- Cosine similarity between embedding vectors
- Range: [-1, 1] (higher = more similar)

### OOV Handling

More sophisticated than TF-IDF:

1. **Single word**: Direct lookup
2. **Phrase**: Try joined tokens (e.g., `new_york`)
3. **Component averaging**: Average vectors of known tokens
4. **Character n-grams**: Match substrings with vocab words
5. **Fallback**: Return 0

---

## Key Differences

| Aspect | TF-IDF | Word2Vec |
|--------|--------|----------|
| **Vector Type** | Sparse (~2M dimensions) | Dense (100-400 dimensions) |
| **Training** | Statistical (document frequency) | Neural (context prediction) |
| **Semantic Capture** | Co-occurrence in docs | Contextual relationships |
| **OOV Handling** | Fuzzy matching | Character n-grams + averaging |
| **Speed** | Fast (no training) | Slower (requires training) |
| **Performance** | Good for exact matches | Better for semantic similarity |

---

## Evaluation Metrics

- **Spearman Correlation**: Rank-order correlation with gold standard
- **Pearson Correlation**: Linear correlation
- **MAE/MSE**: Direct prediction error
