# Data Directory

This directory contains the data files for the semantic similarity toolkit.

## Corpus File

The WikiText-103 corpus is required for training models but is too large for GitHub (171 MB).

**Download the corpus:**

```bash
# Option 1: Download from Hugging Face
wget https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-103-raw-v1.zip
unzip wikitext-103-raw-v1.zip
mv wikitext-103-raw/wiki.train.raw data/WikiText_103.txt

# Option 2: Use any large text corpus
# Place your corpus as: data/WikiText_103.txt
```

## Included Files

- `CW1_examples.csv` - Example word pairs for testing
- `CW1_examples_gold.csv` - Gold standard similarity scores
- `CW1_testdata.csv` - Test data for evaluation

## Corpus Format

The corpus should be:
- Plain text file (UTF-8 encoded)
- One sentence per line or continuous text
- At least 10-100 MB for good Word2Vec training
- WikiText-103 recommended for best results
