"""
Corpus loading and preprocessing utilities.
"""

from nltk.tokenize import sent_tokenize
from semantic_similarity.preprocessing.normalizers import preprocess_line


def load_corpus(corpus_path, tools, sentences_per_doc=50, verbose=True, 
                progress_interval=100000, **preprocess_kwargs):
    """
    Load and preprocess corpus with sentence grouping.
    
    Args:
        corpus_path: Path to corpus text file
        tools: Preprocessing tools dict
        sentences_per_doc: Number of sentences per pseudo-document
        verbose: Print progress messages
        progress_interval: Print every N sentences
        **preprocess_kwargs: Additional args for preprocess_line
        
    Returns:
        List of tokenized documents
    """
    if verbose:
        print(f"Loading corpus from {corpus_path}...")
    
    with open(corpus_path, 'r', encoding='utf-8') as f:
        corpus_text = f.read()
    
    if verbose:
        print("Splitting into sentences and preprocessing...")
    
    # Tokenize into sentences
    sentences = sent_tokenize(corpus_text)
    processed_sentences = []
    
    for i, sentence in enumerate(sentences):
        s = sentence.strip()
        
        # Skip section headers
        if s.startswith('=') and s.endswith('='):
            continue
        
        if not s:
            continue
        
        # Preprocess sentence
        tokens = preprocess_line(s, tools, **preprocess_kwargs)
        
        if tokens:
            processed_sentences.append(tokens)
        
        # Progress update
        if verbose and (i + 1) % progress_interval == 0:
            print(f"  Processed {i + 1:,} sentences")
    
    if verbose:
        print(f"  Total sentences processed: {len(processed_sentences):,}")
    
    # Group sentences into pseudo-documents
    if sentences_per_doc == 1:
        # Each sentence is a document
        corpus = processed_sentences
    else:
        corpus = []
        for i in range(0, len(processed_sentences), sentences_per_doc):
            # Merge sentences
            doc_tokens = []
            for sent in processed_sentences[i:i + sentences_per_doc]:
                doc_tokens.extend(sent)
            if doc_tokens:
                corpus.append(doc_tokens)
    
    if verbose:
        print(f"  Created {len(corpus):,} pseudo-documents")
    
    return corpus
