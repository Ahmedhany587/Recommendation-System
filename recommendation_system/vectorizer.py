# -*- coding: utf-8 -*-
"""
TF-IDF vectorization and text processing pipeline
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from .preprocessing import normalize_arabic, clean_text
from .lemmatization import lemmatize_text
from .utils import extract_product_field
from .config import VECTORIZER_PARAMS

def preprocess_text(text):
    """
    Complete preprocessing pipeline for text.
    Combines normalization, cleaning, and lemmatization.
    
    Args:
        text: Text to preprocess
    
    Returns:
        Preprocessed text ready for vectorization
    
    Pipeline:
        1. Arabic normalization
        2. Lowercase + whitespace cleaning
        3. Lemmatization (language-specific)
    """
    if not text:
        return ""
    
    # First normalize Arabic text
    text = normalize_arabic(text)
    
    # Clean text (lowercase, whitespace)
    text = clean_text(text)
    
    # Apply lemmatization
    text = lemmatize_text(text)
    
    # Final cleanup
    text = ' '.join(text.split())
    return text.strip()

def build_corpora(products_data):
    """
    Build text corpora from product data for each field.
    
    Args:
        products_data: List of product dictionaries
    
    Returns:
        Dictionary with corpus for each field:
        {
            "name": [text1, text2, ...],
            "flavor": [text1, text2, ...],
            ...
        }
    """
    fields = ["name", "product_flavor", "description_sale", 
              "business_challenges_overview", "services"]
    field_keys = ["name", "flavor", "desc", "challenges", "services"]
    
    corpora = {}
    
    for field, key in zip(fields, field_keys):
        corpus = []
        for product in products_data:
            text = extract_product_field(product, field)
            preprocessed = preprocess_text(text)
            corpus.append(preprocessed)
        corpora[key] = corpus
    
    return corpora

def create_vectorizers():
    """
    Create TF-IDF vectorizers for each field.
    
    Returns:
        Dictionary of vectorizers: {field_name: vectorizer}
    """
    vectorizers = {}
    
    for field_name, params in VECTORIZER_PARAMS.items():
        vectorizers[field_name] = TfidfVectorizer(**params)
    
    return vectorizers

def fit_vectorizers(vectorizers, corpora):
    """
    Fit vectorizers on corpora and generate TF-IDF matrices.
    
    Args:
        vectorizers: Dictionary of TfidfVectorizer instances
        corpora: Dictionary of text corpora
    
    Returns:
        Dictionary of fitted TF-IDF matrices: {field_name: matrix}
    """
    matrices = {}
    
    for field_name, vectorizer in vectorizers.items():
        corpus = corpora[field_name]
        matrices[field_name] = vectorizer.fit_transform(corpus)
    
    return matrices
