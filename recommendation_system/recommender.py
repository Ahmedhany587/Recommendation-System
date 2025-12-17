# -*- coding: utf-8 -*-
"""
Main recommendation engine
Handles product recommendations using TF-IDF and cosine similarity
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .config import WEIGHTS
from .utils import load_products
from .vectorizer import (
    preprocess_text,
    build_corpora,
    create_vectorizers,
    fit_vectorizers
)

# Global state (loaded once at module import)
_products_data = None
_vectorizers = None
_tfidf_matrices = None

def initialize(verbose=True):
    """
    Initialize the recommendation system.
    Fetches products from API and fits TF-IDF vectorizers.
    
    Args:
        verbose: If True, prints progress messages
    """
    global _products_data, _vectorizers, _tfidf_matrices
    
    if verbose:
        print("Initializing recommendation system...", flush=True)
    
    # Load products from API
    if verbose:
        print("  ⏳ Fetching products from API...", end=" ", flush=True)
    _products_data = load_products()
    if verbose:
        print(f"✅ {len(_products_data)} products loaded", flush=True)
    
    # Build corpora
    if verbose:
        print("  ⏳ Processing product data...", end=" ", flush=True)
    corpora = build_corpora(_products_data)
    if verbose:
        print("✅ Done", flush=True)
    
    # Create and fit vectorizers
    if verbose:
        print("  ⏳ Building search index...", end=" ", flush=True)
    _vectorizers = create_vectorizers()
    _tfidf_matrices = fit_vectorizers(_vectorizers, corpora)
    if verbose:
        print("✅ Done", flush=True)
    
    if verbose:
        print("✅ System ready!", flush=True)

def recommend(query, top_k=3, return_ids_only=False, verbose=False):
    """
    Recommend products based on query using TF-IDF and cosine similarity.
    
    Args:
        query: User search query (English, Arabic, or mixed)
        top_k: Number of top recommendations to return
        return_ids_only: If True, returns only product IDs as a list of integers
        verbose: If True, prints progress messages during initialization
    
    Returns:
        If return_ids_only=True: List of product IDs [2, 5, 7]
        If return_ids_only=False: List of dictionaries with product and score
    
    Example:
        >>> ids = recommend("secure file sharing", top_k=3, return_ids_only=True)
        >>> print(ids)
        [2, 5, 7]
    """
    # Initialize if not already done
    if _products_data is None:
        initialize(verbose=verbose)
    
    # Preprocess query
    q = preprocess_text(query)
    
    # Transform query using each vectorizer
    q_vectors = {}
    for field_name, vectorizer in _vectorizers.items():
        q_vectors[field_name] = vectorizer.transform([q])
    
    # Calculate cosine similarities for each field
    similarities = {}
    for field_name, q_vector in q_vectors.items():
        matrix = _tfidf_matrices[field_name]
        similarities[field_name] = cosine_similarity(q_vector, matrix).flatten()
    
    # Calculate weighted final scores
    final_scores = (
        WEIGHTS["name"] * similarities["name"] +
        WEIGHTS["challenges"] * similarities["challenges"] +
        WEIGHTS["desc"] * similarities["desc"] +
        WEIGHTS["services"] * similarities["services"] +
        WEIGHTS["flavor"] * similarities["flavor"]
    )
    
    # Get top K results
    top_idx = np.argsort(final_scores)[::-1][:top_k]
    
    if return_ids_only:
        # Return only product IDs as a list of integers
        return [int(_products_data[i]["id"]) for i in top_idx]
    else:
        # Return full product details with scores
        return [
            {
                "product": _products_data[i],
                "score": float(final_scores[i])
            }
            for i in top_idx
        ]
