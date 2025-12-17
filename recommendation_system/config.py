# -*- coding: utf-8 -*-
"""
Configuration settings for the recommendation system
"""

import sys
import io

# Set UTF-8 encoding for console output (Windows compatibility)
# Only set if not already wrapped to avoid "I/O operation on closed file" errors
if sys.platform == 'win32' and not isinstance(sys.stdout, io.TextIOWrapper):
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    except (ValueError, AttributeError):
        pass  # Already set or not available

# Tunable weights for different fields
# Higher weight = more important for recommendations
WEIGHTS = {
    "name": 2.0,           # Product name matching
    "challenges": 3.0,      # Business challenges (most important)
    "desc": 2.0,           # Product description
    "services": 1.0,       # Included services
    "flavor": 0.5          # Product flavor/category (least important)
}

# TF-IDF vectorizer parameters
VECTORIZER_PARAMS = {
    "name": {
        "ngram_range": (1, 2),
        "min_df": 1,
        "analyzer": 'word'
    },
    "desc": {
        "ngram_range": (1, 2),
        "min_df": 1,
        "analyzer": 'word'
    },
    "challenges": {
        "ngram_range": (1, 2),
        "min_df": 1,
        "analyzer": 'word'
    },
    "services": {
        "ngram_range": (1, 1),
        "min_df": 1,
        "analyzer": 'word'
    },
    "flavor": {
        "ngram_range": (1, 1),
        "min_df": 1,
        "analyzer": 'word'
    }
}

def set_weights(name=None, challenges=None, desc=None, services=None, flavor=None):
    """
    Update field weights dynamically
    
    Args:
        name: Weight for product name matching
        challenges: Weight for business challenges matching
        desc: Weight for description matching
        services: Weight for services matching
        flavor: Weight for product flavor matching
    """
    if name is not None:
        WEIGHTS["name"] = name
    if challenges is not None:
        WEIGHTS["challenges"] = challenges
    if desc is not None:
        WEIGHTS["desc"] = desc
    if services is not None:
        WEIGHTS["services"] = services
    if flavor is not None:
        WEIGHTS["flavor"] = flavor

def get_weights():
    """Get current field weights"""
    return WEIGHTS.copy()
