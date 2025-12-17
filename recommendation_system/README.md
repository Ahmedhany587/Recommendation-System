# Recommendation System Module

## Overview

A lightweight, bilingual (Arabic + English) product recommendation system using TF-IDF and lemmatization. Fetches product data dynamically from an external API.

---

## Module Structure

```
recommendation_system/
├── __init__.py           # Package initialization, exports main functions
├── config.py             # Configuration settings and weights
├── preprocessing.py      # Text normalization and cleaning
├── lemmatization.py      # English and Arabic lemmatization
├── utils.py              # API data fetching
├── vectorizer.py         # TF-IDF vectorization pipeline
├── recommender.py        # Main recommendation logic
└── README.md             # This file
```

---

## Quick Start

### Run the System

```bash
python run_test.py
```

The system will:
1. Prompt you for a query (English, Arabic, or mixed)
2. Fetch product data from the API
3. Return a list of recommended product IDs

### Example Output

```
PRODUCT RECOMMENDATION SYSTEM
================================================================================

Enter your query (product needs, business challenges, etc.)
Supports both English and Arabic
--------------------------------------------------------------------------------

Your query: secure file sharing and collaboration

Processing your request...

================================================================================
RECOMMENDED PRODUCT IDs:
================================================================================
[2, 5, 7]
================================================================================
```

---

## Module Descriptions

### `__init__.py`
Package entry point. Exports:
- `recommend()` - Get product recommendations
- `set_weights()` - Configure field weights
- `get_weights()` - Get current weights

### `config.py`
Configuration and settings:
- **WEIGHTS** - Field importance weights for scoring
- **VECTORIZER_PARAMS** - TF-IDF parameters
- Functions to update configuration dynamically

### `preprocessing.py`
Text preprocessing functions:
- `normalize_arabic()` - Normalize Arabic characters (Alef forms, diacritics, etc.)
- `is_arabic()` - Detect Arabic text
- `clean_text()` - Basic text cleaning

### `lemmatization.py`
Lemmatization for both languages:
- `lemmatize_english()` - NLTK-based English lemmatization with POS tagging
- `lemmatize_arabic()` - CAMeL Tools Arabic morphological analysis
- `lemmatize_text()` - Auto-detect language and lemmatize

### `utils.py`
Utility functions:
- `load_products()` - Fetch products from external API
- `join_services()` - Combine service names
- `extract_product_field()` - Safe field extraction

### `vectorizer.py`
TF-IDF vectorization pipeline:
- `preprocess_text()` - Complete preprocessing pipeline
- `build_corpora()` - Build text corpora from products
- `create_vectorizers()` - Create TF-IDF vectorizers
- `fit_vectorizers()` - Fit vectorizers and generate matrices

### `recommender.py`
Main recommendation engine:
- `recommend()` - Get product recommendations
- `initialize()` - Initialize the system with API data

---

## API Reference

### `recommend(query, top_k=3, return_ids_only=False)`

Get product recommendations for a query.

**Parameters:**
- `query` (str): Search query in English, Arabic, or mixed
- `top_k` (int): Number of recommendations to return
- `return_ids_only` (bool): If True, returns only product IDs

**Returns (when return_ids_only=True):**
```python
[2, 5, 7]  # List of product IDs
```

**Returns (when return_ids_only=False):**
```python
[
    {
        "product": {
            "id": 2,
            "name": "Product Name",
            "description_sale": "...",
            ...
        },
        "score": 2.45
    },
    ...
]
```

**Example:**
```python
from recommendation_system import recommend

# Get product IDs
ids = recommend("secure file sharing", top_k=3, return_ids_only=True)
print(ids)  # [2, 5, 7]

# Get full details
results = recommend("secure file sharing", top_k=3)
for r in results:
    print(f"{r['product']['name']}: {r['score']:.2f}")
```

### `set_weights(**kwargs)`

Update field weights dynamically to tune recommendations.

**Parameters:**
- `name` (float): Weight for product name matching
- `challenges` (float): Weight for business challenges matching
- `desc` (float): Weight for description matching
- `services` (float): Weight for services matching
- `flavor` (float): Weight for product flavor matching

**Example:**
```python
from recommendation_system import set_weights, get_weights

# View current weights
print(get_weights())

# Update weights to prioritize business challenges
set_weights(challenges=4.0, name=2.5)
```

---

## Features

### Preprocessing (`preprocessing.py`)
✅ Arabic normalization (Alef forms, Taa Marbuta, Yaa, diacritics)  
✅ Automatic language detection  
✅ Text cleaning and normalization  

### Lemmatization (`lemmatization.py`)
✅ English lemmatization with POS tagging
✅ Arabic morphological analysis using CAMeL Tools  
✅ Mixed language support (handles bilingual queries)  

### Vectorization (`vectorizer.py`)
✅ Multi-field TF-IDF vectorization
✅ Customizable n-gram ranges
✅ Efficient corpus building

### Recommendation (`recommender.py`)
✅ Weighted multi-field scoring
✅ Cosine similarity matching
✅ Dynamic API data fetching  
✅ Returns product IDs or full details  

---

## Configuration

### Default Weights

```python
WEIGHTS = {
    "name": 2.0,           # Product name matching
    "challenges": 3.0,      # Business challenges (most important)
    "desc": 2.0,           # Product description
    "services": 1.0,       # Included services
    "flavor": 0.5          # Product flavor/category
}
```

### Tuning Recommendations

Adjust weights to tune the recommendation behavior:

```python
from recommendation_system import set_weights

# Prioritize product name over everything else
set_weights(name=5.0, challenges=2.0)

# Focus on business challenges and ignore flavor
set_weights(challenges=5.0, flavor=0.0)
```

---

## Data Source

The system fetches product data from:
```
https://go-marketplace-test.cr.ejadtech.sa/subscription_package/products
```

Each product has the following structure:
```json
{
    "id": 2,
    "name": "Product Name",
    "description_sale": "Product description",
    "product_flavor": "category",
    "business_challenges_overview": "Challenges this solves",
    "included_services": [
        {"id": 1, "name": "Service Name"}
    ]
}
```

---

## Dependencies

Key dependencies (see `requirements.txt` for complete list):
- `scikit-learn` - TF-IDF vectorization and cosine similarity
- `nltk` - English lemmatization
- `camel_tools` - Arabic lemmatization
- `requests` - API data fetching
- `numpy` - Numerical operations

---

## Summary

### Architecture: Clean and modular  
### Language Support: English + Arabic  
### Data Source: External API  
### Output: Product IDs (list of integers)  
### Configuration: Tunable weights  

**Simple, lightweight, and production-ready!** 🚀
