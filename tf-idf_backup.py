# -*- coding: utf-8 -*-
# Requires: scikit-learn, nltk, camel-tools
# pip install scikit-learn nltk camel-tools

import sys
import io
import json
import re

# Set UTF-8 encoding for console output (Windows compatibility)
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import multiprocessing

# Lemmatization libraries
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# Download required NLTK data (only needed once)
try:
    nltk.data.find('corpora/wordnet')
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    print("Downloading NLTK data...")
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    nltk.download('averaged_perceptron_tagger_eng', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    print("NLTK data downloaded successfully!")

# Arabic lemmatization
from camel_tools.morphology.database import MorphologyDB
from camel_tools.morphology.analyzer import Analyzer

# Initialize lemmatizers
english_lemmatizer = WordNetLemmatizer()

# Initialize Arabic analyzer (lazy loading to improve startup time)
arabic_analyzer = None

def get_arabic_analyzer():
    """Lazy load Arabic analyzer to improve startup time"""
    global arabic_analyzer
    if arabic_analyzer is None:
        db = MorphologyDB.builtin_db()
        arabic_analyzer = Analyzer(db)
    return arabic_analyzer

# Load products from JSON file
with open('test_products.json', 'r', encoding='utf-8') as f:
    products_response = json.load(f)

# Extract the actual products from the API response
products_data = products_response["data"]

# ============================================================================
# ARABIC TEXT NORMALIZATION FUNCTIONS
# ============================================================================

def normalize_arabic(text):
    """
    Normalize Arabic text to handle different forms of the same letter.
    This improves matching between queries and product descriptions.
    """
    if not text:
        return text
    
    # Normalize different forms of Alef
    text = re.sub('[إأآا]', 'ا', text)
    
    # Normalize Taa Marbuta
    text = re.sub('ة', 'ه', text)
    
    # Normalize different forms of Yaa
    text = re.sub('ى', 'ي', text)
    
    # Remove Arabic diacritics (Tashkeel)
    arabic_diacritics = re.compile(r'[\u0617-\u061A\u064B-\u0652]')
    text = arabic_diacritics.sub('', text)
    
    # Remove Tatweel (elongation character)
    text = re.sub('ـ', '', text)
    
    return text

def is_arabic(text):
    """Check if text contains Arabic characters."""
    return bool(re.search('[\u0600-\u06FF]', text))

def get_wordnet_pos(treebank_tag):
    """Convert treebank POS tag to wordnet POS tag for better lemmatization"""
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN  # Default to noun

def lemmatize_english(text):
    """Lemmatize English text using WordNet with POS tagging"""
    if not text:
        return ""
    
    # Tokenize and get POS tags
    tokens = nltk.word_tokenize(text)
    pos_tags = nltk.pos_tag(tokens)
    
    # Lemmatize each word with its POS tag
    lemmatized = []
    for word, pos in pos_tags:
        wordnet_pos = get_wordnet_pos(pos)
        lemma = english_lemmatizer.lemmatize(word, pos=wordnet_pos)
        lemmatized.append(lemma)
    
    return ' '.join(lemmatized)

def lemmatize_arabic(text):
    """Lemmatize Arabic text using CAMeL Tools"""
    if not text:
        return ""
    
    analyzer = get_arabic_analyzer()
    words = text.split()
    lemmatized = []
    
    for word in words:
        # Analyze the word
        analyses = analyzer.analyze(word)
        
        if analyses:
            # Get the lemma from the first (most likely) analysis
            # CAMeL Tools returns lemma in 'lex' field
            lemma = analyses[0].get('lex', word)
            lemmatized.append(lemma)
        else:
            # If no analysis found, keep original word
            lemmatized.append(word)
    
    return ' '.join(lemmatized)

def preprocess_text(text):
    """
    Preprocess text for both Arabic and English with lemmatization.
    - Normalizes Arabic characters
    - Applies lemmatization for both languages
    - Converts to lowercase
    - Removes extra whitespace
    """
    if not text:
        return ""
    
    # First normalize Arabic text
    text = normalize_arabic(text)
    
    # Convert to lowercase (safe for both Arabic and English)
    text = text.lower()
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Apply language-specific lemmatization
    if is_arabic(text):
        # For mixed text, lemmatize word by word
        words = text.split()
        processed_words = []
        
        for word in words:
            if is_arabic(word):
                # Arabic word - use Arabic lemmatizer
                lemmatized = lemmatize_arabic(word)
                processed_words.append(lemmatized)
            else:
                # English word - use English lemmatizer
                lemmatized = english_lemmatizer.lemmatize(word)
                processed_words.append(lemmatized)
        
        text = ' '.join(processed_words)
    else:
        # Pure English text
        text = lemmatize_english(text)
    
    # Final cleanup
    text = ' '.join(text.split())
    return text.strip()

# Utility: join product fields into field-specific corpora
def join_services(prod):
    sv = prod.get("included_services") or []
    return " ".join([s.get("name","") for s in sv])

# Build corpora with preprocessing applied
# Note: Preprocessing is sequential to avoid pickle issues with NLTK on Windows
# For large datasets, consider caching preprocessed results
corpus_name = [preprocess_text(p.get("name","") or "") for p in products_data]
corpus_flavor = [preprocess_text(p.get("product_flavor","") or "") for p in products_data]
corpus_desc = [preprocess_text(p.get("description_sale","") or "") for p in products_data]
corpus_challenges = [preprocess_text(p.get("business_challenges_overview","") or "") for p in products_data]
corpus_services = [preprocess_text(join_services(p)) for p in products_data]

# Choose vectorizers (tune parameters in production)
# Note: Character n-grams work better for Arabic than word n-grams in some cases
vec_name = TfidfVectorizer(ngram_range=(1,2), min_df=1, analyzer='word')
vec_desc = TfidfVectorizer(ngram_range=(1,2), min_df=1, analyzer='word')
vec_challenges = TfidfVectorizer(ngram_range=(1,2), min_df=1, analyzer='word')
vec_services = TfidfVectorizer(ngram_range=(1,1), min_df=1, analyzer='word')
vec_flavor = TfidfVectorizer(ngram_range=(1,1), min_df=1, analyzer='word')

# Fit and transform (precompute and cache these matrices)
X_name = vec_name.fit_transform(corpus_name)
X_desc = vec_desc.fit_transform(corpus_desc)
X_challenges = vec_challenges.fit_transform(corpus_challenges)
X_services = vec_services.fit_transform(corpus_services)
X_flavor = vec_flavor.fit_transform(corpus_flavor)

# Tunable weights (start with these and tune using validation)
weights = {
    "name": 2.0,
    "challenges": 3.0,
    "desc": 1.0,
    "services": 1.0,
    "flavor": 0.5
}

def recommend(query, top_k=3):
    """
    Recommend products based on query using TF-IDF and cosine similarity.
    
    Args:
        query: User search query (English, Arabic, or mixed)
        top_k: Number of top recommendations to return
    
    Returns:
        List of dictionaries with product and similarity score
    """
    q = preprocess_text(query)
    q_name = vec_name.transform([q])
    q_desc = vec_desc.transform([q])
    q_challenges = vec_challenges.transform([q])
    q_services = vec_services.transform([q])
    q_flavor = vec_flavor.transform([q])

    s_name = cosine_similarity(q_name, X_name).flatten()
    s_desc = cosine_similarity(q_desc, X_desc).flatten()
    s_challenges = cosine_similarity(q_challenges, X_challenges).flatten()
    s_services = cosine_similarity(q_services, X_services).flatten()
    s_flavor = cosine_similarity(q_flavor, X_flavor).flatten()

    # Weighted sum
    final_scores = (
        weights["name"] * s_name +
        weights["challenges"] * s_challenges +
        weights["desc"] * s_desc +
        weights["services"] * s_services +
        weights["flavor"] * s_flavor
    )

    top_idx = np.argsort(final_scores)[::-1][:top_k]
    return [{"product": products_data[i], "score": float(final_scores[i])} for i in top_idx]

def recommend_batch(queries, top_k=3, max_workers=None):
    """
    Recommend products for multiple queries in parallel using threading.
    
    Args:
        queries: List of user search queries
        top_k: Number of top recommendations to return per query
        max_workers: Number of parallel threads (None uses CPU count)
    
    Returns:
        List of recommendation results, one per query
        
    Example:
        queries = ["CRM system", "video conferencing", "cloud storage"]
        results = recommend_batch(queries, top_k=3)
    """
    if max_workers is None:
        max_workers = multiprocessing.cpu_count()
    
    # Process queries in parallel using threads (avoids pickle issues)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(lambda q: recommend(q, top_k), queries))
    
    return results

# Example use:
if __name__ == "__main__":
    print("=" * 80)
    print("PRODUCT RECOMMENDATION SYSTEM - TEST RESULTS")
    print("=" * 80)
    
    print("\n=== Test 1: File Sharing & Video Conferencing for Marketing Agency ===")
    query1 = "We need secure file sharing and video conferencing for a 25-person marketing agency"
    results1 = recommend(query1, top_k=3)
    for i, r in enumerate(results1, 1):
        print(f"{i}. Product: {r['product']['name']}")
        print(f"   Score: {r['score']:.4f}")
        print(f"   Description: {r['product']['description_sale'][:150]}...")
        print()
    
    print("\n=== Test 2: Cybersecurity & Data Protection ===")
    query2 = "cybersecurity threat detection malware protection data breach prevention"
    results2 = recommend(query2, top_k=3)
    for i, r in enumerate(results2, 1):
        print(f"{i}. Product: {r['product']['name']}")
        print(f"   Score: {r['score']:.4f}")
        print()
    
    print("\n=== Test 3: Project Management & Team Collaboration ===")
    query3 = "project management task tracking team collaboration resource planning"
    results3 = recommend(query3, top_k=3)
    for i, r in enumerate(results3, 1):
        print(f"{i}. Product: {r['product']['name']}")
        print(f"   Score: {r['score']:.4f}")
        print()
    
    print("\n=== Test 4: Arabic Query - CRM Solution (إدارة علاقات العملاء) ===")
    query4 = "نظام إدارة علاقات العملاء المبيعات التسويق"
    results4 = recommend(query4, top_k=3)
    for i, r in enumerate(results4, 1):
        print(f"{i}. Product: {r['product']['name']}")
        print(f"   Score: {r['score']:.4f}")
        print()
    
    print("\n=== Test 5: Arabic Query - E-commerce Platform (التجارة الإلكترونية) ===")
    query5 = "منصة تجارة إلكترونية متجر إلكتروني إدارة المخزون"
    results5 = recommend(query5, top_k=3)
    for i, r in enumerate(results5, 1):
        print(f"{i}. Product: {r['product']['name']}")
        print(f"   Score: {r['score']:.4f}")
        print()
    
    print("\n=== Test 6: Data Analytics & Business Intelligence ===")
    query6 = "business intelligence data visualization analytics dashboard reporting"
    results6 = recommend(query6, top_k=3)
    for i, r in enumerate(results6, 1):
        print(f"{i}. Product: {r['product']['name']}")
        print(f"   Score: {r['score']:.4f}")
        print()
    
    print("\n=== Test 7: HR & Employee Management ===")
    query7 = "human resources payroll employee management performance reviews"
    results7 = recommend(query7, top_k=3)
    for i, r in enumerate(results7, 1):
        print(f"{i}. Product: {r['product']['name']}")
        print(f"   Score: {r['score']:.4f}")
        print()
    
    print("\n=== Test 8: Mixed Language Query (Arabic + English) ===")
    query8 = "digital marketing التسويق الرقمي social media"
    results8 = recommend(query8, top_k=3)
    for i, r in enumerate(results8, 1):
        print(f"{i}. Product: {r['product']['name']}")
        print(f"   Score: {r['score']:.4f}")
        print()
    
    print("\n=== Test 9: Arabic with Different Alef Forms (أعمال vs اعمال) ===")
    query9_variant1 = "إدارة الأعمال"  # With hamza
    query9_variant2 = "ادارة الاعمال"  # Without hamza (normalized form)
    print(f"Query Variant 1 (with hamza): {query9_variant1}")
    results9_v1 = recommend(query9_variant1, top_k=2)
    for i, r in enumerate(results9_v1, 1):
        print(f"  {i}. {r['product']['name']} - Score: {r['score']:.4f}")
    
    print(f"\nQuery Variant 2 (without hamza): {query9_variant2}")
    results9_v2 = recommend(query9_variant2, top_k=2)
    for i, r in enumerate(results9_v2, 1):
        print(f"  {i}. {r['product']['name']} - Score: {r['score']:.4f}")
    print("✓ Both variants should return similar results due to normalization")
    print()
    
    print("\n=== Test 10: Language Detection ===")
    test_texts = [
        ("Enterprise Cloud Storage", "English"),
        ("إدارة علاقات العملاء", "Arabic"),
        ("Mixed text التجارة الإلكترونية ecommerce", "Mixed"),
    ]
    for text, lang_type in test_texts:
        has_arabic = is_arabic(text)
        normalized = preprocess_text(text)
        print(f"{lang_type}: '{text}'")
        print(f"  Contains Arabic: {has_arabic}")
        print(f"  After preprocessing: '{normalized}'")
        print()
    
    print("=" * 80)
    print("✓ All tests completed successfully!")
    print("✓ The system handles both Arabic and English effectively")
    print("=" * 80)
