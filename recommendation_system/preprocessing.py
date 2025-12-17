# -*- coding: utf-8 -*-
"""
Text preprocessing and normalization functions
Handles Arabic text normalization and general text cleaning
"""

import re

def normalize_arabic(text):
    """
    Normalize Arabic text to handle different forms of the same letter.
    This improves matching between queries and product descriptions.
    
    Args:
        text: Arabic text to normalize
    
    Returns:
        Normalized Arabic text
    
    Normalizations applied:
        - Alef forms (إأآا) → ا
        - Taa Marbuta (ة) → ه
        - Yaa forms (ى) → ي
        - Remove diacritics (Tashkeel)
        - Remove Tatweel (elongation)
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
    """
    Check if text contains Arabic characters.
    
    Args:
        text: Text to check
    
    Returns:
        True if text contains Arabic characters, False otherwise
    """
    return bool(re.search('[\u0600-\u06FF]', text))

def clean_text(text):
    """
    Basic text cleaning: lowercase and remove extra whitespace
    
    Args:
        text: Text to clean
    
    Returns:
        Cleaned text
    """
    if not text:
        return ""
    
    # Convert to lowercase (safe for both Arabic and English)
    text = text.lower()
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text.strip()
