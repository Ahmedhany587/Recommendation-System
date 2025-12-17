# -*- coding: utf-8 -*-
"""
Lemmatization functions for English and Arabic
Uses NLTK for English and CAMeL Tools for Arabic (lazy loaded)
"""

# Lazy imports to improve startup time
_nltk = None
_english_lemmatizer = None
_arabic_analyzer = None
_camel_tools = None

def _ensure_nltk():
    """Lazy load NLTK and download required data"""
    global _nltk, _english_lemmatizer

    if _nltk is not None:
        return

    try:
        import nltk as nltk_module
        from nltk.stem import WordNetLemmatizer

        _nltk = nltk_module

        # Download required NLTK data (only if not already present)
        _nltk.data.find('corpora/wordnet')
        _nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        # Silent download
        _nltk.download('wordnet', quiet=True)
        _nltk.download('omw-1.4', quiet=True)
        _nltk.download('averaged_perceptron_tagger_eng', quiet=True)
        _nltk.download('punkt_tab', quiet=True)
    
    # Initialize English lemmatizer
    _english_lemmatizer = WordNetLemmatizer()

def _ensure_camel():
    """Lazy load CAMeL Tools"""
    global _camel_tools, _arabic_analyzer

    if _camel_tools is not None:
        return

    try:
        from camel_tools.morphology.database import MorphologyDB
        from camel_tools.morphology.analyzer import Analyzer

        _camel_tools = True
    except ImportError:
        _camel_tools = False
        return

    if _arabic_analyzer is None:
        db = MorphologyDB.builtin_db()
        _arabic_analyzer = Analyzer(db)

def _is_arabic(text):
    """Check if text contains Arabic characters (imported here to avoid circular import)"""
    import re
    return bool(re.search('[\u0600-\u06FF]', text))

def _get_wordnet_pos(treebank_tag):
    """
    Convert treebank POS tag to wordnet POS tag for better lemmatization.
    
    Args:
        treebank_tag: POS tag from NLTK's pos_tag
    
    Returns:
        WordNet POS tag
    """
    from nltk.corpus import wordnet
    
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
    """
    Lemmatize English text using WordNet with POS tagging.
    
    Args:
        text: English text to lemmatize
    
    Returns:
        Lemmatized text
    
    Examples:
        "running quickly" → "run quickly"
        "better products" → "good product"
    """
    if not text:
        return ""
    
    # Lazy load NLTK
    _ensure_nltk()
    
    # Tokenize and get POS tags
    tokens = _nltk.word_tokenize(text)
    pos_tags = _nltk.pos_tag(tokens)
    
    # Lemmatize each word with its POS tag
    lemmatized = []
    for word, pos in pos_tags:
        wordnet_pos = _get_wordnet_pos(pos)
        lemma = _english_lemmatizer.lemmatize(word, pos=wordnet_pos)
        lemmatized.append(lemma)
    
    return ' '.join(lemmatized)

def lemmatize_arabic(text):
    """
    Lemmatize Arabic text using CAMeL Tools.
    Extracts root forms from Arabic words.
    
    Args:
        text: Arabic text to lemmatize
    
    Returns:
        Lemmatized text with root forms
    
    Examples:
        "يكتبون" → "كَتَب"
        "إدارة علاقات العملاء" → "أَدار عَلاقَة عَمِيل"
    """
    if not text:
        return ""
    
    # Lazy load CAMeL Tools
    _ensure_camel()
    
    words = text.split()
    lemmatized = []
    
    for word in words:
        # Analyze the word
        analyses = _arabic_analyzer.analyze(word)
        
        if analyses:
            # Get the lemma from the first (most likely) analysis
            # CAMeL Tools returns lemma in 'lex' field
            lemma = analyses[0].get('lex', word)
            lemmatized.append(lemma)
        else:
            # If no analysis found, keep original word
            lemmatized.append(word)
    
    return ' '.join(lemmatized)

def lemmatize_text(text):
    """
    Lemmatize text in any language (English, Arabic, or mixed).
    Automatically detects language and applies appropriate lemmatization.
    
    Args:
        text: Text to lemmatize
    
    Returns:
        Lemmatized text
    """
    if not text:
        return ""
    
    # Apply language-specific lemmatization
    if _is_arabic(text):
        # For mixed text, lemmatize word by word
        _ensure_nltk()  # Need basic lemmatizer for English words
        
        words = text.split()
        processed_words = []
        
        for word in words:
            if _is_arabic(word):
                # Arabic word - use Arabic lemmatizer
                lemmatized = lemmatize_arabic(word)
                processed_words.append(lemmatized)
            else:
                # English word - use basic English lemmatizer
                lemmatized = _english_lemmatizer.lemmatize(word)
                processed_words.append(lemmatized)
        
        return ' '.join(processed_words)
    else:
        # Pure English text
        return lemmatize_english(text)
