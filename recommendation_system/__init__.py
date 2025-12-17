# -*- coding: utf-8 -*-
"""
Bilingual Product Recommendation System
Supports English and Arabic with lemmatization
"""

from .recommender import recommend
from .config import set_weights, get_weights

__version__ = "1.0.0"
__all__ = ['recommend', 'set_weights', 'get_weights']
