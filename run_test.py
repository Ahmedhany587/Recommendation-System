# -*- coding: utf-8 -*-
"""
Product Recommendation System - User Interface
Prompts user for input and returns recommended product IDs
"""

import sys
import io

# Set UTF-8 encoding for console output (Windows compatibility)
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from recommendation_system import recommend

def main():
    """
    Main entry point for the recommendation system.
    Prompts user for query and displays recommended product IDs.
    """
    print("=" * 80)
    print("PRODUCT RECOMMENDATION SYSTEM")
    print("=" * 80)
    print("\nEnter your query (product needs, business challenges, etc.)")
    print("Supports both English and Arabic")
    print("-" * 80)
    
    # Get user input
    query = input("\nYour query: ").strip()
    
    if not query:
        print("Error: Query cannot be empty")
        return
    
    print()  # Add blank line before initialization messages
    
    try:
        # Get recommendations (returns list of product IDs)
        # verbose=True shows progress during first call
        recommended_ids = recommend(query, top_k=3, return_ids_only=True, verbose=True)
        
        # Display results
        print("\n" + "=" * 80)
        print("RECOMMENDED PRODUCT IDs:")
        print("=" * 80)
        print(recommended_ids)
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
