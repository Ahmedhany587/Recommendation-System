# -*- coding: utf-8 -*-
"""
Utility functions for data loading and processing
"""

import requests

def load_products():
    """
    Fetch products from external API.
    
    Returns:
        List of product dictionaries
    """
    url = "https://go-marketplace-test.cr.ejadtech.sa/subscription_package/products"
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        
        data = response.json()
        products = data.get("data", [])
        
        if not products:
            raise ValueError("No products found in API response")
        
        return products
    
    except requests.RequestException as e:
        raise RuntimeError(f"Failed to fetch products from API: {e}")

def join_services(product):
    """
    Join product services into a single string.
    
    Args:
        product: Product dictionary
    
    Returns:
        Space-separated string of service names
    """
    services = product.get("included_services") or []
    return " ".join([s.get("name", "") for s in services])

def extract_product_field(product, field_name):
    """
    Extract a specific field from product with safe default.
    
    Args:
        product: Product dictionary
        field_name: Name of field to extract
    
    Returns:
        Field value or empty string if not found
    """
    if field_name == "services":
        return join_services(product)
    else:
        return product.get(field_name, "") or ""
