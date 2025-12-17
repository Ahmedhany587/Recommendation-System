import requests
import json

url = "https://go-marketplace-test.cr.ejadtech.sa/subscription_package/products"

headers = {
    "Accept": "application/json",
    "Content-Type": "application/json",
}

# Send GET request
response = requests.get(url, headers=headers)

# Check status
if response.status_code == 200:
    data = response.json()  # Full JSON response
    products = data.get("data", [])  # List of product objects

    # Print all products as JSON
    print(json.dumps(products, ensure_ascii=False, indent=4))

else:
    print("Error:", response.status_code)
    print(response.text)
