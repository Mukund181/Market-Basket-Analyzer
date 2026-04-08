"""
Dataset Generator for Market Basket Analysis
=============================================
Generates a realistic synthetic grocery transaction dataset with
temporal patterns, seasonal trends, and product affinity groups.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)

# ── Product Catalog ──────────────────────────────────────────────────────────
PRODUCT_CATALOG = {
    "Dairy": [
        "Whole Milk", "Low Fat Milk", "Butter", "Cheddar Cheese",
        "Mozzarella Cheese", "Greek Yogurt", "Sour Cream", "Cream Cheese",
        "Heavy Cream", "Cottage Cheese"
    ],
    "Bakery": [
        "White Bread", "Whole Wheat Bread", "Croissants", "Bagels",
        "Muffins", "Dinner Rolls", "Sourdough Bread", "Tortillas"
    ],
    "Fruits": [
        "Bananas", "Apples", "Oranges", "Strawberries", "Blueberries",
        "Grapes", "Avocados", "Lemons", "Mangoes", "Watermelon"
    ],
    "Vegetables": [
        "Tomatoes", "Onions", "Potatoes", "Carrots", "Bell Peppers",
        "Broccoli", "Spinach", "Lettuce", "Cucumbers", "Garlic"
    ],
    "Meat & Seafood": [
        "Chicken Breast", "Ground Beef", "Salmon Fillet", "Pork Chops",
        "Shrimp", "Bacon", "Turkey Breast", "Sausages"
    ],
    "Beverages": [
        "Orange Juice", "Apple Juice", "Cola", "Sparkling Water",
        "Green Tea", "Coffee Beans", "Energy Drink", "Lemonade"
    ],
    "Snacks": [
        "Potato Chips", "Tortilla Chips", "Pretzels", "Trail Mix",
        "Granola Bars", "Popcorn", "Crackers", "Dark Chocolate"
    ],
    "Frozen": [
        "Frozen Pizza", "Ice Cream", "Frozen Vegetables", "Frozen Berries",
        "Fish Sticks", "Frozen Waffles", "TV Dinners"
    ],
    "Pantry": [
        "Pasta", "Rice", "Canned Tomatoes", "Olive Oil", "Peanut Butter",
        "Honey", "Cereal", "Oatmeal", "Flour", "Sugar"
    ],
    "Household": [
        "Paper Towels", "Dish Soap", "Laundry Detergent", "Trash Bags",
        "Sponges", "Aluminum Foil", "Plastic Wrap"
    ]
}

# ── Affinity Groups (products frequently bought together) ────────────────────
AFFINITY_GROUPS = [
    # Breakfast bundle
    (["Whole Milk", "Cereal", "Bananas", "Orange Juice"], 0.35),
    # Pasta night
    (["Pasta", "Canned Tomatoes", "Garlic", "Mozzarella Cheese", "Olive Oil"], 0.30),
    # Burger/BBQ
    (["Ground Beef", "Lettuce", "Tomatoes", "Onions", "White Bread", "Cheddar Cheese"], 0.25),
    # Salad combo
    (["Lettuce", "Tomatoes", "Cucumbers", "Carrots", "Olive Oil", "Lemons"], 0.20),
    # Baking
    (["Flour", "Sugar", "Butter", "Heavy Cream", "Honey"], 0.18),
    # Snack party
    (["Potato Chips", "Tortilla Chips", "Cola", "Sour Cream", "Popcorn"], 0.22),
    # Healthy breakfast
    (["Greek Yogurt", "Blueberries", "Granola Bars", "Oatmeal", "Honey"], 0.20),
    # Sandwich
    (["White Bread", "Turkey Breast", "Lettuce", "Tomatoes", "Cream Cheese"], 0.15),
    # Stir fry
    (["Chicken Breast", "Bell Peppers", "Broccoli", "Rice", "Garlic"], 0.22),
    # Coffee & pastry
    (["Coffee Beans", "Croissants", "Cream Cheese", "Butter"], 0.28),
    # Fish dinner
    (["Salmon Fillet", "Lemons", "Spinach", "Rice", "Olive Oil"], 0.18),
    # Kids lunch
    (["Bagels", "Peanut Butter", "Apple Juice", "Granola Bars", "Apples"], 0.16),
    # Pizza night
    (["Frozen Pizza", "Cola", "Potato Chips", "Ice Cream"], 0.20),
    # Smoothie
    (["Strawberries", "Bananas", "Greek Yogurt", "Blueberries", "Low Fat Milk"], 0.15),
    # Weekend brunch
    (["Bacon", "Whole Milk", "Bagels", "Cream Cheese", "Orange Juice", "Avocados"], 0.17),
]

# ── Price catalog ────────────────────────────────────────────────────────────
PRICE_RANGE = {
    "Dairy": (2.49, 6.99), "Bakery": (2.99, 5.49), "Fruits": (1.29, 5.99),
    "Vegetables": (0.99, 3.99), "Meat & Seafood": (5.99, 14.99),
    "Beverages": (1.99, 5.99), "Snacks": (2.49, 5.99), "Frozen": (3.49, 8.99),
    "Pantry": (1.49, 6.99), "Household": (2.99, 9.99)
}

def get_product_category(product):
    for cat, products in PRODUCT_CATALOG.items():
        if product in products:
            return cat
    return "Unknown"

def get_product_price(product):
    cat = get_product_category(product)
    low, high = PRICE_RANGE.get(cat, (1.99, 9.99))
    return round(np.random.uniform(low, high), 2)

def generate_transactions(n_transactions=9500, start_date="2023-01-01", end_date="2024-12-31"):
    """Generate realistic grocery transactions."""
    
    all_products = [p for products in PRODUCT_CATALOG.values() for p in products]
    base_probs = np.ones(len(all_products)) / len(all_products)
    
    # Make staples more likely
    staples = ["Whole Milk", "White Bread", "Bananas", "Onions", "Tomatoes",
               "Potatoes", "Rice", "Pasta", "Chicken Breast", "Cola"]
    for i, p in enumerate(all_products):
        if p in staples:
            base_probs[i] *= 3.0
    base_probs /= base_probs.sum()
    
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    date_range = (end - start).days
    
    transactions = []
    
    for txn_id in range(1, n_transactions + 1):
        # Random date with weekend bias
        day_offset = random.randint(0, date_range)
        txn_date = start + timedelta(days=day_offset)
        weekday = txn_date.weekday()
        
        # More items on weekends
        if weekday >= 5:
            n_items = np.random.choice(range(2, 12), p=_weekend_dist())
        else:
            n_items = np.random.choice(range(1, 9), p=_weekday_dist())
        
        # Start with base random items
        basket = list(np.random.choice(all_products, size=min(n_items, 3),
                                        replace=False, p=base_probs))
        
        # Apply affinity groups
        for group, prob in AFFINITY_GROUPS:
            if any(item in basket for item in group):
                if random.random() < prob:
                    extras = [g for g in group if g not in basket]
                    n_add = min(len(extras), n_items - len(basket))
                    if n_add > 0:
                        basket.extend(random.sample(extras, n_add))
        
        # Trim or pad
        basket = list(set(basket))[:n_items]
        while len(basket) < n_items:
            candidate = np.random.choice(all_products, p=base_probs)
            if candidate not in basket:
                basket.append(candidate)
        
        # Generate hour (peak hours: 10-12, 17-19)
        hour = _generate_hour()
        txn_time = txn_date.replace(hour=hour, minute=random.randint(0, 59),
                                     second=random.randint(0, 59))
        
        for item in basket:
            qty = 1 if random.random() < 0.75 else random.randint(2, 4)
            price = get_product_price(item)
            transactions.append({
                "Transaction_ID": f"TXN-{txn_id:05d}",
                "Date": txn_time.strftime("%Y-%m-%d"),
                "Time": txn_time.strftime("%H:%M:%S"),
                "Day_of_Week": txn_time.strftime("%A"),
                "Product": item,
                "Category": get_product_category(item),
                "Quantity": qty,
                "Unit_Price": price,
                "Total_Price": round(price * qty, 2)
            })
    
    return pd.DataFrame(transactions)


def _weekend_dist():
    """Distribution for weekend basket sizes (2-11 items)."""
    probs = np.array([0.05, 0.08, 0.12, 0.18, 0.20, 0.15, 0.10, 0.06, 0.04, 0.02])
    return probs / probs.sum()

def _weekday_dist():
    """Distribution for weekday basket sizes (1-8 items)."""
    probs = np.array([0.10, 0.20, 0.25, 0.20, 0.12, 0.07, 0.04, 0.02])
    return probs / probs.sum()

def _generate_hour():
    """Generate shopping hour with realistic peak patterns."""
    hour_probs = np.array([
        0.01, 0.00, 0.00, 0.00, 0.00, 0.01, 0.02, 0.04,  # 0-7
        0.06, 0.08, 0.12, 0.13, 0.10, 0.08, 0.06, 0.05,  # 8-15
        0.06, 0.08, 0.10, 0.07, 0.04, 0.02, 0.01, 0.00   # 16-23
    ])
    hour_probs /= hour_probs.sum()
    return np.random.choice(range(24), p=hour_probs)


if __name__ == "__main__":
    print("🛒 Generating Market Basket Dataset...")
    df = generate_transactions(n_transactions=9500)
    
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/grocery_transactions.csv", index=False)
    
    print(f"✅ Generated {len(df)} transaction rows")
    print(f"   Unique transactions: {df['Transaction_ID'].nunique()}")
    print(f"   Unique products: {df['Product'].nunique()}")
    print(f"   Date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"   Saved to: data/grocery_transactions.csv")
