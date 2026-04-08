# Market Basket Analysis with Product Recommender

An end-to-end **market basket analysis** solution that uses association rule mining (Apriori & FP-Growth) to uncover frequent itemsets, product co-purchase patterns, and deliver real-time product recommendations through an interactive Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.24-3F4F75?style=flat-square&logo=plotly&logoColor=white)

---

## Features

### Association Rule Mining
- **Apriori & FP-Growth** algorithms with configurable support, confidence, and lift thresholds
- Frequent itemset discovery with size distribution analysis
- Interactive scatter plots of support vs. confidence vs. lift

### Smart Product Recommender
- Real-time recommendations based on basket contents
- Confidence and lift scoring for each suggestion
- Visual recommendation cards with metric breakdowns

### Network Visualization
- Product co-occurrence network graph (force-directed layout)
- Interactive heatmap of product pairwise co-purchases
- Configurable top-N product selection

### Sales & Temporal Analytics
- Revenue treemaps by product category
- Hourly and daily transaction pattern analysis
- Monthly trend lines for revenue and volume
- Category performance summary table

### Data Explorer
- Filter by category, date range
- Export filtered datasets as CSV
- 9,500+ realistic synthetic grocery transactions

---

## Project Structure

```
Market basket/
├── app.py                        # Streamlit web application
├── generate_dataset.py           # Synthetic dataset generator
├── requirements.txt              # Python dependencies
├── analysis/
│   ├── __init__.py
│   └── basket_analyzer.py        # Core analysis engine
├── data/
│   └── grocery_transactions.csv  # Generated transaction data
├── notebooks/
│   └── analysis.py               # Standalone EDA & mining script
└── README.md
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Dataset
```bash
python generate_dataset.py
```
This creates `data/grocery_transactions.csv` with ~9,500 transactions across 82 grocery products.

### 3. Run the Streamlit App
```bash
streamlit run app.py
```

### 4. Run the Analysis Script (optional)
```bash
python notebooks/analysis.py
```

---

## Dataset Details

| Feature | Description |
|---|---|
| **Transactions** | 9,500 unique transactions |
| **Products** | 82 grocery items across 10 categories |
| **Date Range** | Jan 2023 – Dec 2024 |
| **Fields** | Transaction_ID, Date, Time, Day_of_Week, Product, Category, Quantity, Unit_Price, Total_Price |

The dataset includes realistic patterns:
- **Affinity groups** — products that are frequently bought together (breakfast bundles, pasta night combos, etc.)
- **Temporal patterns** — weekend shopping spikes, peak hour distributions
- **Price distribution** — category-appropriate pricing

---

## Technical Details

### Association Rule Mining
- **Apriori Algorithm** — classic bottom-up approach for frequent itemset generation
- **FP-Growth** — compressed data structure approach, faster for large datasets
- **Metrics**: Support, Confidence, Lift, Conviction, Leverage

### Recommendation Engine
The recommender matches the user's selected basket against mined association rules:
1. Finds rules where the antecedent is a subset of the user's basket
2. Ranks consequent products by lift (strength above random chance)
3. Deduplicates and returns top-N recommendations with confidence scores

### Visualization Stack
- **Plotly** — interactive scatter plots, bar charts, treemaps, heatmaps
- **NetworkX** — graph construction for co-occurrence networks
- **Streamlit** — web framework with custom CSS theming

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.9+ |
| Mining | mlxtend (Apriori, FP-Growth) |
| Data | pandas, NumPy |
| Visualization | Plotly, NetworkX, Matplotlib, Seaborn |
| Web App | Streamlit |
| Dataset | Synthetic (reproducible with seed) |

---

## Screenshots

After running `streamlit run app.py`, the app features:
- **Product Recommender** — select items and get data-driven suggestions
- **Association Rules Explorer** — scatter plots and sortable rule tables
- **Network Graph** — interactive force-directed product network
- **Sales Analytics** — temporal patterns, revenue breakdowns
- **Data Explorer** — filter, browse, and export transaction data

---

## License

MIT License — feel free to use, modify, and distribute.
