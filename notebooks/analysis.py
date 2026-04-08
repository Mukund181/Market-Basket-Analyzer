"""
Market Basket Analysis — Standalone Analysis Script
=====================================================
Run this script to perform EDA, mine association rules,
and generate visualizations saved to the outputs/ folder.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import os, sys

# Add project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from analysis.basket_analyzer import BasketAnalyzer

# ── Config ───────────────────────────────────────────────────────────────────
plt.style.use("dark_background")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "figure.facecolor": "#1e1e2f",
    "axes.facecolor": "#1e1e2f",
    "text.color": "#c0c0e0",
    "axes.labelcolor": "#c0c0e0",
    "xtick.color": "#8888aa",
    "ytick.color": "#8888aa",
})

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

ACCENT = "#818cf8"
ACCENT2 = "#c084fc"
GRADIENT = ["#312e81", "#4338ca", "#6366f1", "#818cf8", "#a5b4fc", "#c7d2fe"]


def save_fig(fig, name):
    path = os.path.join(OUTPUT_DIR, f"{name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  ✅ Saved: {path}")
    plt.close(fig)


def main():
    # ── Load Data ────────────────────────────────────────────────────────
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "grocery_transactions.csv")
    if not os.path.exists(data_path):
        print("❌ Dataset not found! Run 'python generate_dataset.py' first.")
        return

    print("📂 Loading dataset...")
    df = pd.read_csv(data_path)
    print(f"   Rows: {len(df):,} | Transactions: {df['Transaction_ID'].nunique():,} | Products: {df['Product'].nunique()}")

    analyzer = BasketAnalyzer(df)

    # ── 1. Product Frequency ─────────────────────────────────────────────
    print("\n📊 1. Product Frequency Analysis")
    freq = analyzer.get_product_frequency()

    fig, ax = plt.subplots(figsize=(12, 8))
    top20 = freq.head(20)
    colors = [plt.cm.Purples(0.3 + 0.7 * i / len(top20)) for i in range(len(top20))]
    bars = ax.barh(top20["Product"][::-1], top20["Frequency"][::-1], color=colors[::-1])
    ax.set_xlabel("Purchase Frequency")
    ax.set_title("Top 20 Products by Purchase Frequency")
    for bar, val in zip(bars, top20["Frequency"][::-1]):
        ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
                f'{val:,}', va='center', fontsize=9, color="#c0c0e0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "01_product_frequency")

    # ── 2. Category Revenue ──────────────────────────────────────────────
    print("📊 2. Category Revenue Analysis")
    cat_stats = analyzer.get_category_stats()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Revenue bar chart
    colors_cat = [plt.cm.Purples(0.3 + 0.7 * i / len(cat_stats)) for i in range(len(cat_stats))]
    axes[0].barh(cat_stats["Category"][::-1], cat_stats["Total_Sales"][::-1], color=colors_cat[::-1])
    axes[0].set_xlabel("Total Revenue ($)")
    axes[0].set_title("Revenue by Category")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Pie chart
    axes[1].pie(cat_stats["Total_Sales"], labels=cat_stats["Category"],
                autopct="%1.1f%%", startangle=90,
                colors=[plt.cm.Set2(i/len(cat_stats)) for i in range(len(cat_stats))],
                textprops={"color": "#c0c0e0", "fontsize": 9})
    axes[1].set_title("Revenue Share")
    plt.tight_layout()
    save_fig(fig, "02_category_revenue")

    # ── 3. Temporal Patterns ─────────────────────────────────────────────
    print("📊 3. Temporal Pattern Analysis")
    hourly, daily = analyzer.get_temporal_patterns()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].fill_between(hourly["Hour"], hourly["Transactions"], alpha=0.3, color=ACCENT)
    axes[0].plot(hourly["Hour"], hourly["Transactions"], color=ACCENT, linewidth=2.5, marker="o", markersize=5)
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("Transactions")
    axes[0].set_title("Transactions by Hour")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    bar_colors = [ACCENT2 if d in ["Saturday", "Sunday"] else ACCENT for d in daily["Day"]]
    axes[1].bar(daily["Day"], daily["Transactions"], color=bar_colors)
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Transactions")
    axes[1].set_title("Transactions by Day")
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    plt.tight_layout()
    save_fig(fig, "03_temporal_patterns")

    # ── 4. Association Rule Mining ────────────────────────────────────────
    print("\n⛏️  4. Running Apriori Algorithm...")
    itemsets, rules = analyzer.run_apriori(min_support=0.01, min_confidence=0.15, min_lift=1.0)
    print(f"   Frequent itemsets: {len(itemsets):,}")
    print(f"   Association rules: {len(rules):,}")

    if len(rules) > 0:
        # Scatter: Support vs Confidence
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        sc1 = axes[0].scatter(rules["support"], rules["confidence"],
                              c=rules["lift"], cmap="Purples", s=rules["lift"]*20,
                              alpha=0.7, edgecolors="white", linewidths=0.3)
        axes[0].set_xlabel("Support")
        axes[0].set_ylabel("Confidence")
        axes[0].set_title("Support vs Confidence (color = Lift)")
        plt.colorbar(sc1, ax=axes[0], label="Lift")
        axes[0].spines["top"].set_visible(False)
        axes[0].spines["right"].set_visible(False)

        sc2 = axes[1].scatter(rules["support"], rules["lift"],
                              c=rules["confidence"], cmap="Greens", s=rules["confidence"]*80,
                              alpha=0.7, edgecolors="white", linewidths=0.3)
        axes[1].set_xlabel("Support")
        axes[1].set_ylabel("Lift")
        axes[1].set_title("Support vs Lift (color = Confidence)")
        plt.colorbar(sc2, ax=axes[1], label="Confidence")
        axes[1].spines["top"].set_visible(False)
        axes[1].spines["right"].set_visible(False)
        plt.tight_layout()
        save_fig(fig, "04_association_rules_scatter")

        # Top 10 rules
        print("\n🏆 Top 10 Rules by Lift:")
        top10 = rules.head(10)[["antecedents_str", "consequents_str", "support", "confidence", "lift"]]
        print(top10.to_string(index=False))

        # Lift bar chart
        fig, ax = plt.subplots(figsize=(12, 6))
        top_rules = rules.head(15).copy()
        top_rules["rule_label"] = top_rules["antecedents_str"] + " → " + top_rules["consequents_str"]
        top_rules["rule_label"] = top_rules["rule_label"].str[:50]

        colors_lift = [plt.cm.Purples(0.3 + 0.7 * i / len(top_rules)) for i in range(len(top_rules))]
        ax.barh(top_rules["rule_label"][::-1], top_rules["lift"][::-1], color=colors_lift[::-1])
        ax.set_xlabel("Lift")
        ax.set_title("Top 15 Association Rules by Lift")
        ax.axvline(x=1, color="#ff6b6b", linestyle="--", alpha=0.5, label="Lift = 1 (no association)")
        ax.legend()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        save_fig(fig, "05_top_rules_lift")

    # ── 5. Itemset Size Distribution ─────────────────────────────────────
    print("\n📊 5. Itemset Size Distribution")
    size_dist = itemsets["length"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(size_dist.index, size_dist.values, color=ACCENT, width=0.6)
    ax.set_xlabel("Itemset Size")
    ax.set_ylabel("Count")
    ax.set_title("Frequent Itemset Size Distribution")
    for i, v in zip(size_dist.index, size_dist.values):
        ax.text(i, v + 1, str(v), ha="center", fontsize=11, color="#c0c0e0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "06_itemset_distribution")

    # ── 6. Co-occurrence Heatmap ─────────────────────────────────────────
    print("📊 6. Co-occurrence Heatmap")
    co_matrix = analyzer.get_cooccurrence_matrix(top_n=15)

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(co_matrix, dtype=bool))
    sns.heatmap(co_matrix, mask=mask, cmap="Purples", annot=True, fmt="d",
                linewidths=0.5, linecolor="#2d2d44", ax=ax,
                cbar_kws={"label": "Co-occurrence Count"})
    ax.set_title("Product Co-occurrence Heatmap (Top 15)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    save_fig(fig, "07_cooccurrence_heatmap")

    # ── 7. Recommendation Demo ───────────────────────────────────────────
    print("\n🎯 7. Recommendation Demo")
    test_baskets = [
        ["Whole Milk", "Bananas"],
        ["Pasta", "Garlic"],
        ["Chicken Breast", "Rice"],
        ["Coffee Beans", "Croissants"],
    ]

    for basket in test_baskets:
        recs = analyzer.recommend(basket, top_n=5)
        print(f"\n   Basket: {basket}")
        if len(recs) > 0:
            for _, r in recs.iterrows():
                print(f"     → {r['Recommended_Product']} "
                      f"(Conf: {r['Confidence']:.2%}, Lift: {r['Lift']:.2f})")
        else:
            print("     → No recommendations found")

    # ── 8. Monthly Trends ────────────────────────────────────────────────
    print("\n📊 8. Monthly Trends")
    monthly = analyzer.get_monthly_trends()

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    axes[0].fill_between(range(len(monthly)), monthly["Revenue"], alpha=0.3, color=ACCENT)
    axes[0].plot(range(len(monthly)), monthly["Revenue"], color=ACCENT, linewidth=2, marker="o", markersize=4)
    axes[0].set_ylabel("Revenue ($)")
    axes[0].set_title("Monthly Revenue Trend")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].bar(range(len(monthly)), monthly["Transactions"], color=ACCENT2, alpha=0.8)
    axes[1].set_ylabel("Transactions")
    axes[1].set_title("Monthly Transaction Volume")
    axes[1].set_xticks(range(len(monthly)))
    axes[1].set_xticklabels(monthly["Month"], rotation=45, ha="right", fontsize=8)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "08_monthly_trends")

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("✅ Analysis Complete!")
    print(f"   📁 Outputs saved to: {OUTPUT_DIR}")
    print(f"   📊 Total visualizations: 8")
    print(f"   📐 Association rules found: {len(rules):,}")
    print(f"   🔗 Frequent itemsets: {len(itemsets):,}")
    print("="*60)


if __name__ == "__main__":
    main()
