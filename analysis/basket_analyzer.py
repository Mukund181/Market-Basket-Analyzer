"""
Market Basket Analysis Engine
==============================
Core module for association rule mining using Apriori and FP-Growth algorithms.
Produces frequent itemsets, association rules, and product affinity metrics.
"""

import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
from itertools import combinations
import warnings
warnings.filterwarnings("ignore")


class BasketAnalyzer:
    """End-to-end market basket analysis with Apriori & FP-Growth."""

    def __init__(self, df: pd.DataFrame):
        self.raw_df = df.copy()
        self.transactions = None
        self.encoded_df = None
        self.frequent_itemsets = None
        self.rules = None
        self._prepare()

    # ── Data Preparation ─────────────────────────────────────────────────
    def _prepare(self):
        """Convert raw transaction data to basket format."""
        self.transactions = (
            self.raw_df.groupby("Transaction_ID")["Product"]
            .apply(list)
            .tolist()
        )
        te = TransactionEncoder()
        te_array = te.fit(self.transactions).transform(self.transactions)
        self.encoded_df = pd.DataFrame(te_array, columns=te.columns_)

    # ── Mining ───────────────────────────────────────────────────────────
    def run_apriori(self, min_support=0.01, min_confidence=0.15,
                    min_lift=1.0, max_len=4):
        """Run Apriori algorithm and generate association rules."""
        self.frequent_itemsets = apriori(
            self.encoded_df,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len
        )
        self.frequent_itemsets["itemsets_str"] = (
            self.frequent_itemsets["itemsets"].apply(
                lambda x: ", ".join(sorted(x))
            )
        )
        self.frequent_itemsets["length"] = (
            self.frequent_itemsets["itemsets"].apply(len)
        )

        if len(self.frequent_itemsets) > 0:
            self.rules = association_rules(
                self.frequent_itemsets,
                metric="confidence",
                min_threshold=min_confidence,
                num_itemsets=len(self.frequent_itemsets),
            )
            self.rules = self.rules[self.rules["lift"] >= min_lift]
            self.rules = self.rules.sort_values("lift", ascending=False)
            # Clean up frozensets for display
            self.rules["antecedents_str"] = self.rules["antecedents"].apply(
                lambda x: ", ".join(sorted(x))
            )
            self.rules["consequents_str"] = self.rules["consequents"].apply(
                lambda x: ", ".join(sorted(x))
            )
        else:
            self.rules = pd.DataFrame()

        return self.frequent_itemsets, self.rules

    def run_fpgrowth(self, min_support=0.01, min_confidence=0.15,
                     min_lift=1.0, max_len=4):
        """Run FP-Growth algorithm (faster alternative to Apriori)."""
        self.frequent_itemsets = fpgrowth(
            self.encoded_df,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len
        )
        self.frequent_itemsets["itemsets_str"] = (
            self.frequent_itemsets["itemsets"].apply(
                lambda x: ", ".join(sorted(x))
            )
        )
        self.frequent_itemsets["length"] = (
            self.frequent_itemsets["itemsets"].apply(len)
        )

        if len(self.frequent_itemsets) > 0:
            self.rules = association_rules(
                self.frequent_itemsets,
                metric="confidence",
                min_threshold=min_confidence,
                num_itemsets=len(self.frequent_itemsets),
            )
            self.rules = self.rules[self.rules["lift"] >= min_lift]
            self.rules = self.rules.sort_values("lift", ascending=False)
            self.rules["antecedents_str"] = self.rules["antecedents"].apply(
                lambda x: ", ".join(sorted(x))
            )
            self.rules["consequents_str"] = self.rules["consequents"].apply(
                lambda x: ", ".join(sorted(x))
            )
        else:
            self.rules = pd.DataFrame()

        return self.frequent_itemsets, self.rules

    # ── Recommendations ──────────────────────────────────────────────────
    def recommend(self, selected_products: list, top_n=8):
        """Get product recommendations based on association rules."""
        if self.rules is None or len(self.rules) == 0:
            return pd.DataFrame()

        selected = set(selected_products)
        recommendations = []

        for _, rule in self.rules.iterrows():
            antecedents = set(rule["antecedents"])
            consequents = set(rule["consequents"])

            # If selected products match or are a superset of antecedents
            if antecedents.issubset(selected) and not consequents.issubset(selected):
                for product in consequents:
                    if product not in selected:
                        recommendations.append({
                            "Recommended_Product": product,
                            "Based_On": ", ".join(sorted(antecedents)),
                            "Confidence": round(rule["confidence"], 4),
                            "Lift": round(rule["lift"], 4),
                            "Support": round(rule["support"], 4),
                            "Conviction": round(rule["conviction"], 4) if rule["conviction"] != float("inf") else 999.0,
                        })

        if not recommendations:
            return pd.DataFrame()

        rec_df = pd.DataFrame(recommendations)
        # Deduplicate — keep highest lift per product
        rec_df = (
            rec_df.sort_values("Lift", ascending=False)
            .drop_duplicates(subset=["Recommended_Product"], keep="first")
            .head(top_n)
            .reset_index(drop=True)
        )
        return rec_df

    # ── Analytics ────────────────────────────────────────────────────────
    def get_product_frequency(self):
        """Get product purchase frequency."""
        freq = self.raw_df["Product"].value_counts().reset_index()
        freq.columns = ["Product", "Frequency"]
        freq["Percentage"] = round(freq["Frequency"] / self.raw_df["Transaction_ID"].nunique() * 100, 2)
        return freq

    def get_category_stats(self):
        """Get category-level statistics."""
        stats = (
            self.raw_df.groupby("Category")
            .agg(
                Total_Sales=("Total_Price", "sum"),
                Avg_Price=("Unit_Price", "mean"),
                Items_Sold=("Quantity", "sum"),
                Unique_Products=("Product", "nunique"),
                Transaction_Count=("Transaction_ID", "nunique"),
            )
            .round(2)
            .sort_values("Total_Sales", ascending=False)
            .reset_index()
        )
        return stats

    def get_temporal_patterns(self):
        """Analyze shopping patterns by day and hour."""
        df = self.raw_df.copy()
        df["Hour"] = pd.to_datetime(df["Time"], format="%H:%M:%S").dt.hour

        hourly = df.groupby("Hour")["Transaction_ID"].nunique().reset_index()
        hourly.columns = ["Hour", "Transactions"]

        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday",
                     "Friday", "Saturday", "Sunday"]
        daily = df.groupby("Day_of_Week")["Transaction_ID"].nunique().reset_index()
        daily.columns = ["Day", "Transactions"]
        daily["Day"] = pd.Categorical(daily["Day"], categories=day_order, ordered=True)
        daily = daily.sort_values("Day")

        return hourly, daily

    def get_cooccurrence_matrix(self, top_n=20):
        """Build product co-occurrence matrix for network visualization."""
        freq = self.get_product_frequency()
        top_products = freq.head(top_n)["Product"].tolist()

        co_matrix = pd.DataFrame(0, index=top_products, columns=top_products)

        for txn in self.transactions:
            items_in_top = [i for i in txn if i in top_products]
            for a, b in combinations(items_in_top, 2):
                co_matrix.loc[a, b] += 1
                co_matrix.loc[b, a] += 1

        return co_matrix

    def get_monthly_trends(self):
        """Get monthly transaction and revenue trends."""
        df = self.raw_df.copy()
        df["Month"] = pd.to_datetime(df["Date"]).dt.to_period("M").astype(str)
        monthly = (
            df.groupby("Month")
            .agg(
                Transactions=("Transaction_ID", "nunique"),
                Revenue=("Total_Price", "sum"),
                Avg_Basket_Size=("Product", "count"),
            )
            .reset_index()
        )
        monthly["Avg_Basket_Size"] = round(
            monthly["Avg_Basket_Size"] / monthly["Transactions"], 2
        )
        monthly["Revenue"] = monthly["Revenue"].round(2)
        return monthly
