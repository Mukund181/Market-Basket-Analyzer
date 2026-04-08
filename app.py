"""
🛒 Market Basket Analyzer — Streamlit App
==========================================
Interactive product recommender & association rule explorer.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import networkx as nx
import os, sys

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))
from analysis.basket_analyzer import BasketAnalyzer

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Market Basket Analyzer",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
}

/* Hero header */
.hero-header {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    padding: 2.2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    color: white;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 60%);
    animation: pulse 6s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { transform: scale(1); opacity: 0.5; }
    50% { transform: scale(1.1); opacity: 1; }
}
.hero-header h1 {
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0;
    position: relative;
    z-index: 1;
}
.hero-header p {
    font-size: 1.05rem;
    opacity: 0.85;
    margin: 0.4rem 0 0 0;
    position: relative;
    z-index: 1;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #1e1e2f 0%, #2d2d44 100%);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    text-align: center;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 30px rgba(99,102,241,0.2);
}
.metric-card .value {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.metric-card .label {
    font-size: 0.85rem;
    color: #a5a5c0;
    margin-top: 0.3rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* Recommendation cards */
.rec-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.8rem;
    transition: all 0.3s ease;
}
.rec-card:hover {
    border-color: #818cf8;
    box-shadow: 0 4px 20px rgba(99,102,241,0.15);
}
.rec-card .product-name {
    font-size: 1.1rem;
    font-weight: 600;
    color: #e0e0ff;
}
.rec-card .metric-row {
    display: flex;
    gap: 1.2rem;
    margin-top: 0.6rem;
}
.rec-card .mini-metric {
    font-size: 0.8rem;
    color: #8888aa;
}
.rec-card .mini-metric span {
    color: #818cf8;
    font-weight: 600;
}

/* Section headers */
.section-header {
    font-size: 1.4rem;
    font-weight: 600;
    color: #e0e0ff;
    margin: 1.5rem 0 1rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid rgba(99,102,241,0.3);
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #c0c0e0;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 20px;
}

/* Hide streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Color Palette ────────────────────────────────────────────────────────────
COLORS = {
    "primary": "#818cf8",
    "secondary": "#c084fc",
    "accent": "#f472b6",
    "success": "#34d399",
    "warning": "#fbbf24",
    "bg_dark": "#1e1e2f",
    "bg_card": "#2d2d44",
    "text": "#e0e0ff",
    "text_muted": "#8888aa",
}

PLOTLY_TEMPLATE = "plotly_dark"
COLORSCALE = ["#312e81", "#4338ca", "#6366f1", "#818cf8", "#a5b4fc", "#c7d2fe"]
CATEGORY_COLORS = px.colors.qualitative.Set2


# ── Data Loading ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    data_path = os.path.join(os.path.dirname(__file__), "data", "grocery_transactions.csv")
    if not os.path.exists(data_path):
        st.error("Dataset not found! Run `python generate_dataset.py` first.")
        st.stop()
    return pd.read_csv(data_path)


@st.cache_resource
def get_analyzer(min_support, min_confidence, min_lift, algorithm):
    df = load_data()
    analyzer = BasketAnalyzer(df)
    if algorithm == "Apriori":
        analyzer.run_apriori(min_support=min_support, min_confidence=min_confidence,
                             min_lift=min_lift)
    else:
        analyzer.run_fpgrowth(min_support=min_support, min_confidence=min_confidence,
                              min_lift=min_lift)
    return analyzer


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    algorithm = st.selectbox("Mining Algorithm", ["Apriori", "FP-Growth"],
                              help="FP-Growth is faster for large datasets")

    min_support = st.slider("Min Support", 0.005, 0.10, 0.01, 0.005,
                             format="%.3f",
                             help="Minimum fraction of transactions containing itemset")
    min_confidence = st.slider("Min Confidence", 0.05, 0.80, 0.15, 0.05,
                                help="Minimum probability of consequent given antecedent")
    min_lift = st.slider("Min Lift", 1.0, 5.0, 1.0, 0.1,
                          help="Minimum lift ratio (>1 indicates positive association)")

    st.markdown("---")
    st.markdown("### 📊 About")
    st.markdown("""
    This app uses **association rule mining** to discover 
    hidden patterns in grocery purchase data.
    
    **Metrics explained:**
    - **Support** — How often items appear together
    - **Confidence** — P(B | A) probability
    - **Lift** — Strength above random chance
    - **Conviction** — Dependency strength
    """)

# ── Load analyzer ────────────────────────────────────────────────────────────
analyzer = get_analyzer(min_support, min_confidence, min_lift, algorithm)
df_raw = load_data()

# ── Hero Header ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <h1>🛒 Market Basket Analyzer</h1>
    <p>Discover hidden purchase patterns • Get smart product recommendations • Powered by Association Rule Mining</p>
</div>
""", unsafe_allow_html=True)

# ── KPI Metrics ──────────────────────────────────────────────────────────────
n_transactions = df_raw["Transaction_ID"].nunique()
n_products = df_raw["Product"].nunique()
n_rules = len(analyzer.rules) if analyzer.rules is not None else 0
n_itemsets = len(analyzer.frequent_itemsets) if analyzer.frequent_itemsets is not None else 0
total_revenue = df_raw["Total_Price"].sum()
avg_basket = round(len(df_raw) / n_transactions, 1)

cols = st.columns(6)
metrics = [
    (f"{n_transactions:,}", "Transactions"),
    (f"{n_products}", "Products"),
    (f"{n_itemsets:,}", "Frequent Itemsets"),
    (f"{n_rules:,}", "Association Rules"),
    (f"${total_revenue:,.0f}", "Total Revenue"),
    (f"{avg_basket}", "Avg Basket Size"),
]
for col, (value, label) in zip(cols, metrics):
    col.markdown(f"""
    <div class="metric-card">
        <div class="value">{value}</div>
        <div class="label">{label}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Product Recommender",
    "📐 Association Rules",
    "🔗 Network Graph",
    "📈 Sales Analytics",
    "📋 Data Explorer",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: PRODUCT RECOMMENDER
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">🎯 Smart Product Recommender</div>',
                unsafe_allow_html=True)
    st.markdown("Select products in your basket and discover what customers frequently buy together.")

    all_products = sorted(df_raw["Product"].unique().tolist())

    selected = st.multiselect(
        "🛍️ Add products to your basket:",
        options=all_products,
        default=["Whole Milk", "Bananas"],
        help="Select one or more products to get recommendations"
    )

    if selected:
        col_basket, col_rec = st.columns([1, 2])

        with col_basket:
            st.markdown("#### 🧺 Your Basket")
            for item in selected:
                cat = df_raw[df_raw["Product"] == item]["Category"].iloc[0]
                st.markdown(f"""
                <div class="rec-card" style="border-left: 3px solid {COLORS['success']};">
                    <div class="product-name">✅ {item}</div>
                    <div class="mini-metric">Category: <span>{cat}</span></div>
                </div>
                """, unsafe_allow_html=True)

        with col_rec:
            st.markdown("#### 💡 Recommended Products")
            recs = analyzer.recommend(selected, top_n=8)

            if len(recs) == 0:
                st.info("🔍 No strong recommendations found. Try adjusting parameters or adding more products.")
            else:
                for _, row in recs.iterrows():
                    confidence_pct = f"{row['Confidence']*100:.1f}%"
                    lift_val = f"{row['Lift']:.2f}x"
                    st.markdown(f"""
                    <div class="rec-card">
                        <div class="product-name">🏷️ {row['Recommended_Product']}</div>
                        <div class="metric-row">
                            <div class="mini-metric">Confidence: <span>{confidence_pct}</span></div>
                            <div class="mini-metric">Lift: <span>{lift_val}</span></div>
                            <div class="mini-metric">Based on: <span>{row['Based_On']}</span></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        # Confidence bar chart for recommendations
        if len(recs) > 0:
            st.markdown("<br>", unsafe_allow_html=True)
            fig_rec = go.Figure()
            fig_rec.add_trace(go.Bar(
                x=recs["Confidence"],
                y=recs["Recommended_Product"],
                orientation="h",
                marker=dict(
                    color=recs["Lift"],
                    colorscale=[[0, "#4338ca"], [0.5, "#818cf8"], [1, "#c084fc"]],
                    colorbar=dict(title="Lift"),
                ),
                text=recs["Confidence"].apply(lambda x: f"{x*100:.1f}%"),
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Confidence: %{x:.2%}<br>Lift: %{marker.color:.2f}<extra></extra>",
            ))
            fig_rec.update_layout(
                title="Recommendation Confidence & Lift",
                xaxis_title="Confidence",
                yaxis_title="",
                template=PLOTLY_TEMPLATE,
                height=400,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="#c0c0e0"),
                xaxis=dict(tickformat=".0%"),
                yaxis=dict(autorange="reversed"),
                margin=dict(l=10, r=30, t=50, b=30),
            )
            st.plotly_chart(fig_rec, use_container_width=True)
    else:
        st.info("👆 Select at least one product above to get recommendations.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: ASSOCIATION RULES
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">📐 Association Rules Explorer</div>',
                unsafe_allow_html=True)

    if analyzer.rules is not None and len(analyzer.rules) > 0:
        rules_df = analyzer.rules.copy()

        col_a, col_b = st.columns(2)

        # Scatter: Support vs Confidence colored by Lift
        with col_a:
            fig_scatter = px.scatter(
                rules_df,
                x="support",
                y="confidence",
                size="lift",
                color="lift",
                color_continuous_scale=[[0, "#312e81"], [0.5, "#6366f1"], [1, "#c084fc"]],
                hover_data=["antecedents_str", "consequents_str"],
                title="Support vs Confidence (size & color = Lift)",
                template=PLOTLY_TEMPLATE,
            )
            fig_scatter.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="#c0c0e0"),
                height=450,
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        # Scatter: Support vs Lift colored by Confidence
        with col_b:
            fig_scatter2 = px.scatter(
                rules_df,
                x="support",
                y="lift",
                size="confidence",
                color="confidence",
                color_continuous_scale=[[0, "#064e3b"], [0.5, "#10b981"], [1, "#34d399"]],
                hover_data=["antecedents_str", "consequents_str"],
                title="Support vs Lift (size & color = Confidence)",
                template=PLOTLY_TEMPLATE,
            )
            fig_scatter2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="#c0c0e0"),
                height=450,
            )
            st.plotly_chart(fig_scatter2, use_container_width=True)

        # Top rules table
        st.markdown("#### 🏆 Top Association Rules by Lift")
        top_rules = rules_df.head(20)[["antecedents_str", "consequents_str",
                                        "support", "confidence", "lift", "conviction"]].copy()
        top_rules.columns = ["Antecedents (If...)", "Consequents (Then...)",
                             "Support", "Confidence", "Lift", "Conviction"]
        top_rules = top_rules.round(4)
        st.dataframe(top_rules, use_container_width=True, hide_index=True)

        # Frequent itemsets distribution
        st.markdown("#### 📊 Frequent Itemset Size Distribution")
        itemset_dist = analyzer.frequent_itemsets["length"].value_counts().sort_index().reset_index()
        itemset_dist.columns = ["Itemset Size", "Count"]
        fig_dist = px.bar(
            itemset_dist, x="Itemset Size", y="Count",
            color="Count",
            color_continuous_scale=[[0, "#4338ca"], [1, "#818cf8"]],
            template=PLOTLY_TEMPLATE,
            title="Distribution of Frequent Itemset Sizes",
        )
        fig_dist.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#c0c0e0"),
            height=350,
        )
        st.plotly_chart(fig_dist, use_container_width=True)
    else:
        st.warning("No association rules found. Try lowering the minimum support or confidence thresholds.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: NETWORK GRAPH
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">🔗 Product Co-occurrence Network</div>',
                unsafe_allow_html=True)

    top_n_network = st.slider("Number of top products to visualize", 10, 30, 20,
                               key="network_slider")

    co_matrix = analyzer.get_cooccurrence_matrix(top_n=top_n_network)

    # Build networkx graph
    G = nx.Graph()
    products = co_matrix.columns.tolist()

    # Get product frequencies for node sizes
    prod_freq = analyzer.get_product_frequency()
    freq_dict = dict(zip(prod_freq["Product"], prod_freq["Frequency"]))

    for product in products:
        G.add_node(product, size=freq_dict.get(product, 1))

    threshold = co_matrix.values[co_matrix.values > 0].mean() * 0.5 if co_matrix.values.max() > 0 else 0
    for i in range(len(products)):
        for j in range(i+1, len(products)):
            weight = co_matrix.iloc[i, j]
            if weight > threshold:
                G.add_edge(products[i], products[j], weight=weight)

    if len(G.edges) > 0:
        pos = nx.spring_layout(G, k=2.5, iterations=60, seed=42)

        # Edge traces
        edge_traces = []
        for edge in G.edges(data=True):
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            weight = edge[2]["weight"]
            edge_traces.append(go.Scatter(
                x=[x0, x1, None], y=[y0, y1, None],
                mode="lines",
                line=dict(width=max(0.5, weight / co_matrix.values.max() * 5),
                          color=f"rgba(99,102,241,{min(0.7, weight/co_matrix.values.max())})"),
                hoverinfo="none",
                showlegend=False,
            ))

        # Node trace
        node_x = [pos[n][0] for n in G.nodes]
        node_y = [pos[n][1] for n in G.nodes]
        node_sizes = [max(15, freq_dict.get(n, 1) / max(freq_dict.values()) * 55) for n in G.nodes]
        node_colors = [G.degree(n) for n in G.nodes]
        node_text = [f"{n}<br>Frequency: {freq_dict.get(n, 0)}<br>Connections: {G.degree(n)}" for n in G.nodes]

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode="markers+text",
            marker=dict(
                size=node_sizes,
                color=node_colors,
                colorscale=[[0, "#4338ca"], [0.5, "#818cf8"], [1, "#c084fc"]],
                colorbar=dict(title="Connections"),
                line=dict(width=2, color="#1e1e2f"),
            ),
            text=list(G.nodes),
            textposition="top center",
            textfont=dict(size=9, color="#c0c0e0"),
            hovertext=node_text,
            hoverinfo="text",
            showlegend=False,
        )

        fig_network = go.Figure(data=edge_traces + [node_trace])
        fig_network.update_layout(
            title=f"Product Co-occurrence Network (Top {top_n_network} Products)",
            template=PLOTLY_TEMPLATE,
            height=650,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#c0c0e0"),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            margin=dict(l=20, r=20, t=60, b=20),
        )
        st.plotly_chart(fig_network, use_container_width=True)

        # Co-occurrence heatmap
        st.markdown("#### 🔥 Co-occurrence Heatmap")
        fig_heat = px.imshow(
            co_matrix,
            color_continuous_scale=[[0, "#0f0c29"], [0.3, "#302b63"], [0.6, "#6366f1"], [1, "#c084fc"]],
            template=PLOTLY_TEMPLATE,
            title="Product Co-occurrence Matrix",
            aspect="auto",
        )
        fig_heat.update_layout(
            height=600,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#c0c0e0", size=10),
        )
        st.plotly_chart(fig_heat, use_container_width=True)
    else:
        st.info("Not enough co-occurrences to build a network. Try lowering the threshold.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4: SALES ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">📈 Sales & Temporal Analytics</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # Product frequency — top 20
    with col1:
        prod_freq = analyzer.get_product_frequency().head(20)
        fig_freq = px.bar(
            prod_freq, x="Frequency", y="Product",
            orientation="h",
            color="Frequency",
            color_continuous_scale=[[0, "#4338ca"], [0.5, "#818cf8"], [1, "#c084fc"]],
            template=PLOTLY_TEMPLATE,
            title="Top 20 Products by Purchase Frequency",
        )
        fig_freq.update_layout(
            height=500,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#c0c0e0"),
            yaxis=dict(autorange="reversed"),
            margin=dict(l=10, r=20, t=50, b=30),
        )
        st.plotly_chart(fig_freq, use_container_width=True)

    # Category revenue
    with col2:
        cat_stats = analyzer.get_category_stats()
        fig_cat = px.treemap(
            cat_stats,
            path=["Category"],
            values="Total_Sales",
            color="Total_Sales",
            color_continuous_scale=[[0, "#312e81"], [0.5, "#6366f1"], [1, "#c084fc"]],
            template=PLOTLY_TEMPLATE,
            title="Revenue by Category (Treemap)",
        )
        fig_cat.update_layout(
            height=500,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#c0c0e0"),
            margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    # Temporal patterns
    hourly, daily = analyzer.get_temporal_patterns()

    col3, col4 = st.columns(2)

    with col3:
        fig_hourly = go.Figure()
        fig_hourly.add_trace(go.Scatter(
            x=hourly["Hour"], y=hourly["Transactions"],
            mode="lines+markers",
            fill="tozeroy",
            fillcolor="rgba(99,102,241,0.15)",
            line=dict(color="#818cf8", width=3),
            marker=dict(size=8, color="#c084fc"),
        ))
        fig_hourly.update_layout(
            title="Transactions by Hour of Day",
            xaxis_title="Hour",
            yaxis_title="Transactions",
            template=PLOTLY_TEMPLATE,
            height=400,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#c0c0e0"),
        )
        st.plotly_chart(fig_hourly, use_container_width=True)

    with col4:
        fig_daily = go.Figure()
        fig_daily.add_trace(go.Bar(
            x=daily["Day"], y=daily["Transactions"],
            marker=dict(
                color=daily["Transactions"],
                colorscale=[[0, "#4338ca"], [0.5, "#818cf8"], [1, "#c084fc"]],
            ),
        ))
        fig_daily.update_layout(
            title="Transactions by Day of Week",
            xaxis_title="Day",
            yaxis_title="Transactions",
            template=PLOTLY_TEMPLATE,
            height=400,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#c0c0e0"),
        )
        st.plotly_chart(fig_daily, use_container_width=True)

    # Monthly trends
    monthly = analyzer.get_monthly_trends()
    fig_monthly = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Monthly Revenue Trend", "Monthly Transaction Volume"),
        horizontal_spacing=0.08,
    )
    fig_monthly.add_trace(go.Scatter(
        x=monthly["Month"], y=monthly["Revenue"],
        mode="lines+markers",
        fill="tozeroy",
        fillcolor="rgba(99,102,241,0.1)",
        line=dict(color="#818cf8", width=2.5),
        marker=dict(size=6),
        name="Revenue",
    ), row=1, col=1)
    fig_monthly.add_trace(go.Bar(
        x=monthly["Month"], y=monthly["Transactions"],
        marker=dict(color="#c084fc", opacity=0.8),
        name="Transactions",
    ), row=1, col=2)
    fig_monthly.update_layout(
        template=PLOTLY_TEMPLATE,
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#c0c0e0"),
        showlegend=False,
    )
    fig_monthly.update_xaxes(tickangle=45, tickfont=dict(size=9))
    st.plotly_chart(fig_monthly, use_container_width=True)

    # Category stats table
    st.markdown("#### 📊 Category Performance Summary")
    st.dataframe(cat_stats, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5: DATA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">📋 Dataset Explorer</div>',
                unsafe_allow_html=True)

    col_exp1, col_exp2 = st.columns([1, 1])

    with col_exp1:
        st.markdown("#### 🔎 Filter Data")
        categories = ["All"] + sorted(df_raw["Category"].unique().tolist())
        sel_category = st.selectbox("Category", categories)

    with col_exp2:
        st.markdown("#### 📅 Date Range")
        date_min = pd.to_datetime(df_raw["Date"]).min().date()
        date_max = pd.to_datetime(df_raw["Date"]).max().date()
        date_range = st.date_input("Select range", value=(date_min, date_max),
                                    min_value=date_min, max_value=date_max)

    filtered_df = df_raw.copy()
    if sel_category != "All":
        filtered_df = filtered_df[filtered_df["Category"] == sel_category]
    if len(date_range) == 2:
        filtered_df = filtered_df[
            (pd.to_datetime(filtered_df["Date"]).dt.date >= date_range[0]) &
            (pd.to_datetime(filtered_df["Date"]).dt.date <= date_range[1])
        ]

    st.markdown(f"**Showing {len(filtered_df):,} rows** from {filtered_df['Transaction_ID'].nunique():,} transactions")
    st.dataframe(filtered_df.head(500), use_container_width=True, hide_index=True)

    # Download button
    csv = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Filtered Data (CSV)",
        data=csv,
        file_name="filtered_transactions.csv",
        mime="text/csv",
    )


# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#8888aa; font-size:0.85rem;'>"
    "Built with Streamlit • Association Rule Mining (Apriori & FP-Growth) • Plotly Visualizations"
    "</div>",
    unsafe_allow_html=True,
)
