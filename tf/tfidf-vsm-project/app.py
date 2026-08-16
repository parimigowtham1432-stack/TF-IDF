import os
import sys
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure src directory is in Python path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from generate_dataset import generate_dataset
from preprocess import clean_text
from tfidf_basic import run_tfidf_basic
from tfidf_improved import run_tfidf_improved
from vector_space import (
    compute_similarity_matrix,
    get_top_k_similar_docs,
    search_custom_text
)

# Page configuration
st.set_page_config(
    page_title="TF-IDF & Vector Space Similarity Analyzer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern Custom CSS Styling & UI System
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Hero Banner */
    .hero-container {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 50%, #334155 100%);
        border-radius: 16px;
        padding: 2.2rem 2.5rem;
        color: #FFFFFF;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.25);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin-bottom: 0.4rem;
        background: linear-gradient(90deg, #38BDF8, #818CF8, #C084FC);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #94A3B8;
        font-weight: 500;
        margin-bottom: 1.2rem;
    }
    .pill-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.15);
        color: #E2E8F0;
        font-size: 0.82rem;
        font-weight: 600;
        padding: 0.35rem 0.85rem;
        border-radius: 9999px;
        margin-right: 0.5rem;
        margin-bottom: 0.3rem;
    }

    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 1.2rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08);
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #0F172A;
    }
    .kpi-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Category Badges */
    .badge-tech { background-color: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
    .badge-sports { background-color: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
    .badge-business { background-color: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
    .badge-politics { background-color: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
    .badge-entertainment { background-color: #F5F3FF; color: #6D28D9; border: 1px solid #DDD6FE; }

    .cat-badge {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 700;
    }

    /* Sidebar Styling */
    .sidebar-header {
        font-size: 1.2rem;
        font-weight: 700;
        color: #38BDF8;
        margin-bottom: 0.8rem;
    }
    .sidebar-card {
        background: rgba(30, 41, 59, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.1rem;
        margin-bottom: 1rem;
    }
    
    /* Result Cards */
    .result-card {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 1.3rem;
        border-left: 5px solid #3B82F6;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
    }
    .sim-score-pill {
        background: #3B82F6;
        color: #FFFFFF;
        font-weight: 700;
        font-size: 0.85rem;
        padding: 0.3rem 0.75rem;
        border-radius: 9999px;
        float: right;
    }

    /* Custom Streamlit Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        border-radius: 8px 8px 0 0;
        font-weight: 700;
        font-size: 0.95rem;
        color: #64748B;
        padding: 0 16px;
    }
    .stTabs [aria-selected="true"] {
        color: #0F172A !important;
        background-color: #F8FAFC !important;
        border-bottom: 3px solid #38BDF8 !important;
    }
    </style>
""", unsafe_allow_html=True)

# Data loading & caching
@st.cache_data
def load_and_preprocess_data():
    data_path = os.path.join("data", "news_dataset.csv")
    if not os.path.exists(data_path):
        generate_dataset(output_path=data_path, random_state=42)
        
    df = pd.read_csv(data_path)
    df["Cleaned_Text"] = df["Text"].apply(clean_text)
    return df

@st.cache_resource
def load_tfidf_models(df):
    cleaned_texts = df["Cleaned_Text"].values
    doc_ids = df["ID"].values
    
    # Run Basic TF-IDF
    basic_vec, basic_matrix, basic_top = run_tfidf_basic(cleaned_texts, doc_ids=doc_ids, results_dir="results")
    basic_sim = compute_similarity_matrix(basic_matrix)
    
    # Run Improved TF-IDF
    improved_vec, improved_matrix, improved_top = run_tfidf_improved(cleaned_texts, doc_ids=doc_ids, results_dir="results")
    improved_sim = compute_similarity_matrix(improved_matrix)
    
    return {
        "basic_vec": basic_vec,
        "basic_matrix": basic_matrix,
        "basic_top": basic_top,
        "basic_sim": basic_sim,
        "improved_vec": improved_vec,
        "improved_matrix": improved_matrix,
        "improved_top": improved_top,
        "improved_sim": improved_sim
    }

# Hero Banner
st.markdown("""
<div class="hero-container">
    <div class="hero-title">⚡ TF-IDF & Vector Space Similarity Analyzer</div>
    <div class="hero-subtitle">Document Collection Representation, Term Weighting Models & Cosine Similarity</div>
    <div>
        <span class="pill-badge">📄 300 News Articles</span>
        <span class="pill-badge">🏷️ 5 Categories (60 each)</span>
        <span class="pill-badge">📐 Vector Space Model</span>
        <span class="pill-badge">🎯 Cosine Similarity</span>
        <span class="pill-badge">🚫 Zero ML Classifiers</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Load data and models
with st.spinner("Initializing dataset and TF-IDF models..."):
    df_dataset = load_and_preprocess_data()
    models = load_tfidf_models(df_dataset)

# Clean Sidebar Design (Removed icon image)
with st.sidebar:
    st.markdown('<div class="sidebar-header">⚡ Project Architecture</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="sidebar-card">
        <div style="font-weight:700; color:#F8FAFC; margin-bottom:0.6rem;">Core Pipeline</div>
        <div style="font-size:0.85rem; color:#94A3B8; line-height:1.6;">
            1. <b>Dataset Generator</b> (300 docs)<br>
            2. <b>NLTK Preprocessing</b> (Lemmatization)<br>
            3. <b>Basic TF-IDF</b> (Unigrams)<br>
            4. <b>Improved TF-IDF</b> (Sublinear TF + Smoothed IDF + Bigrams)<br>
            5. <b>Vector Space Model</b> (Cosine Sim)
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-card">
        <div style="font-weight:700; color:#F8FAFC; margin-bottom:0.6rem;">Category Breakdown</div>
        <div style="font-size:0.85rem; color:#CBD5E1; line-height:1.8;">
            💻 Technology: <b>60</b><br>
            ⚽ Sports: <b>60</b><br>
            📈 Business: <b>60</b><br>
            🏛️ Politics: <b>60</b><br>
            🎬 Entertainment: <b>60</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption("TF-IDF & Vector Space Similarity Project")

# Tabs setup
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Dataset Explorer",
    "🔤 Basic TF-IDF",
    "🚀 Improved TF-IDF",
    "🎯 Document VSM Search",
    "📝 Custom Query Search",
    "⚖️ Model Comparison"
])

# Helper for category CSS class
def get_cat_badge_html(cat_name):
    cat_lower = str(cat_name).lower()
    return f'<span class="cat-badge badge-{cat_lower}">{cat_name}</span>'

# -------------------------------------------------------------------
# TAB 1: DATASET EXPLORER
# -------------------------------------------------------------------
with tab1:
    st.subheader("Dataset Collection Overview")
    st.markdown("Explore the 300 synthetic news articles balanced evenly across 5 domains.")
    
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    with col1:
        st.markdown("""<div class="kpi-card"><div class="kpi-value">300</div><div class="kpi-label">Total Docs</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""<div class="kpi-card"><div class="kpi-value" style="color:#1D4ED8;">60</div><div class="kpi-label">Technology</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class="kpi-card"><div class="kpi-value" style="color:#047857;">60</div><div class="kpi-label">Sports</div></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown("""<div class="kpi-card"><div class="kpi-value" style="color:#B45309;">60</div><div class="kpi-label">Business</div></div>""", unsafe_allow_html=True)
    with col5:
        st.markdown("""<div class="kpi-card"><div class="kpi-value" style="color:#B91C1C;">60</div><div class="kpi-label">Politics</div></div>""", unsafe_allow_html=True)
    with col6:
        st.markdown("""<div class="kpi-card"><div class="kpi-value" style="color:#6D28D9;">60</div><div class="kpi-label">Entertainment</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    col_left, col_right = st.columns([1.2, 1])
    
    with col_left:
        st.markdown("### Search & Filter Dataset")
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            selected_cat = st.selectbox("Category Filter", ["All"] + list(df_dataset["Category"].unique()))
        with f_col2:
            search_term = st.text_input("Keyword Search", "", placeholder="e.g. artificial, match, market")
            
        filtered_df = df_dataset.copy()
        if selected_cat != "All":
            filtered_df = filtered_df[filtered_df["Category"] == selected_cat]
        if search_term:
            filtered_df = filtered_df[
                filtered_df["Title"].str.contains(search_term, case=False) | 
                filtered_df["Text"].str.contains(search_term, case=False)
            ]
            
        st.dataframe(filtered_df[["ID", "Title", "Category", "Text"]], use_container_width=True, height=380)

    with col_right:
        st.markdown("### Document Distribution")
        cat_counts = df_dataset["Category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.barplot(x="Count", y="Category", data=cat_counts, hue="Category", legend=False, palette="Blues_r", ax=ax)
        ax.set_title("Balanced Category Distribution (60/Cat)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Number of Articles")
        st.pyplot(fig)
        plt.close()

# -------------------------------------------------------------------
# TAB 2: BASIC TF-IDF
# -------------------------------------------------------------------
with tab2:
    st.subheader("Basic TF-IDF Formulation")
    
    st.latex(r"""
    \text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t) = \left( \frac{\text{count}(t, d)}{\sum_{t'} \text{count}(t', d)} \right) \times \log\left( \frac{N}{\text{df}(t)} \right)
    """)
    
    st.info("💡 **Basic Model Parameters:** `smooth_idf=False`, `sublinear_tf=False`, `ngram_range=(1,1)` (Unigrams only), `norm='l2'`")
    
    vocab_size_basic = len(models["basic_vec"].get_feature_names_out())
    st.metric("Total Basic Vocabulary Size (Unigrams)", vocab_size_basic)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Top 20 Terms by Average Basic TF-IDF Score")
        st.dataframe(models["basic_top"].head(20), use_container_width=True, height=450)
        
    with col2:
        st.markdown("### Top Terms Visualization")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.barplot(x="average_tfidf", y="term", data=models["basic_top"].head(20), hue="term", legend=False, palette="viridis", ax=ax)
        ax.set_title("Top 20 Terms (Basic Unigram TF-IDF)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Average TF-IDF Score Across 300 Documents")
        st.pyplot(fig)
        plt.close()

# -------------------------------------------------------------------
# TAB 3: IMPROVED TF-IDF
# -------------------------------------------------------------------
with tab3:
    st.subheader("Improved TF-IDF Formulation")
    
    st.latex(r"""
    \text{TF}'(t, d) = 1 + \log(\text{TF}(t, d)) \quad (\text{for } \text{TF} > 0)
    """)
    st.latex(r"""
    \text{IDF}'(t) = \log\left( \frac{1 + N}{1 + \text{df}(t)} \right) + 1
    """)
    
    st.success("""
    ✨ **Key Enhancements Implemented:**
    1. **Smoothed IDF:** Adds $+1$ to numerator and denominator to prevent division by zero and extreme zero weights.
    2. **Sublinear TF Scaling:** Logarithmic scaling dampens word frequency saturation.
    3. **Unigrams + Bigrams (`ngram_range=(1, 2)`):** Captures multi-word domain key phrases like *'artificial intelligence'*, *'machine learning'*, *'stock market'*.
    """)
    
    vocab_size_improved = len(models["improved_vec"].get_feature_names_out())
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Basic Vocabulary (Unigrams)", vocab_size_basic)
    c2.metric("Improved Vocabulary (Unigrams + Bigrams)", vocab_size_improved)
    c3.metric("Vocabulary Expansion", f"+{vocab_size_improved - vocab_size_basic} terms")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Top 20 Terms & Bigrams (Improved TF-IDF)")
        st.dataframe(models["improved_top"].head(20), use_container_width=True, height=450)
        
    with col2:
        st.markdown("### Top Terms/Bigrams Visualization")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.barplot(x="average_tfidf", y="term", data=models["improved_top"].head(20), hue="term", legend=False, palette="magma", ax=ax)
        ax.set_title("Top 20 Terms & Phrases (Improved TF-IDF)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Average TF-IDF Score Across 300 Documents")
        st.pyplot(fig)
        plt.close()

# -------------------------------------------------------------------
# TAB 4: VECTOR SPACE MODEL
# -------------------------------------------------------------------
with tab4:
    st.subheader("Vector Space Model & Cosine Similarity Lookup")
    
    st.latex(r"""
    \text{Cosine Similarity}(\mathbf{A}, \mathbf{B}) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|} = \frac{\sum_{i=1}^n A_i B_i}{\sqrt{\sum_{i=1}^n A_i^2} \sqrt{\sum_{i=1}^n B_i^2}}
    """)
    
    doc_options = [f"ID {row['ID']} - {row['Title']} [{row['Category']}]" for _, row in df_dataset.iterrows()]
    selected_doc_str = st.selectbox("Select a Target Document to Find Similar News Articles", doc_options)
    
    selected_id = int(selected_doc_str.split()[1])
    doc_idx = df_dataset[df_dataset["ID"] == selected_id].index[0]
    selected_doc = df_dataset.iloc[doc_idx]
    
    st.markdown(f"""
    <div style="background:#F1F5F9; border-left: 5px solid #38BDF8; padding: 1.2rem; border-radius: 8px; margin: 1rem 0;">
        <div style="font-weight:800; font-size:1.1rem; color:#0F172A;">Document #{selected_id}: {selected_doc['Title']}</div>
        <div style="margin-top:0.4rem;">Category: {get_cat_badge_html(selected_doc['Category'])}</div>
        <div style="color:#475569; margin-top:0.6rem; font-style:italic;">"{selected_doc['Text']}"</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### Top 5 Most Similar Documents in Collection")
    sim_docs = get_top_k_similar_docs(doc_idx, models["improved_sim"], df_dataset, top_k=5)
    
    for idx, row in sim_docs.iterrows():
        score = row["Similarity Score"]
        st.markdown(f"""
        <div class="result-card">
            <span class="sim-score-pill">Similarity: {score:.4f}</span>
            <div style="font-weight:700; font-size:1rem; color:#0F172A; margin-bottom:0.3rem;">
                Doc #{row['Document ID']} — {row['Document Title']}
            </div>
            <div>Category: {get_cat_badge_html(row['Category'])}</div>
            <div style="color:#475569; font-size:0.9rem; margin-top:0.5rem;">{row['Text']}</div>
        </div>
        """, unsafe_allow_html=True)

# -------------------------------------------------------------------
# TAB 5: CUSTOM TEXT QUERY SEARCH
# -------------------------------------------------------------------
with tab5:
    st.subheader("Custom Text Vector Search Engine")
    st.markdown("Type any news paragraph to transform it into a TF-IDF vector and compute cosine similarity against all 300 articles.")
    
    user_input = st.text_area(
        "Enter query text paragraph:", 
        value="Artificial intelligence and machine learning are transforming modern software technology.",
        height=100
    )
    
    if st.button("🔍 Find Similar Documents", type="primary"):
        if not user_input.strip():
            st.warning("Please enter a non-empty query paragraph.")
        else:
            with st.spinner("Vectorizing query & calculating cosine similarity matrix..."):
                results_df = search_custom_text(
                    user_input,
                    clean_text,
                    models["improved_vec"],
                    models["improved_matrix"],
                    df_dataset,
                    top_k=5
                )
                
            st.markdown("### Top 5 Matching Articles")
            for _, row in results_df.iterrows():
                score = row["Similarity Score"]
                st.markdown(f"""
                <div class="result-card">
                    <span class="sim-score-pill">Match Score: {score:.4f}</span>
                    <div style="font-weight:700; font-size:1rem; color:#0F172A; margin-bottom:0.3rem;">
                        Rank #{row['Rank']} | Doc #{row['Document ID']} — {row['Document Title']}
                    </div>
                    <div>Category: {get_cat_badge_html(row['Category'])}</div>
                    <div style="color:#475569; font-size:0.9rem; margin-top:0.5rem;">{row['Text']}</div>
                </div>
                """, unsafe_allow_html=True)

# -------------------------------------------------------------------
# TAB 6: MODEL COMPARISON
# -------------------------------------------------------------------
with tab6:
    st.subheader("Basic vs. Improved TF-IDF Comparison")
    
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Model Specification Summary")
        comp_summary = pd.DataFrame({
            "Feature": ["IDF Formula", "TF Formula", "N-Gram Range", "Vocabulary Size", "Top Term"],
            "Basic TF-IDF": ["log(N / df)", "Linear (Frequency / Length)", "(1, 1) Unigrams", str(vocab_size_basic), str(models["basic_top"].iloc[0]["term"])],
            "Improved TF-IDF": ["log((1+N)/(1+df)) + 1", "Sublinear (1 + log(TF))", "(1, 2) Unigrams + Bigrams", str(vocab_size_improved), str(models["improved_top"].iloc[0]["term"])]
        })
        st.table(comp_summary)
        
    with c2:
        st.markdown("#### Document Subset Similarity Heatmap (First 30 Documents)")
        heatmap_path = os.path.join("results", "similarity_heatmap.png")
        if os.path.exists(heatmap_path):
            st.image(heatmap_path, use_container_width=True)
        else:
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(models["improved_sim"][:30, :30], cmap="YlGnBu", ax=ax)
            ax.set_title("Cosine Similarity Heatmap (First 30 Docs)")
            st.pyplot(fig)
            plt.close()
            
    st.markdown("---")
    st.markdown("### Pairwise Similarity Score Calculator")
    col_a, col_b = st.columns(2)
    
    doc_list = [f"ID {row['ID']} - {row['Title']}" for _, row in df_dataset.iterrows()]
    with col_a:
        doc_a_str = st.selectbox("Select Document A", doc_list, index=0)
    with col_b:
        doc_b_str = st.selectbox("Select Document B", doc_list, index=1)
        
    doc_a_id = int(doc_a_str.split()[1])
    doc_b_id = int(doc_b_str.split()[1])
    
    idx_a = df_dataset[df_dataset["ID"] == doc_a_id].index[0]
    idx_b = df_dataset[df_dataset["ID"] == doc_b_id].index[0]
    
    basic_score = models["basic_sim"][idx_a, idx_b]
    improved_score = models["improved_sim"][idx_a, idx_b]
    
    res_c1, res_c2 = st.columns(2)
    res_c1.metric("Basic TF-IDF Cosine Similarity", f"{basic_score:.4f}")
    res_c2.metric("Improved TF-IDF Cosine Similarity", f"{improved_score:.4f}")
