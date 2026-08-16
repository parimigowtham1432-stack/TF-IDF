import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

def compute_similarity_matrix(tfidf_matrix):
    """
    Computes pairwise cosine similarity matrix (N x N).
    """
    return cosine_similarity(tfidf_matrix, tfidf_matrix)

def save_similarity_matrix(sim_matrix, doc_ids, output_path="results/similarity_matrix.csv"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc_labels = [f"Doc_{i}" for i in doc_ids]
    df_sim = pd.DataFrame(sim_matrix, index=doc_labels, columns=doc_labels)
    df_sim.to_csv(output_path)
    return df_sim

def get_top_k_similar_docs(doc_index, sim_matrix, df_dataset, top_k=5):
    """
    Finds top K most similar documents for a given document index (0-indexed).
    Excludes the document itself.
    """
    scores = sim_matrix[doc_index]
    # Sort indices descending
    sorted_indices = np.argsort(scores)[::-1]
    
    results = []
    for idx in sorted_indices:
        if idx == doc_index:
            continue
        doc_row = df_dataset.iloc[idx]
        results.append({
            "Document ID": doc_row["ID"],
            "Document Title": doc_row["Title"],
            "Category": doc_row["Category"],
            "Similarity Score": float(scores[idx]),
            "Text": doc_row["Text"]
        })
        if len(results) >= top_k:
            break
            
    return pd.DataFrame(results)

def search_custom_text(custom_text, preprocess_func, vectorizer, tfidf_matrix, df_dataset, top_k=5):
    """
    Cleans custom text, transforms using fitted vectorizer, computes cosine similarity,
    and returns top K matching documents.
    """
    cleaned = preprocess_func(custom_text)
    if not cleaned:
        return pd.DataFrame(columns=["Rank", "Document ID", "Document Title", "Category", "Similarity Score", "Text"])
        
    query_vector = vectorizer.transform([cleaned])
    sim_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
    
    sorted_indices = np.argsort(sim_scores)[::-1]
    results = []
    
    for rank, idx in enumerate(sorted_indices[:top_k], start=1):
        doc_row = df_dataset.iloc[idx]
        results.append({
            "Rank": rank,
            "Document ID": doc_row["ID"],
            "Document Title": doc_row["Title"],
            "Category": doc_row["Category"],
            "Similarity Score": float(sim_scores[idx]),
            "Text": doc_row["Text"]
        })
        
    return pd.DataFrame(results)

def generate_similarity_comparison(basic_sim_matrix, improved_sim_matrix, doc_ids, output_path="results/similarity_comparison.csv", sample_pairs=1000):
    """
    Compares basic vs improved similarity scores across document pairs.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    n = len(doc_ids)
    pairs = []
    
    # Iterate over unique document pairs (upper triangle)
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append({
                "document_a": f"Doc_{doc_ids[i]}",
                "document_b": f"Doc_{doc_ids[j]}",
                "basic_similarity": float(basic_sim_matrix[i, j]),
                "improved_similarity": float(improved_sim_matrix[i, j])
            })
            count += 1
            
    df_comp = pd.DataFrame(pairs)
    df_comp.to_csv(output_path, index=False)
    return df_comp

def plot_similarity_heatmap(sim_matrix, doc_ids, subset_size=30, output_path="results/similarity_heatmap.png"):
    """
    Plots a 30x30 similarity heatmap for the first 30 documents.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    sub_matrix = sim_matrix[:subset_size, :subset_size]
    labels = [f"D{i}" for i in doc_ids[:subset_size]]
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(sub_matrix, xticklabels=labels, yticklabels=labels, cmap="YlGnBu", annot=False, cbar=True)
    plt.title(f"Cosine Similarity Heatmap (First {subset_size} Documents)", fontsize=14, fontweight="bold")
    plt.xlabel("Document ID", fontsize=12)
    plt.ylabel("Document ID", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
