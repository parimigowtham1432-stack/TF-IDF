import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer

def run_tfidf_basic(cleaned_texts, doc_ids=None, results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)
    
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        smooth_idf=False,
        sublinear_tf=False,
        ngram_range=(1, 1),
        norm="l2"
    )
    
    # Fit and transform
    tfidf_matrix = vectorizer.fit_transform(cleaned_texts)
    feature_names = vectorizer.get_feature_names_out()
    
    # Dense array for CSV export
    dense_matrix = tfidf_matrix.toarray()
    
    # 1. Save TF-IDF Matrix CSV
    if doc_ids is not None:
        df_tfidf = pd.DataFrame(dense_matrix, index=[f"Doc_{i}" for i in doc_ids], columns=feature_names)
    else:
        df_tfidf = pd.DataFrame(dense_matrix, columns=feature_names)
        
    df_tfidf.to_csv(os.path.join(results_dir, "tfidf_basic.csv"))
    
    # 2. Calculate average TF-IDF score for each term
    mean_tfidf = np.asarray(dense_matrix).mean(axis=0)
    df_top = pd.DataFrame({
        "term": feature_names,
        "average_tfidf": mean_tfidf
    }).sort_values(by="average_tfidf", ascending=False)
    
    top_20 = df_top.head(20).reset_index(drop=True)
    top_20.to_csv(os.path.join(results_dir, "top_terms_basic.csv"), index=False)
    
    # 3. Create Bar Chart PNG
    plt.figure(figsize=(10, 6))
    sns.barplot(x="average_tfidf", y="term", data=top_20, hue="term", legend=False, palette="viridis")
    plt.title("Top 20 Terms by Average Basic TF-IDF Score", fontsize=14, fontweight="bold")
    plt.xlabel("Average TF-IDF Score", fontsize=12)
    plt.ylabel("Term", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "top_terms_basic.png"), dpi=300)
    plt.close()
    
    return vectorizer, tfidf_matrix, df_top

if __name__ == "__main__":
    from preprocess import clean_text
    sample_texts = [
        clean_text("Artificial Intelligence advances in machine learning."),
        clean_text("Cricket team wins championship match in stadium.")
    ]
    vec, mat, top = run_tfidf_basic(sample_texts, doc_ids=[1, 2], results_dir="../results")
    print("Basic TF-IDF completed. Top term:", top.iloc[0]["term"])
