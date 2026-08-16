import os
import sys
import pandas as pd

# Allow importing from current directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from generate_dataset import generate_dataset
from preprocess import clean_text
from tfidf_basic import run_tfidf_basic
from tfidf_improved import run_tfidf_improved
from vector_space import (
    compute_similarity_matrix,
    save_similarity_matrix,
    generate_similarity_comparison,
    plot_similarity_heatmap
)

def main():
    data_path = os.path.join("data", "news_dataset.csv")
    results_dir = "results"
    
    # 1. Dataset check / generation
    if not os.path.exists(data_path):
        print("Dataset not found. Generating dataset...")
        generate_dataset(output_path=data_path, random_state=42)
    else:
        print(f"Dataset found at {data_path}.")
        
    df = pd.read_csv(data_path)
    print(f"Dataset loaded. Total documents: {len(df)}")
    
    # 2. Preprocessing
    print("Text preprocessing in progress...")
    df["Cleaned_Text"] = df["Text"].apply(clean_text)
    print("Text preprocessing completed.")
    
    # 3. Basic TF-IDF
    print("Running Basic TF-IDF vectorization...")
    basic_vec, basic_matrix, basic_top = run_tfidf_basic(
        df["Cleaned_Text"], doc_ids=df["ID"].values, results_dir=results_dir
    )
    print("Basic TF-IDF completed. Created tfidf_basic.csv, top_terms_basic.csv, top_terms_basic.png.")
    
    # 4. Improved TF-IDF
    print("Running Improved TF-IDF vectorization...")
    improved_vec, improved_matrix, improved_top = run_tfidf_improved(
        df["Cleaned_Text"], doc_ids=df["ID"].values, results_dir=results_dir
    )
    print("Improved TF-IDF completed. Created tfidf_improved.csv, top_terms_improved.csv, top_terms_improved.png.")
    
    # 5. Vector Space Model & Cosine Similarity
    print("Computing cosine similarity matrices...")
    basic_sim = compute_similarity_matrix(basic_matrix)
    improved_sim = compute_similarity_matrix(improved_matrix)
    
    # Save basic similarity matrix
    save_similarity_matrix(basic_sim, df["ID"].values, output_path=os.path.join(results_dir, "similarity_matrix.csv"))
    print("Similarity matrix saved to results/similarity_matrix.csv.")
    
    # 6. Compare Basic vs Improved Similarity
    print("Generating similarity comparison...")
    generate_similarity_comparison(
        basic_sim, improved_sim, df["ID"].values, output_path=os.path.join(results_dir, "similarity_comparison.csv")
    )
    print("Similarity comparison saved to results/similarity_comparison.csv.")
    
    # 7. Similarity Heatmap
    print("Plotting similarity heatmap (30x30)...")
    plot_similarity_heatmap(
        improved_sim, df["ID"].values, subset_size=30, output_path=os.path.join(results_dir, "similarity_heatmap.png")
    )
    print("Heatmap saved to results/similarity_heatmap.png.")
    
    print("\nAll pipeline tasks executed successfully!")
    print(f"Outputs generated in '{results_dir}/':")
    for fname in sorted(os.listdir(results_dir)):
        print(f"  - {fname}")

if __name__ == "__main__":
    main()
