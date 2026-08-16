# TF-IDF and Vector Space Similarity Analysis

An end-to-end Python and Streamlit project analyzing document collection representation, term weighting schemes, and document similarity using **TF-IDF (Term Frequency-Inverse Document Frequency)** and the **Vector Space Model (VSM)** with **Cosine Similarity**.

---

## 1. Project Title & Objective

**Project Title:** TF-IDF and Vector Space Similarity Analysis  
**Objective:** Represent news documents in a high-dimensional vector space using Term Frequency (TF) and Inverse Document Frequency (IDF), compute pairwise document cosine similarity scores, evaluate improvements offered by smoothed IDF, sublinear TF scaling, and bigram n-grams, and explore recommendations interactively via a Streamlit web application.

---

## 2. Dataset

- **Total Documents:** Exactly 300 news documents.
- **Categories (5):** Technology (60), Sports (60), Business (60), Politics (60), Entertainment (60).
- **Location:** `data/news_dataset.csv`
- **Columns:** `ID`, `Title`, `Text`, `Category`
- **Reproducibility:** Seeded with `random_state=42`.

---

## 3. Project Structure

```
tfidf-vsm-project/
├── data/
│   └── news_dataset.csv
├── results/
│   ├── tfidf_basic.csv
│   ├── tfidf_improved.csv
│   ├── top_terms_basic.csv
│   ├── top_terms_improved.csv
│   ├── similarity_matrix.csv
│   ├── similarity_comparison.csv
│   ├── top_terms_basic.png
│   ├── top_terms_improved.png
│   └── similarity_heatmap.png
├── src/
│   ├── generate_dataset.py
│   ├── preprocess.py
│   ├── tfidf_basic.py
│   ├── tfidf_improved.py
│   ├── vector_space.py
│   └── main.py
├── app.py
├── requirements.txt
└── README.md
```

---

## 4. Text Preprocessing

Implemented in `src/preprocess.py`:
1. **Lowercasing:** Converts text to lowercase.
2. **URL Removal:** Removes web URLs (`http://`, `www.`).
3. **Punctuation & Numbers Removal:** Cleans special characters and numeric digits.
4. **Whitespace Normalization:** Strips redundant spaces.
5. **Stop Words Removal:** Filters out common English stop words (NLTK list).
6. **Tokenization & Lemmatization:** Reduces words to base dictionary forms using NLTK `WordNetLemmatizer`.

---

## 5. Mathematical Formulas

### Term Frequency (TF)
$$\text{TF}(t, d) = \frac{\text{frequency of term } t \text{ in document } d}{\text{total number of terms in document } d}$$

### Basic Inverse Document Frequency (IDF)
$$\text{IDF}(t) = \log\left(\frac{N}{\text{df}(t)}\right)$$
*Where $N=300$ and $\text{df}(t)$ is the number of documents containing term $t$.*

### Basic TF-IDF
$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$

### Smoothed IDF (Improved)
$$\text{IDF}'(t) = \log\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$
*Prevents division by zero and extreme zero-IDF values for terms appearing in all documents.*

### Sublinear TF Scaling (Improved)
$$\text{TF}'(t, d) = 1 + \log(\text{TF}(t, d)) \quad \text{if } \text{TF}(t, d) > 0 \text{ else } 0$$
*Dampens the effect of terms appearing very frequently in a single document.*

### N-Grams
- **Basic:** `ngram_range=(1, 1)` (Unigrams only, e.g., *"machine"*, *"learning"*).
- **Improved:** `ngram_range=(1, 2)` (Unigrams & Bigrams, e.g., *"machine learning"*, *"artificial intelligence"*).

### Vector Space Model & Cosine Similarity
$$\text{Cosine Similarity}(\mathbf{A}, \mathbf{B}) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|} = \frac{\sum_{i=1}^n A_i B_i}{\sqrt{\sum_{i=1}^n A_i^2} \sqrt{\sum_{i=1}^n B_i^2}}$$

*Range:* $0$ (completely orthogonal/different) to $1$ (identical orientation).

---

## 6. How to Run

### Step 1: Install Requirements
```bash
pip install -r requirements.txt
```

### Step 2: Generate Dataset
```bash
python src/generate_dataset.py
```

### Step 3: Run Main Execution Pipeline
```bash
python src/main.py
```

### Step 4: Launch Streamlit Web Application
```bash
streamlit run app.py
```

---

## 7. Expected Results & Output Files

Running `python src/main.py` generates the following files in `results/`:
- `tfidf_basic.csv`: Full 300-document Basic TF-IDF matrix.
- `tfidf_improved.csv`: Full 300-document Improved TF-IDF matrix.
- `top_terms_basic.csv`: Top 20 terms by average basic TF-IDF.
- `top_terms_improved.csv`: Top 20 terms/bigrams by average improved TF-IDF.
- `similarity_matrix.csv`: 300x300 cosine similarity matrix.
- `similarity_comparison.csv`: Pairwise similarity comparison between Basic & Improved TF-IDF.
- `top_terms_basic.png`: Bar chart of top basic terms.
- `top_terms_improved.png`: Bar chart of top improved terms/bigrams.
- `similarity_heatmap.png`: 30x30 cosine similarity heatmap for first 30 documents.

---

## 8. Verification & Testing

1. **TEST 1 (Dataset Generation):** `python src/generate_dataset.py` produces `data/news_dataset.csv` with exactly 300 rows and 60 per category.
2. **TEST 2 (Pipeline Execution):** `python src/main.py` generates all 9 artifacts in `results/`.
3. **TEST 3 (Streamlit App):** `streamlit run app.py` launches an interactive multi-tab interface.
4. **TEST 4 (Custom Search):** Entering *"Artificial intelligence and machine learning are transforming modern software technology."* returns top 5 relevant technology documents sorted by cosine similarity.
