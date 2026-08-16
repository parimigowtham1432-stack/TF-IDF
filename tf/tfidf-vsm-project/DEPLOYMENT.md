# Deployment Guide - Hugging Face Spaces & Docker

This guide details how to deploy the **TF-IDF & Vector Space Similarity Analyzer** to **Hugging Face Spaces** (Free Cloud Hosting) or run it in a **Docker Container**.

---

## Option 1: Hugging Face Spaces (Free Web Hosting)

Hugging Face Spaces provides free, instant cloud hosting for Streamlit applications.

### Step 1: Create a Space on Hugging Face
1. Log in to [Hugging Face](https://huggingface.co/) (create a free account if needed).
2. Go to **[huggingface.co/spaces](https://huggingface.co/spaces)** and click **"Create new Space"**.
3. Fill in the details:
   - **Space Name:** `tfidf-vector-space-analyzer`
   - **License:** `mit`
   - **Select Space SDK:** Choose **Streamlit** (or **Docker**).
   - **Space Hardware:** Select **Free (CPU basic · 2 vCPU · 16 GB)**.
4. Click **"Create Space"**.

### Step 2: Upload Project Files
Upload or push the following files to your Hugging Face Space repository:

```
├── app.py
├── requirements.txt
├── Dockerfile
├── .streamlit/
│   └── config.toml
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
└── src/
    ├── generate_dataset.py
    ├── preprocess.py
    ├── tfidf_basic.py
    ├── tfidf_improved.py
    ├── vector_space.py
    └── main.py
```

### Step 3: Automatic Build & Launch
Once uploaded, Hugging Face automatically detects `requirements.txt` and `app.py`, installs dependencies, and serves your app live at a public URL:  
`https://huggingface.co/spaces/YOUR_USERNAME/tfidf-vector-space-analyzer`

---

## Option 2: Docker Container (Local / Cloud Server)

A ready-to-use [`Dockerfile`](file:///d:/tf/tfidf-vsm-project/Dockerfile) has been created in the project root.

### Step 1: Build the Docker Image
```bash
docker build -t tfidf-vsm-app .
```

### Step 2: Run the Docker Container
```bash
docker run -d -p 8501:8501 --name tfidf-app tfidf-vsm-app
```

## Option 3: Why Netlify Shows "Page Not Found" (404)

**Netlify is a static website host** (for HTML, CSS, JavaScript, React, Vue, Next.js). Netlify **cannot** run a live Python server (`streamlit run app.py`).

Because Streamlit relies on Python execution, Pandas, and Scikit-Learn in real time:
- Netlify looks for `index.html` and returns **404: Page Not Found** because there is no static website build directory.
- **Solution:** Use **[Streamlit Community Cloud](https://share.streamlit.io/)** (100% Free) or **[Hugging Face Spaces](https://huggingface.co/spaces)** (100% Free), which run full Python servers out of the box.

---

## Deploying Free on Streamlit Community Cloud (Recommended 1-Click)

1. Push your project repository to **GitHub**.
2. Go to **[share.streamlit.io](https://share.streamlit.io)** and log in with GitHub.
3. Click **"New App"**.
4. Select your repository, set Main file path to `app.py`, and click **Deploy**.

