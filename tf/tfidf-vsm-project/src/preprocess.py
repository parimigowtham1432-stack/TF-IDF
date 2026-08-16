import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Safe download of required NLTK resources
for resource in ['stopwords', 'wordnet', 'punkt', 'omw-1.4']:
    try:
        nltk.data.find(f'corpora/{resource}')
    except LookupError:
        try:
            nltk.data.find(f'tokenizers/{resource}')
        except LookupError:
            nltk.download(resource, quiet=True)

lemmatizer = WordNetLemmatizer()
try:
    stop_words = set(stopwords.words('english'))
except Exception:
    stop_words = {
        'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've",
        "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his',
        'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself',
        'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom',
        'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be',
        'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a',
        'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at',
        'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during',
        'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on',
        'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when',
        'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
        'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
        'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now'
    }

def clean_text(text):
    """
    Performs text preprocessing:
    1. Lowercase
    2. Remove URLs
    3. Remove punctuation
    4. Remove numbers
    5. Remove extra whitespace
    6. Remove English stop words
    7. Tokenization & Lemmatization
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # 3. Remove punctuation
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # 4. Remove numbers
    text = re.sub(r'\d+', ' ', text)
    
    # 5. Remove extra whitespace & tokenize simple words
    tokens = text.split()
    
    # 6. Remove stop words & 7/8. Lemmatize
    cleaned_tokens = []
    for token in tokens:
        if token not in stop_words and len(token) > 1:
            lemmatized = lemmatizer.lemmatize(token)
            cleaned_tokens.append(lemmatized)
            
    return " ".join(cleaned_tokens)

if __name__ == "__main__":
    sample = "Artificial Intelligence is changing modern technology!"
    cleaned = clean_text(sample)
    print("Original:", sample)
    print("Cleaned:", cleaned)
