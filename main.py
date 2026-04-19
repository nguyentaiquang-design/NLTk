import nltk
import spacy
import string

# ---------------------------------------------------------
# PART 1: DOWNLOAD MODELS AND REQUIRED DATA
# ---------------------------------------------------------
# NLTK Downloads (Only needed the first time)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Load spaCy model (Need to run: python -m spacy download en_core_web_sm)
nlp = spacy.load("en_core_web_sm")

# ---------------------------------------------------------
# PART 2: DEFINE INPUT SENTENCES & GOLD STANDARD DATA
# ---------------------------------------------------------
sentences = [
    "The foxes are running quickly to the forest!",
    "She is reading several interesting books.",
    "Children love playing games on computers."
]

# Gold Data: Expected output after cleaning + lemmatization
# Remove stopwords, punctuation, and convert to base forms
gold_data = [
    ["fox", "run", "quickly", "forest"],
    ["read", "several", "interesting", "book"],
    ["child", "love", "play", "game", "computer"]
]

# ---------------------------------------------------------
# PART 3: PREPROCESSING FUNCTIONS
# ---------------------------------------------------------
def process_with_nltk(text):
    # 1. Tokenization
    tokens = word_tokenize(text)
    
    # 2. Lowercasing
    tokens = [word.lower() for word in tokens]
    
    # 3. Stopword & Punctuation Removal
    stop_words = set(stopwords.words('english'))
    punctuations = set(string.punctuation)
    clean_tokens = [w for w in tokens if w not in stop_words and w not in punctuations]
    
    # 4. Stemming (Just for illustration)
    stemmer = PorterStemmer()
    stemmed_tokens = [stemmer.stem(w) for w in clean_tokens]
    
    # 5. Lemmatization (Used for evaluation)
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(w) for w in clean_tokens]
    
    return lemmatized_tokens, stemmed_tokens

def process_with_spacy(text):
    doc = nlp(text)
    processed_tokens = []
    
    for token in doc:
        # Lowercasing, Stopword Removal, Punctuation Removal
        if not token.is_stop and not token.is_punct and token.text.strip():
            # Lemmatization (spaCy automatically returns lemma)
            processed_tokens.append(token.lemma_.lower())
            
    return processed_tokens

# ---------------------------------------------------------
# PART 4: EVALUATION FUNCTION
# ---------------------------------------------------------
def evaluate(predicted, gold):
    # Use sets to compare without order differences
    pred_set = set(predicted)
    gold_set = set(gold)
    
    true_positives = len(pred_set.intersection(gold_set))
    false_positives = len(pred_set - gold_set)
    false_negatives = len(gold_set - pred_set)
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # Jaccard Similarity used as token-level accuracy
    accuracy = true_positives / len(pred_set.union(gold_set)) if len(pred_set.union(gold_set)) > 0 else 0
    
    return accuracy, precision, recall, f1_score

# ---------------------------------------------------------
# PART 5: RUN & PRINT RESULTS
# ---------------------------------------------------------
print(f"{'='*60}\nCOMPARISON BETWEEN NLTK AND SPACY\n{'='*60}")

total_nltk_metrics = [0, 0, 0, 0]
total_spacy_metrics = [0, 0, 0, 0]

for i, (text, gold) in enumerate(zip(sentences, gold_data)):
    nltk_lemmatized, nltk_stemmed = process_with_nltk(text)
    spacy_processed = process_with_spacy(text)
    
    nltk_eval = evaluate(nltk_lemmatized, gold)
    spacy_eval = evaluate(spacy_processed, gold)
    
    # Accumulate metrics for averaging
    total_nltk_metrics = [sum(x) for x in zip(total_nltk_metrics, nltk_eval)]
    total_spacy_metrics = [sum(x) for x in zip(total_spacy_metrics, spacy_eval)]
    
    print(f"\nSentence {i+1}: {text}")
    print(f"  Gold Data         : {gold}")
    print(f"  NLTK Stemmed      : {nltk_stemmed} (Example)")
    print(f"  NLTK Lemmatized   : {nltk_lemmatized}")
    print(f"  spaCy Processed   : {spacy_processed}")

# Print average results
n = len(sentences)
print(f"\n{'='*60}\nAVERAGE EVALUATION RESULTS\n{'='*60}")
print(f"Library | Accuracy | Precision | Recall | F1-Score")
print(f"--------|----------|-----------|--------|---------")
print(f"NLTK    | {total_nltk_metrics[0]/n:.2f}     | {total_nltk_metrics[1]/n:.2f}      | {total_nltk_metrics[2]/n:.2f}   | {total_nltk_metrics[3]/n:.2f}")
print(f"spaCy   | {total_spacy_metrics[0]/n:.2f}     | {total_spacy_metrics[1]/n:.2f}      | {total_spacy_metrics[2]/n:.2f}   | {total_spacy_metrics[3]/n:.2f}")