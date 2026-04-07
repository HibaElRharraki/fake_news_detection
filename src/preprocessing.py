# ============================================================
# preprocessing.py — Nettoyage NLP + TF-IDF
# ============================================================

import re
import nltk
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

nltk.download('stopwords', quiet=True)
nltk.download('wordnet',   quiet=True)
nltk.download('omw-1.4',   quiet=True)

from nltk.corpus import stopwords
from nltk.stem   import WordNetLemmatizer

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# ── NOMS DE MÉDIAS / SOURCES À SUPPRIMER ────────────────────
# Ces mots révèlent la SOURCE de l'article et non son contenu.
# Les laisser = le modèle apprend "reuters → REAL" au lieu
# d'apprendre le style rédactionnel réel → data leakage.
SOURCE_WORDS = {
    # Agences de presse
    'reuters', 'associated', 'press', 'afp', 'apnews',
    # Médias mainstream
    'cnn', 'bbc', 'nbc', 'abc', 'cbs', 'msnbc', 'npr',
    'fox', 'foxnews',
    # Journaux
    'nytimes', 'washington', 'wapo', 'guardian', 'huffpost',
    'huffington', 'breitbart', 'infowars', 'dailymail',
    'buzzfeed', 'politico', 'thehill',
    # Villes souvent utilisées comme datelines
    'london', 'york', 'angeles',
}

def clean_text(text):
    """Nettoie un article : minuscules, URLs, stopwords,
       noms de médias, lemmatisation"""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)   # URLs
    text = re.sub(r'[^a-z\s]',       '', text)   # ponctuation + chiffres
    tokens = text.split()
    tokens = [
        lemmatizer.lemmatize(w) for w in tokens
        if w not in stop_words
        and w not in SOURCE_WORDS          # ← filtre data leakage
        and len(w) > 2
    ]
    return ' '.join(tokens)

def preprocess(df):
    """Applique le nettoyage + TF-IDF + split train/test"""

    print("⏳ Nettoyage NLP en cours...")
    df['text_clean'] = df['text'].apply(clean_text)
    print("✅ Nettoyage terminé!")

    # ── Vérification rapide post-filtrage ───────────────────
    leaked = [w for w in SOURCE_WORDS
              if any(w in txt for txt in df['text_clean'].head(500))]
    if leaked:
        print(f"⚠️  Mots sources encore présents : {leaked}")
    else:
        print("✅ Aucun mot source détecté dans le corpus nettoyé.")

    print("⏳ Vectorisation TF-IDF...")
    X = df['text_clean']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf  = tfidf.transform(X_test)

    print(f"✅ TF-IDF terminé! Train: {X_train_tfidf.shape} — Test: {X_test_tfidf.shape}")

    return X_train_tfidf, X_test_tfidf, y_train, y_test, tfidf