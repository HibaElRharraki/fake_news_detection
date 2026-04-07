# ============================================================
# models.py — Entraînement des modèles
# ============================================================

from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

def train_naive_bayes(X_train, y_train):
    """Entraîne le modèle Naive Bayes Multinomial"""
    
    print("⏳ Entraînement Naive Bayes...")
    model = MultinomialNB(alpha=0.1)
    model.fit(X_train, y_train)
    print("✅ Naive Bayes terminé!")
    
    return model

def train_random_forest(X_train, y_train):
    """Entraîne le modèle Random Forest"""
    
    print("⏳ Entraînement Random Forest (patience...)...")
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=30,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print("✅ Random Forest terminé!")
    
    return model