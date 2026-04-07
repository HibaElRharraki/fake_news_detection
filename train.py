# ============================================================
# train.py — Entraînement + Sauvegarde des modèles
# ============================================================

import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pickle
import json
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix)
from src.data_loader   import load_data
from src.preprocessing import preprocess
from src.models        import train_naive_bayes, train_random_forest
from src.evaluation    import evaluate_model, plot_all

print("="*55)
print("🚀 TRAINING — FAKE NEWS DETECTION")
print("="*55)

# ── ÉTAPE 1 : Chargement ────────────────────────────────────
df = load_data("data/Fake.csv", "data/True.csv")

# ── ÉTAPE 2 : Prétraitement ─────────────────────────────────
X_train, X_test, y_train, y_test, tfidf = preprocess(df)

# ── ÉTAPE 3 : Entraînement ──────────────────────────────────
nb_model = train_naive_bayes(X_train, y_train)
rf_model = train_random_forest(X_train, y_train)

# ── ÉTAPE 4 : Évaluation + Visualisations ───────────────────
nb_pred = evaluate_model(nb_model, X_test, y_test, "NAIVE BAYES")
rf_pred = evaluate_model(rf_model, X_test, y_test, "RANDOM FOREST")
plot_all(df, nb_pred, rf_pred, y_test, rf_model, tfidf)

# ── ÉTAPE 5 : Sauvegarde modèles ────────────────────────────
os.makedirs("models", exist_ok=True)

with open("models/nb_model.pkl", "wb") as f: pickle.dump(nb_model, f)
with open("models/rf_model.pkl", "wb") as f: pickle.dump(rf_model, f)
with open("models/tfidf.pkl",    "wb") as f: pickle.dump(tfidf,    f)

print("\n✅ Modèles sauvegardés dans models/")

# ── ÉTAPE 6 : Sauvegarde complète → metrics.json ────────────
# Tout ce dont l'interface a besoin est calculé ici une seule fois.
# main.py charge ce fichier — RIEN n'est hardcodé dans le HTML.

# 6a — Métriques NB vs RF
metrics = {
    'Accuracy':  [round(accuracy_score(y_test, nb_pred)  * 100, 1),
                  round(accuracy_score(y_test, rf_pred)  * 100, 1)],
    'Precision': [round(precision_score(y_test, nb_pred) * 100, 1),
                  round(precision_score(y_test, rf_pred) * 100, 1)],
    'Recall':    [round(recall_score(y_test, nb_pred)    * 100, 1),
                  round(recall_score(y_test, rf_pred)    * 100, 1)],
    'F1-Score':  [round(f1_score(y_test, nb_pred)        * 100, 1),
                  round(f1_score(y_test, rf_pred)        * 100, 1)],
}

# 6b — Matrice de confusion RF (TN, FP, FN, TP)
cm = confusion_matrix(y_test, rf_pred)
# confusion_matrix retourne [[TN, FP], [FN, TP]] pour labels=[0,1]
tn, fp, fn, tp = cm.ravel()
confusion = {
    'tp': int(tp),   # Réel REAL → Prédit REAL
    'fp': int(fp),   # Réel REAL → Prédit FAKE
    'fn': int(fn),   # Réel FAKE → Prédit REAL
    'tn': int(tn),   # Réel FAKE → Prédit FAKE
}

# 6c — Feature importance (top 10)
feature_names = tfidf.get_feature_names_out()
importances   = rf_model.feature_importances_
top_idx       = importances.argsort()[-10:][::-1]
features = {
    'labels': [feature_names[i] for i in top_idx],
    'values': [round(float(importances[i]), 4) for i in top_idx],
}

# 6d — Stats dataset
n_fake  = int(df['label'].sum())
n_real  = int((df['label'] == 0).sum())
n_total = len(df)
dataset = {
    'total':   n_total,
    'fake':    n_fake,
    'real':    n_real,
    'fake_pct': round(n_fake / n_total * 100, 1),
    'real_pct': round(n_real / n_total * 100, 1),
    'split':   '80 / 20',
}

# 6e — Tout dans un seul fichier JSON
data_out = {
    'metrics':   metrics,
    'confusion': confusion,
    'features':  features,
    'dataset':   dataset,
}

with open("models/metrics.json", "w", encoding="utf-8") as f:
    json.dump(data_out, f, indent=2, ensure_ascii=False)

print("   models/metrics.json")
print("\n📊 Résumé :")
for name, (nb_val, rf_val) in metrics.items():
    print(f"   {name:<10}  NB: {nb_val}%   RF: {rf_val}%")
print(f"\n   Dataset  : {n_total} articles  ({n_fake} FAKE / {n_real} REAL)")
print(f"   Conf RF  : TP={tp}  FP={fp}  FN={fn}  TN={tn}")
print(f"   Top feat : {features['labels'][0]} ({features['values'][0]:.3f})")
print("\n🎉 Training terminé! Lance maintenant: python main.py")