# 🔍 Fake News Detection

Projet Machine Learning N°10 — Détection automatique de fausses nouvelles  
**Hiba El Rharraki & Zineb Nabih** — Licence ILSI — FSTM 2025-2026  
Encadrant : Pr. B. Hssina

---

## Description

Système de détection de fake news basé sur deux modèles NLP :
- **Naive Bayes Multinomial** — rapide, baseline solide
- **Random Forest** — plus puissant, fournit la feature importance

Pipeline complet : nettoyage texte → TF-IDF (bigrammes) → entraînement → interface web Flask.

---

## Structure du projet

```
fake_news_detection/
├── data/
│   ├── Fake.csv          ← dataset fake news (Kaggle)
│   └── True.csv          ← dataset real news (Kaggle)
├── models/               ← générés par train.py
│   ├── nb_model.pkl
│   ├── rf_model.pkl
│   ├── tfidf.pkl
│   └── metrics.json
├── outputs/              ← visualisations générées
│   ├── 01_exploration.png
│   ├── 02_confusion_matrices.png
│   ├── 03_comparaison_metriques.png
│   └── 04_feature_importance.png
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   └── predict.py
├── static/               ← images pour Flask
├── templates/
│   └── index.html
├── train.py              ← entraînement + sauvegarde
├── main.py               ← application web Flask
├── requirements.txt
└── README.md
```

---

## Installation

### 1. Cloner / télécharger le projet

```bash
git clone <url-du-repo>
cd fake_news_detection
```

### 2. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 3. Télécharger le dataset

Télécharger depuis [Kaggle — Fake and Real News Dataset](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset) et placer `Fake.csv` et `True.csv` dans le dossier `data/`.

---

## Utilisation

### Étape 1 — Entraîner les modèles (une seule fois)

```bash
python train.py
```

Génère dans `models/` : `nb_model.pkl`, `rf_model.pkl`, `tfidf.pkl`, `metrics.json`  
Génère dans `outputs/` : les 4 visualisations PNG

### Étape 2 — Lancer l'application web

```bash
python main.py
```

L'application s'ouvre automatiquement sur `http://127.0.0.1:5000`

---

## Dataset

| Propriété | Valeur |
|-----------|--------|
| Source | Kaggle — Fake and Real News Dataset |
| Total articles | 44 898 |
| FAKE | 23 481 (52.3%) |
| REAL | 21 417 (47.7%) |
| Valeurs manquantes | 0 |
| Split train/test | 80% / 20% |

---

## Résultats

| Métrique | Naive Bayes | Random Forest |
|----------|-------------|---------------|
| Accuracy | 95.5% | 99.7% |
| Precision | 95.9% | 99.8% |
| Recall | 95.5% | 99.7% |
| F1-Score | 95.7% | 99.7% |

> **Note :** Les métriques exactes sont recalculées à chaque `python train.py` et sauvegardées dans `models/metrics.json`. Les valeurs ci-dessus correspondent à l'entraînement initial.

---

## Pipeline NLP

```
Texte brut
    ↓  Minuscules + suppression URLs
    ↓  Suppression ponctuation et chiffres
    ↓  Suppression stopwords (NLTK english)
    ↓  Suppression noms de médias (reuters, cnn, bbc…)
    ↓  Lemmatisation (WordNet)
    ↓  TF-IDF vectorisation (5000 features, bigrammes)
    ↓
Matrice sparse → Modèles ML
```

---

## Dépendances principales

- `flask` — serveur web
- `scikit-learn` — modèles ML + TF-IDF
- `nltk` — stopwords + lemmatisation
- `pandas` / `numpy` — manipulation des données
- `matplotlib` / `seaborn` — visualisations