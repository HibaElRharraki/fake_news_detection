# ============================================================
# main.py — Flask App (charge les modèles sauvegardés)
# ============================================================

import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pickle
import json
import webbrowser
import threading
from flask import Flask, render_template, request, jsonify
from src.preprocessing import clean_text

app = Flask(__name__)

# ── CHARGEMENT MODÈLES ──────────────────────────────────────
print("⏳ Chargement des modèles...")

if not os.path.exists("models/nb_model.pkl"):
    print("❌ Modèles introuvables! Lance d'abord: python train.py")
    sys.exit(1)

with open("models/nb_model.pkl", "rb") as f: nb_model = pickle.load(f)
with open("models/rf_model.pkl", "rb") as f: rf_model = pickle.load(f)
with open("models/tfidf.pkl",    "rb") as f: tfidf    = pickle.load(f)

print("✅ Modèles chargés!")

# ── CHARGEMENT DONNÉES DASHBOARD ────────────────────────────
# Toutes les stats viennent de metrics.json généré par train.py.
# Rien n'est hardcodé ici ni dans le HTML.
metrics_path = "models/metrics.json"
if os.path.exists(metrics_path):
    with open(metrics_path, encoding="utf-8") as f:
        stats = json.load(f)
else:
    # Fallback minimal si train.py n'a pas encore tourné
    stats = {
        'metrics':   {'Accuracy':[0,0],'Precision':[0,0],'Recall':[0,0],'F1-Score':[0,0]},
        'confusion': {'tp':0,'fp':0,'fn':0,'tn':0},
        'features':  {'labels':[],'values':[]},
        'dataset':   {'total':0,'fake':0,'real':0,'fake_pct':0,'real_pct':0,'split':'80/20'},
    }

print("✅ Dashboard prêt!")

# ── ROUTES ──────────────────────────────────────────────────
@app.route('/')
def index():
    # On passe chaque section séparément pour que Jinja2
    # puisse les utiliser directement dans le template.
    return render_template(
        'index.html',
        metrics   = stats['metrics'],
        confusion = stats['confusion'],
        features  = stats['features'],
        dataset   = stats['dataset'],
    )

@app.route('/predict', methods=['POST'])
def predict():
    data    = request.get_json()
    article = data.get('article', '') if data else ''

    if len(article.strip()) < 10:
        return jsonify({'error': 'Article trop court!'})

    try:
        cleaned    = clean_text(article)
        vectorized = tfidf.transform([cleaned])

        nb_res   = int(nb_model.predict(vectorized)[0])
        rf_res   = int(rf_model.predict(vectorized)[0])
        rf_proba = rf_model.predict_proba(vectorized)[0]
        nb_proba = nb_model.predict_proba(vectorized)[0]

        return jsonify({
            'nb_result':     'FAKE' if nb_res == 1 else 'REAL',
            'rf_result':     'FAKE' if rf_res == 1 else 'REAL',
            'rf_fake_pct':   round(rf_proba[1] * 100, 1),
            'rf_real_pct':   round(rf_proba[0] * 100, 1),
            'nb_confidence': round(max(nb_proba) * 100, 1),
            'rf_confidence': round(max(rf_proba) * 100, 1),
        })

    except Exception as e:
        return jsonify({'error': f'Erreur lors de l\'analyse: {str(e)}'}), 500

# ── LAUNCH ──────────────────────────────────────────────────
def open_browser():
    webbrowser.open('http://127.0.0.1:5000')

if __name__ == '__main__':
    print("🌐 Lancement du serveur...")
    threading.Timer(1.5, open_browser).start()
    app.run(debug=False)