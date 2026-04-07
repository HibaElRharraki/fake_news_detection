# ============================================================
# evaluation.py — Métriques + Visualisations
# ============================================================

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_score, recall_score,
                             f1_score, classification_report)

def evaluate_model(model, X_test, y_test, model_name):
    """Évalue un modèle et affiche les métriques"""

    pred = model.predict(X_test)

    print(f"\n{'='*55}")
    print(f"📊 RÉSULTATS — {model_name}")
    print(f"{'='*55}")
    print(f"Accuracy  : {accuracy_score(y_test, pred):.4f}")
    print(f"Precision : {precision_score(y_test, pred):.4f}")
    print(f"Recall    : {recall_score(y_test, pred):.4f}")
    print(f"F1-Score  : {f1_score(y_test, pred):.4f}")
    print(classification_report(y_test, pred,
          target_names=['REAL', 'FAKE']))

    return pred

def plot_all(df, nb_pred, rf_pred, y_test, rf_model, tfidf):
    """Génère et sauvegarde les 4 visualisations"""

    # ── 01 : Exploration ────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Exploration du Dataset — Fake News Detection',
                 fontsize=14, fontweight='bold')

    counts = df['label'].value_counts()
    axes[0].bar(['REAL', 'FAKE'], [counts[0], counts[1]],
                color=['#2ecc71', '#e74c3c'], width=0.5)
    axes[0].set_title('Distribution FAKE vs REAL')
    axes[0].set_ylabel("Nombre d'articles")
    for i, v in enumerate([counts[0], counts[1]]):
        axes[0].text(i, v + 100, str(v),
                     ha='center', fontweight='bold')

    df['text_length'] = df['text'].astype(str).apply(len)
    axes[1].hist(df[df['label']==0]['text_length'],
                 bins=50, alpha=0.6, color='#2ecc71', label='REAL')
    axes[1].hist(df[df['label']==1]['text_length'],
                 bins=50, alpha=0.6, color='#e74c3c', label='FAKE')
    axes[1].set_title('Longueur des articles')
    axes[1].set_xlabel('Nombre de caractères')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('outputs/01_exploration.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ 01_exploration.png sauvegardé")

    # ── 02 : Matrices de confusion ──────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Matrices de Confusion', fontsize=14, fontweight='bold')

    for ax, pred, title, cmap in zip(
        axes,
        [nb_pred, rf_pred],
        ['Naive Bayes', 'Random Forest'],
        ['Blues', 'Reds']
    ):
        cm = confusion_matrix(y_test, pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, ax=ax,
                    xticklabels=['REAL','FAKE'],
                    yticklabels=['REAL','FAKE'])
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Prédit')
        ax.set_ylabel('Réel')

    plt.tight_layout()
    plt.savefig('outputs/02_confusion_matrices.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ 02_confusion_matrices.png sauvegardé")

    # ── 03 : Comparaison métriques ──────────────────────────
    from sklearn.metrics import precision_score, recall_score, f1_score

    metrics = {
        'Accuracy':  [accuracy_score(y_test, nb_pred),
                      accuracy_score(y_test, rf_pred)],
        'Precision': [precision_score(y_test, nb_pred),
                      precision_score(y_test, rf_pred)],
        'Recall':    [recall_score(y_test, nb_pred),
                      recall_score(y_test, rf_pred)],
        'F1-Score':  [f1_score(y_test, nb_pred),
                      f1_score(y_test, rf_pred)],
    }

    x = range(len(metrics))
    fig, ax = plt.subplots(figsize=(10, 6))
    b1 = ax.bar([i-0.2 for i in x],
                [v[0] for v in metrics.values()],
                width=0.4, label='Naive Bayes', color='#3498db')
    b2 = ax.bar([i+0.2 for i in x],
                [v[1] for v in metrics.values()],
                width=0.4, label='Random Forest', color='#e74c3c')

    for bar in b1:
        ax.text(bar.get_x()+bar.get_width()/2,
                bar.get_height()+0.005,
                f'{bar.get_height():.3f}',
                ha='center', fontsize=9)
    for bar in b2:
        ax.text(bar.get_x()+bar.get_width()/2,
                bar.get_height()+0.005,
                f'{bar.get_height():.3f}',
                ha='center', fontsize=9)

    ax.set_xticks(list(x))
    ax.set_xticklabels(metrics.keys())
    ax.set_ylim(0.85, 1.02)
    ax.set_title('Comparaison NB vs RF', fontweight='bold', fontsize=13)
    ax.set_ylabel('Score')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('outputs/03_comparaison_metriques.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ 03_comparaison_metriques.png sauvegardé")

    # ── 04 : Feature importance ─────────────────────────────
    feature_names = tfidf.get_feature_names_out()
    importances   = rf_model.feature_importances_
    top_idx       = importances.argsort()[-20:][::-1]
    top_words     = [feature_names[i] for i in top_idx]
    top_scores    = [importances[i] for i in top_idx]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top_words[::-1], top_scores[::-1], color='#e74c3c')
    ax.set_title('Top 20 Mots Importants (Random Forest)',
                 fontweight='bold')
    ax.set_xlabel('Importance')

    plt.tight_layout()
    plt.savefig('outputs/04_feature_importance.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ 04_feature_importance.png sauvegardé")