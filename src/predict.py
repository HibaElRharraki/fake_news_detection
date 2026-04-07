# ============================================================
# predict.py — Prédiction sur nouveaux articles
# ============================================================

from src.preprocessing import clean_text

def predict_article(text, nb_model, rf_model, tfidf):
    """Prédit si un article est FAKE ou REAL"""

    cleaned    = clean_text(text)
    vectorized = tfidf.transform([cleaned])

    nb_result  = nb_model.predict(vectorized)[0]
    rf_result  = rf_model.predict(vectorized)[0]
    rf_proba   = rf_model.predict_proba(vectorized)[0]
    nb_proba   = nb_model.predict_proba(vectorized)[0]

    print("\n📰 Article :")
    print(f"   '{text[:100]}...'" if len(text) > 100 else f"   '{text}'")
    print(f"🔵 Naive Bayes   → {'🔴 FAKE NEWS' if nb_result==1 else '🟢 REAL NEWS'}  ({max(nb_proba)*100:.1f}%)")
    print(f"🌲 Random Forest → {'🔴 FAKE NEWS' if rf_result==1 else '🟢 REAL NEWS'}  ({max(rf_proba)*100:.1f}%)")
    print(f"   Confiance : REAL {rf_proba[0]*100:.1f}%  |  FAKE {rf_proba[1]*100:.1f}%")
    print("-"*55)

    return {
        'nb_result':  nb_result,
        'rf_result':  rf_result,
        'rf_proba':   rf_proba,
        'nb_proba':   nb_proba
    }

def demo_live(nb_model, rf_model, tfidf, df):
    """Démonstration live — 3 types de tests"""

    print("\n" + "="*55)
    print("🎯 DÉMONSTRATION LIVE")
    print("="*55)

    # ── TEST 1 : Articles réels du dataset ──────────────────
    print("\n📂 TEST 1 — Articles réels du dataset")
    print("-"*55)
    predict_article(df[df['label']==0]['text'].iloc[0],
                    nb_model, rf_model, tfidf)
    predict_article(df[df['label']==1]['text'].iloc[0],
                    nb_model, rf_model, tfidf)

    # ── TEST 2 : Articles préparés ──────────────────────────
    print("\n📝 TEST 2 — Articles préparés")
    print("-"*55)
    articles = [
        "Breaking: Secret documents reveal massive government conspiracy to control citizens minds!",
        "Reuters - The Federal Reserve held interest rates steady on Wednesday, citing continued progress on inflation.",
        "SHOCKING: Celebrity caught doing something unbelievable! You won't believe what happened next!!!",
        "Washington - President signed new legislation aimed at reducing carbon emissions by 2030, officials said.",
        "URGENT: Scientists discover that 5G towers are spreading dangerous chemicals in the air, share this now!"
    ]
    for article in articles:
        predict_article(article, nb_model, rf_model, tfidf)

    # ── TEST 3 : Interactif ─────────────────────────────────
    print("\n✍️  TEST 3 — Entrez votre propre article")
    print("-"*55)
    while True:
        user_input = input("\n📝 Entrez un article (ou 'quit' pour terminer) :\n> ")
        if user_input.lower() == 'quit':
            print("\n🎓 Merci pour votre attention !")
            break
        if len(user_input.strip()) < 10:
            print("⚠️  Article trop court, essayez encore.")
            continue
        predict_article(user_input, nb_model, rf_model, tfidf)