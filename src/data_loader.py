# ============================================================
# data_loader.py — Chargement du dataset
# ============================================================

import pandas as pd

def load_data(fake_path="data/Fake.csv", true_path="data/True.csv"):
    """Charge et fusionne les deux fichiers CSV"""
    
    print("⏳ Chargement des données...")
    
    df_fake = pd.read_csv(fake_path)
    df_true = pd.read_csv(true_path)
    
    # Créer les labels
    df_fake['label'] = 1   # FAKE
    df_true['label'] = 0   # REAL
    
    # Fusionner et mélanger
    df = pd.concat([df_fake, df_true], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"✅ Dataset chargé : {len(df)} articles")
    print(f"   FAKE : {df['label'].sum()}")
    print(f"   REAL : {(df['label']==0).sum()}")
    print(f"   Valeurs manquantes : {df.isnull().sum().sum()}")
    
    return df