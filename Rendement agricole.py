import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Génération de données fictives (Simulant un historique agricole)
data = {
    'temperature_moy': np.random.uniform(15, 30, 100), 
    'pluviometrie': np.random.uniform(200, 800, 100),  
    'azote_npk': np.random.uniform(50, 150, 100),     
    'indice_ndvi': np.random.uniform(0.3, 0.9, 100),   
    'rendement': [] 
}

# Création d'une cible (Yield) avec un peu de bruit pour le réalisme
for i in range(100):
    y = (data['temperature_moy'][i] * 0.2) + (data['pluviometrie'][i] * 0.05) + \
        (data['azote_npk'][i] * 0.1) + (data['indice_ndvi'][i] * 10) + np.random.normal(0, 2)
    data['rendement'].append(y)

df = pd.DataFrame(data)

# 2. Préparation des données
X = df.drop('rendement', axis=1)
y = df['rendement']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Entraînement du modèle (Random Forest est idéal pour les données tabulaires)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Évaluation
predictions = model.predict(X_test)
print(f"Erreur Moyenne (MAE): {mean_absolute_error(y_test, predictions):.2f} tonnes")
print(f"Score R² (Précision): {r2_score(y_test, predictions):.2f}")