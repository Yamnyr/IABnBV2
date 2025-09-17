## Estimateur de Prix Airbnb
### Description

Cette application web interactive permet de :

- Estimer le prix optimal d’un logement Airbnb en fonction de ses caractéristiques et de sa localisation.

- Explorer les données Airbnb pour comprendre la distribution des prix et l’influence des différentes variables.

Le modèle utilise XGBoost et des transformations log pour améliorer la prédiction des prix.


⚠️ Remarque : Le fichier listings.csv contenant les données Airbnb n’est pas inclus dans le dépôt et doit être ajouté manuellement dans le dossier du projet.


### Installer les dépendances
```bash
pip install -r requirements.txt
```
### Lancer le modèle
```bash
python main.py
```

### Lancer l’application
```bash
streamlit run .\streamlit_app.py
```
