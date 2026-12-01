# Projet FD – Interface de fouille de données (Streamlit)

Import, analyse, prétraitement, classification / régression, comparaison, prédiction et export.
Aucun jeu de données n'est inclus : vous importez le vôtre dans l'interface.

## 1. Installation et lancement

Python **3.11 ou plus récent** est recommandé (testé avec 3.11 et 3.13).

```bash
cd projet-fd-   # ou le dossier du projet (ex. "Projet FD")
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre sur http://localhost:8501. Lancez la commande depuis le dossier du projet.
Thème clair / sombre : menu ⋮ → Settings.

Tests automatisés :

```bash
python -m unittest discover -s tests -v
```

## 2. Parcours

| Étape | Ce qu'on y fait |
|---|---|
| 1. Import | CSV, TSV, TXT, DATA, Excel, ODS, JSON, ARFF, Parquet, Feather, SQLite, XML, Stata, SAS, et versions compressées. Encodage, séparateur, décimale et en-tête détectés (modifiables). |
| 2. Analyse | Type de chaque variable, statistiques, valeurs manquantes, distributions, corrélations. |
| 3. Prétraitement | Mode automatique ou manuel (colonne + opération), journal, annulation, réinitialisation. |
| 4. Modélisation | Cible, variables, découpage, courbes de k (K-NN), exécution d'un algorithme à la fois. |
| 5. Résultats | Accuracy, Precision, Recall, F1, AUC, matrice de confusion, ROC, validation croisée, temps, détails. |
| 6. Comparaison | Tableau, barres, ROC superposées, meilleur algorithme (algorithmes déjà exécutés uniquement). |
| 7. Prédiction | Nouvelle observation saisie avec les valeurs d'origine. |
| 8. Export | Données et résultats en CSV, rapport PDF, modèle `.pkl`. |

## 3. Architecture

```
projet-fd-/
├── app.py                  point d'entrée : navigation et barre latérale
├── requirements.txt
├── .streamlit/config.toml  thème clair / sombre, taille maximale des fichiers (2 Go)
├── modules/                logique métier (calculs, sans interface)
│   ├── data_loader.py      lecture multi-formats
│   ├── data_analysis.py    détection des types, statistiques
│   ├── preprocessing.py    opérations, plan automatique, rejeu
│   ├── training.py         X / y, découpage, pipeline, validation croisée
│   ├── elbow.py            choix de k (Elbow + courbe d'erreur)
│   ├── evaluation.py       métriques, ROC, matrice de confusion
│   ├── comparison.py       tableau et graphiques comparatifs
│   ├── prediction.py       nouvelle observation
│   ├── export.py           CSV, PDF, PKL
│   └── algorithms/
│       ├── base.py         interface commune
│       ├── params.py       description des paramètres
│       ├── knn.py  naive_bayes.py  c45.py  cart.py  regression.py
│       └── multiple_regression.py  mlp.py
├── pages/                  une page Streamlit par module
├── tests/                  tests unitaires et d'intégration (unittest)
└── utils/
    ├── state.py            session_state
    └── ui.py               composants d'affichage
```

Principe : `pages/` affiche, `modules/` calcule, `utils/state.py` garde l'état entre les pages.

### Flux des données

1. `data_loader` produit le tableau **brut** (`raw`).
2. Chaque opération de prétraitement est une **étape** `{op, column, params}`. La page affiche le
   tableau obtenu (`data`) et le journal.
3. Au lancement d'un algorithme, `training` repart des données brutes (lignes supprimées retirées),
   découpe en apprentissage / test, puis construit un pipeline :
   `étapes rejouées → types nettoyés → imputation / encodage → modèle`.
4. Les résultats sont stockés avec la « signature » de l'expérience (données, cible, variables,
   découpage). Si elle change, les anciens résultats sont effacés : on ne compare que le comparable.

## 4. Choix méthodologiques (utiles pour la soutenance)

- **Pas de fuite de données** : moyennes, min / max, modalités, etc. sont recalculés sur
  l'apprentissage seul, dans chaque pli de validation croisée. Exception : les suppressions de
  lignes (doublons, valeurs aberrantes, conditions) sont décidées sur le jeu complet.
- **Cible** : seules la conversion de type, le nettoyage et la discrétisation lui sont appliqués ;
  les lignes sans cible sont ignorées.
- **Prétraitement automatique** :

| Type détecté | Traitement |
|---|---|
| Vide, constante, identifiant, texte libre, trop de manquants | colonne supprimée |
| Numérique | imputation par le mode (≤ 10 valeurs), la médiane (asymétrie > 1) ou la moyenne ; normalisation |
| Mixte | ≥ 70 % de nombres : conversion (le texte devient manquant) ; sinon nominale |
| Nominale | nettoyage, mode, puis Label (2 modalités), ordinal (échelle connue), One-Hot (≤ 15) ou fréquence |
| Date | année, mois, jour, jour de semaine |

- **K-NN** : k est choisi en validation croisée sur l'apprentissage. La courbe d'Elbow montre
  l'erreur de validation et son coude (point le plus éloigné de la droite début → minimum). La courbe
  d'erreur compare apprentissage et validation. Le coude est suggéré s'il est à moins d'une erreur
  standard du minimum, sinon c'est le minimum. L'utilisateur peut choisir un autre k.
- **Naive Bayes** (pas de k) : en automatique, multinomial si toutes les valeurs sont des entiers
  positifs avec au moins 20 % de zéros (comptages / données creuses), gaussien si elles sont numériques,
  catégoriel / mixte avec Laplace sinon. Un paramètre de lissage de variance (`var_smoothing`) est aussi disponible.
- **C4.5** : écrit à la main (scikit-learn ne le fournit pas) : ratio de gain parmi les attributs au
  gain au moins moyen, divisions multiples, seuils continus avec correction MDL, valeurs manquantes
  pondérées, élagage pessimiste.
- **CART** : scikit-learn (Gini ou entropie ; erreur quadratique en régression).
- **Régression** : logistique si la cible est une classe, linéaire si elle est numérique.
- **Régression linéaire multiple** : OLS (avec erreurs standard, statistiques *t* et *p*-valeurs), Ridge (L2) et Lasso (L1) avec calcul du R² et du R² ajusté.
- **Réseau de neurones (MLP)** : perceptron multi-couches (classification et régression) avec architectures configurables, activations (ReLU, Tanh, Sigmoïde), optimiseurs (Adam, SGD, L-BFGS), régularisation L2, arrêt anticipé (early stopping), courbe d'apprentissage et normalisation automatique de la cible en régression.
- **Métriques** : classe positive en binaire ; moyenne pondérée et ROC one-vs-rest en multi-classes.

## 5. Ajouter un algorithme

Créer un fichier dans `modules/algorithms/`. Il apparaît automatiquement dans l'interface.

```python
from sklearn.ensemble import RandomForestClassifier

from modules.algorithms.base import CLASSIFICATION, Algorithm, encoder
from modules.algorithms.params import Param


class RandomForest(Algorithm):
    key, name, order, tasks = "forest", "Forêt aléatoire", 6, (CLASSIFICATION,)

    def params(self, task):
        return [Param("n_estimators", "Nombre d'arbres", "int", 100, 10, 500)]

    def build(self, params, task, seed):
        return [("encode", encoder(scale=False)),
                ("model", RandomForestClassifier(n_estimators=params["n_estimators"], random_state=seed))]
```

L'interface couvre la classification et la régression ; un algorithme non supervisé (K-Means)
demandera un type de tâche supplémentaire.

## 6. Limites

- Données **tabulaires** uniquement (pas d'images, d'audio ou de PDF).
- La taille dépend de la mémoire de la machine. Par défaut, l'apprentissage utilise au plus 50 000
  lignes (réglable ; 0 = toutes) et les courbes de k au plus 10 000.
- Un fichier sans en-tête composé uniquement de texte peut être mal détecté : régler
  « Première ligne = noms des colonnes » sur « Non ».
- Les fichiers ARFF creux (sparse) ne sont pas pris en charge.
- Un modèle `.pkl` se recharge avec `joblib.load` depuis le dossier du projet.
