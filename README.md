# Portefeuille d'actions et risque de marché

Ce projet construit et mesure un portefeuille de dix grandes valeurs du CAC 40 (Air Liquide, LVMH, TotalEnergies, Sanofi, BNP Paribas, Schneider, Airbus, L'Oréal, Vinci, Capgemini) sur près de onze ans de cours quotidiens, de janvier 2016 à novembre 2026. Il couvre les deux métiers voisins de la gestion d'actifs et du contrôle des risques : construire un portefeuille diversifié, puis mesurer et tester sa perte potentielle comme le fait une banque.

**Outils** : Python (pandas, numpy, matplotlib), yfinance.

## Diversification

Un titre pris seul fluctue en moyenne de 26,8 % par an, mais un portefeuille équipondéré des dix ne fluctue que de 18,7 %, parce que les titres ne bougent pas ensemble : leur corrélation moyenne est de 0,43. Sanofi est de loin le titre le moins lié aux autres (corrélation moyenne de 0,27), suivi de TotalEnergies, qui dépend surtout du pétrole. À l'inverse, BNP Paribas, Vinci et Airbus réagissent ensemble au cycle économique, avec des corrélations deux à deux d'environ 0,6.

![Corrélations](sorties/1_correlations.png)

## Frontière efficiente

Parmi 20 000 portefeuilles tirés au hasard, ceux du bord supérieur gauche offrent le meilleur rendement pour un risque donné. Le portefeuille de variance minimale, calculé par la formule de Markowitz, ramène la volatilité à 15,9 % en concentrant les poids sur Air Liquide, Sanofi et L'Oréal, et sa perte maximale tombe à 29 % contre 41 % pour le portefeuille équipondéré.

![Frontière efficiente](sorties/2_frontiere.png)
![Performance](sorties/4_performance.png)

## Value at Risk et backtest

À 99 % sur un jour, le portefeuille équipondéré risque de perdre 3,59 % d'après les rendements passés, alors que la loi normale ne prévoit que 2,70 %. L'écart vient des queues épaisses : les krachs, comme celui de mars 2020, sont bien plus fréquents que ne le dit la courbe en cloche. La perte moyenne au-delà de la VaR (Expected Shortfall, la mesure retenue par Bâle depuis la réforme FRTB) atteint 5,17 %.

Pour le backtest, la VaR est recalculée chaque jour sur l'année précédente puis comparée à la perte du lendemain. On attendait 25 dépassements sur 2 542 jours, et l'on en observe 38. Le test de Kupiec rejette le modèle (statistique de 5,46 pour un seuil de 3,84), parce qu'une fenêtre d'un an réagit trop lentement quand la volatilité change de régime. Une banque passerait alors à une VaR pondérée par la volatilité récente ou à une VaR de stress.

![Backtest](sorties/3_backtest_var.png)

## Limites

Les rendements passés ne prédisent pas les rendements futurs, si bien que la frontière ci-dessus n'est optimale qu'a posteriori. Les cours ne comprennent pas les frais de transaction, et l'indice CAC 40 de comparaison n'inclut pas les dividendes.

## Reproduire

```
pip install -r requirements.txt
python analyse.py
```
