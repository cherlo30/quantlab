# Que peut-on attendre, concretement ?

Base de mesure : replay du carry sur **2021-01-01 -> 2026-11-27** (5.9 ans), capital 10,000 $, base et frais reels inclus.

- rendement annualise mesure : **+12.43%**
- volatilite : 5.7% | Sharpe 2.09 | pire chute : **-1.06%**
- expose au marche 100% du temps (le reste en cash)

## Fourchette de resultats par horizon

Toutes les fenetres glissantes de l'historique, pas une moyenne.

| horizon | pire cas | mauvais (10%) | median | bon (90%) | meilleur cas | perte possible |
|---|---|---|---|---|---|---|
| **1 jour** | -45 $ (-0.45%) | -5 $ (-0.05%) | **+1 $ (+0.01%)** | +8 $ (+0.08%) | +1,270 $ (+12.70%) | 38% du temps |
| **7 jours** | -33 $ (-0.33%) | -6 $ (-0.06%) | **+5 $ (+0.05%)** | +49 $ (+0.49%) | +1,315 $ (+13.15%) | 30% du temps |
| **1 mois** | -39 $ (-0.39%) | -14 $ (-0.14%) | **+20 $ (+0.20%)** | +250 $ (+2.50%) | +1,566 $ (+15.66%) | 28% du temps |
| **1 an** | -71 $ (-0.71%) | +35 $ (+0.35%) | **+388 $ (+3.88%)** | +1,835 $ (+18.35%) | +5,341 $ (+53.41%) | 6% du temps |

## Annee par annee

| annee | rendement | gain sur 10 000 $ |
|---|---|---|
| 2021 | +53.28% | +5,328 $ |
| 2022 | -0.49% | -49 $ |
| 2023 | +6.63% | +663 $ |
| 2024 | +18.66% | +1,866 $ |
| 2025 | +2.18% | +218 $ |
| 2026 | +1.34% | +134 $ |

Annee **mediane : +4.40%**, a comparer au CAGR de +12.43%. L'ecart entre les deux mesure a quel point le resultat depend d'une poignee de bonnes periodes.


## Comment lire ce tableau

- **median** : la moitie des periodes font mieux, la moitie font moins bien.
- **mauvais (10%)** : une periode sur dix fait pire que cela.
- **perte possible** : la proportion de periodes qui finissent dans le rouge.

Sur un jour, le resultat est quasiment du bruit : le funding ne tombe que trois fois, et la base bouge davantage que lui. Il faut plusieurs semaines pour que le funding domine le bruit. C'est la raison d'etre de la colonne "perte possible" : elle montre a partir de quel horizon la strategie devient fiable.

## Ce que ces chiffres ne contiennent pas

- le risque de faillite de la plateforme (FTX) : non diversifiable, absent de tout backtest
- un regime de funding durablement negatif plus severe que ceux observes
- une panne technique prolongee du bot
- les impots
