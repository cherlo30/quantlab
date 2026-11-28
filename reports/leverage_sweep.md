# Jusqu'ou pousser le carry ?

Replay 2021-01-01 -> aujourd'hui, capital 10,000 $, seuil d'entree 3 %, selection par seuil seul, interet d'emprunt 8%/an facture sur la part a credit.

| configuration | levier | concentration max | CAGR | annee mediane | pire annee | maxDD | Calmar | interets payes | liquidations |
|---|---|---|---|---|---|---|---|---|---|
| prudent (actuel) | 1x | 17% | +12.30% | +3.01% | -0.13% | -1.46% | 8.4 | 202 $ | 0 |
| capital deploye | 1x | 33% | +11.58% | +1.41% | -3.38% | -7.05% | 1.6 | 2,792 $ | 0 |
| levier 2x | 2x | 33% | +16.28% | -0.68% | -6.55% | -11.28% | 1.4 | 7,137 $ | 0 |
| levier 3x | 3x | 33% | +16.28% | -0.68% | -6.55% | -11.28% | 1.4 | 7,137 $ | 0 |
| levier 4x | 4x | 33% | +16.28% | -0.68% | -6.55% | -11.28% | 1.4 | 7,137 $ | 0 |
| levier 3x concentre | 3x | 50% | +16.88% | -6.54% | -14.63% | -25.32% | 0.7 | 18,137 $ | 0 |

**Calmar = rendement / pire chute.** C'est le bon critere ici : il dit combien de rendement on achete par unite de douleur. Le maximiser, c'est choisir le levier le mieux paye, pas le plus gros.

Meilleur Calmar : **prudent (actuel)** (+12.30%/an pour -1.46% de chute max).

## Ce que le tableau ne dit pas

- Le levier multiplie aussi le **risque de contrepartie** : si la plateforme fait faillite, on perd le capital ET la dette reste.
- Les interets d'emprunt sont supposes constants. Ils grimpent justement quand tout le monde veut emprunter, c'est-a-dire quand le funding est eleve.
- Une annee comme 2021 ne se reproduira pas sur commande.
