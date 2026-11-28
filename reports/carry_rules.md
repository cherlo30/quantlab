# Classement 12 mois ou seuil seul ?

Periode de developpement 2021-01-01 -> 2025-05-29, holdout intact.
Panier de 6 marches max, levier 1.0x, base et marge modelisees.

| regle | seuil | CAGR | Sharpe | maxDD | trades | exposition | frais | liquidations |
|---|---|---|---|---|---|---|---|---|
| classement 12 m | 3% | +11.98% | 0.60 | -2.56% | 173 | 91% | 1021 | 0 |
| seuil seul | 3% | +14.10% | 0.64 | -2.01% | 233 | 99% | 1782 | 0 |
| classement 12 m | 5% | +12.01% | 0.60 | -2.63% | 148 | 91% | 901 | 0 |
| seuil seul | 5% | +14.16% | 0.63 | -2.31% | 210 | 99% | 1643 | 0 |
| classement 12 m | 10% | +11.57% | 0.58 | -2.02% | 82 | 82% | 493 | 0 |
| seuil seul | 10% | +14.12% | 0.63 | -2.48% | 155 | 93% | 1203 | 0 |

**Meilleur Sharpe : seuil seul au seuil 3%** (Sharpe 0.64, CAGR +14.10%, maxDD -2.01%).

Attention a ne pas sur-interpreter : 6 configurations testees, c'est peu, mais ce sont 6 essais de plus a declarer. Un ecart de Sharpe inferieur a ~0.3 entre deux regles n'est pas exploitable.
