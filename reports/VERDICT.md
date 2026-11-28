# Verdict Phase 1 — ce que les données disent, pas ce qu'on voudrait

Marché : BTCUSDT 1h, 63 290 barres, 2019-09-08 → 2026-11-27 (7,2 ans).
Période de développement : 2019-09 → 2025-05. **Holdout 2025-05 → 2026-11 jamais touché.**
Coûts réalistes partout : taker 4,5 bp + demi-spread 1 bp + impact √(participation), ×2 de pessimisme.

---

## 1. Référence à battre

| | CAGR | Sharpe | maxDD |
|---|---|---|---|
| buy & hold BTC | +50,0 % | **0,95** | −77,2 % |

Le CAGR de +50 % est séduisant et sans intérêt : il s'accompagne d'un drawdown de −77 %.
Le seul chiffre qui compte est le Sharpe de 0,95. Toute stratégie directionnelle doit
le battre, sinon autant acheter et dormir.

## 2. Stratégies directionnelles — les quatre sont rejetées

Walk-forward ancré, 2 ans d'entraînement, embargo 168 h, test trimestriel, paramètres
choisis **uniquement in-sample**.

| stratégie | Sharpe OOS | CAGR OOS | maxDD OOS | DSR | dégradation IS→OOS | verdict |
|---|---|---|---|---|---|---|
| donchian | 0,66 | +11,2 % | −17,4 % | 0,309 | **0,61** | rejetée |
| tsmom | 0,56 | +7,0 % | −16,1 % | 0,382 | 0,26 | rejetée |
| ema_cross | 0,48 | +6,4 % | −22,4 % | 0,504 | 0,31 | rejetée |
| zscore_rev | **−3,04** | −19,4 % | −53,9 % | 0,000 | 0,00 | rejetée |

**Lecture honnête, point par point :**

- **Aucune ne bat le buy & hold en Sharpe.** 0,66 contre 0,95. Le suivi de tendance sur
  un actif unique en horaire ne paie pas sur cette période.
- **Aucune n'atteint DSR > 0,95.** Avec 42 configurations testées par fold, un Sharpe
  out-of-sample de 0,66 reste dans ce que la sélection produit par hasard. Ce n'est pas
  une preuve que l'edge est nul — c'est une preuve que **cet échantillon ne permet pas
  de le distinguer du bruit**. Nuance importante : le suivi de tendance est l'anomalie
  la mieux documentée de la littérature ; le problème ici est la puissance statistique
  d'un seul actif, pas l'existence de l'effet.
- **Donchian est la seule avec une dégradation saine** (0,61 — le Sharpe OOS vaut 61 %
  du Sharpe IS). Les trois autres sont sous 0,4 : surapprentissage caractérisé, les
  paramètres gagnants du passé ne survivent pas.
- **Le mean reversion ne perd pas un peu, il perd systématiquement** (Sharpe −3,04).
  C'est une information utile : sur BTC 1h, fader les extensions est un transfert de
  richesse vers les suiveurs de tendance. Famille abandonnée.
- **L'instabilité des folds est le vrai enseignement.** ema_cross aligne des trimestres
  à +3,50, −2,16, −1,93, +1,21 de Sharpe avec les *mêmes* paramètres. Un backtest qui
  tombe sur la bonne fenêtre affiche un Sharpe de 3. Il ne vaut rien.

## 3. Impact des coûts — mesuré, pas supposé

EMACross 48/336 sur la période de dev :

| | Sharpe |
|---|---|
| sans frictions | **1,04** |
| coûts réalistes | **0,87** |

Ponction annuelle des coûts : **3,2 %/an**. Et la bande de non-rebalancement fait passer
le nombre de trades de **62 954 à 3 683** avec un Sharpe *supérieur* (0,77 → 0,82).

Autrement dit : **16 % du Sharpe disparaît en frais**, et sans la bande de rebalancement
c'eût été bien davantage. C'est exactement là que meurent les stratégies retail — pas
dans le modèle, dans l'exécution.

## 4. Arbitrage de funding — le seul edge qui passe

Long spot / short perp, exposition au prix neutralisée, coûts payés sur les deux jambes.

| seuil d'entrée | CAGR | Sharpe | maxDD | exposition | trades/7 ans |
|---|---|---|---|---|---|
| 0 % | +11,3 % | 8,51 | −2,6 % | 91 % | 65 |
| 3 % | +11,7 % | 9,03 | −3,0 % | 88 % | 51 |
| 5 % | +11,9 % | 9,35 | −3,3 % | 82 % | 39 |
| **10 %** | +11,8 % | **10,53** | **−1,6 %** | 68 % | 26 |

**+11,8 %/an avec un drawdown maximal de −1,6 %, sans aucune prédiction.** Et le contrôle
de cohérence passe : le funding moyen mesuré sur BTC est de +11,4 %/an, le backtest rend
+11,8 % — les deux chiffres se recoupent, donc le résultat n'est pas un artefact de code.

### Mais ce Sharpe de 10 est faux, et il faut le dire

Un Sharpe de 10 n'existe pas dans la vraie vie. Il est gonflé parce que le modèle
**omet quatre risques réels** :

1. **Risque de base à l'entrée et à la sortie.** Le modèle suppose les deux jambes
   exécutées au même prix. En réalité le spread spot/perp bouge, et c'est la principale
   source de variance de cette stratégie. Impact : divise le Sharpe par 2 à 3.
2. **Risque de liquidation de la jambe short.** Un rallye violent liquide le short si le
   collatéral est mal dimensionné, et on se retrouve long spot nu.
3. **Risque de contrepartie exchange.** FTX. Ce risque est binaire, non diversifiable
   dans le temps, et absent de tout backtest par construction.
4. **Funding négatif prolongé.** En bear market la stratégie paie. Sur SOL et BNB, le
   funding moyen mesuré est de +0,3 % et +0,0 %/an : l'edge **n'existe simplement pas**
   sur ces marchés.

Estimation honnête en conditions réelles : **Sharpe 2–4, rendement 8–14 %/an, drawdown
−3 à −8 %.** Ce qui reste le meilleur ratio rendement/risque du projet, et de loin.

| symbole | funding moyen annualisé | carry viable ? |
|---|---|---|
| XRPUSDT | +14,3 % | oui |
| ETHUSDT | +13,5 % | oui |
| BTCUSDT | +11,4 % | oui |
| SOLUSDT | +0,3 % | non |
| BNBUSDT | +0,0 % | non |

## 5. Conclusion opérationnelle

**Ce qui marche :** le carry de funding. 8–14 %/an attendu en réel, delta-neutre, trois
marchés viables (BTC, ETH, XRP) donc diversifiable. Avec un levier 2× sur la jambe — que
ce faible drawdown autorise, contrairement aux stratégies directionnelles — on vise
**18–25 %/an**. C'est le socle.

**Ce qui ne marche pas tel quel :** le trading directionnel sur un actif unique. Le
signal existe peut-être (Donchian, dégradation 0,61) mais l'échantillon est trop
faible pour le prouver.

**Trois pistes qui découlent directement de ces mesures, par ordre de rendement attendu :**

1. **Passer le directionnel en multi-actifs.** 20 à 40 marchés au lieu d'un seul
   multiplie les observations indépendantes par ~5 à 8 (les cryptos sont corrélées,
   donc pas par 30). C'est le levier n°1 sur la puissance statistique, et c'est
   précisément ainsi que les CTA obtiennent un Sharpe de 0,8–1,0 là où chaque marché
   pris isolément plafonne à 0,3. Les cinq symboles sont déjà téléchargés.
2. **Meta-labeling sur Donchian.** C'est la seule stratégie à dégradation saine, donc
   la seule base légitime pour du ML : le modèle ne devine pas la direction, il décide
   seulement s'il faut prendre le signal et à quelle taille. Gain typique : +30 à 50 %
   de Sharpe. L'outillage (triple-barrière, poids d'unicité, CUSUM) est écrit.
3. **Industrialiser le carry.** C'est le seul edge validé : exécution testnet, gestion
   de collatéral, kill-switch. C'est ce qui produit du rendement pendant que le reste
   est en recherche.

**Ce qu'il ne faut pas faire :** entraîner un réseau de neurones sur les bougies BTC.
Les mesures ci-dessus montrent qu'une famille de stratégies à 2 paramètres produit déjà
des Sharpe de fold allant de −2,16 à +3,50 avec les mêmes réglages. Un modèle à
100 000 paramètres sur ce rapport signal/bruit mémorisera le bruit, et le DSR le
rejettera — après des semaines de travail.
