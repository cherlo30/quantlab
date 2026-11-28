# quantlab — laboratoire de trading systématique

Objectif : construire un système de trading **validé statistiquement** avant d'y
mettre un centime. L'objectif n'est pas un rendement, c'est **un ratio de Sharpe
net de coûts validé hors échantillon**. Le rendement se règle ensuite avec le levier.

## Principe directeur

> Le problème n°1 du trading quantitatif n'est pas de trouver une stratégie
> rentable en backtest. C'est de distinguer une stratégie rentable d'un backtest
> qui a l'air rentable. Tout ce projet est construit autour de cette distinction.

Trois règles non négociables, codées dans l'outillage :

1. **Pas de look-ahead.** Le signal de la barre `t` est exécuté à l'**open de `t+1`**.
   C'est imposé par le moteur (`engine.py`), pas laissé au bon vouloir de la stratégie.
2. **Pas de ML avant d'avoir battu une baseline simple.** Si une règle à trois
   paramètres ne trouve rien, un réseau de neurones ne trouvera que du bruit.
3. **Pas de capital avant DSR > 0,95.** Le Deflated Sharpe Ratio corrige le Sharpe
   par le nombre de configurations testées. Un Sharpe de 1,8 après 500 essais vaut
   un Sharpe de 0,4 réel.

## Architecture

```
src/quantlab/
├── config.py              chemins, frais, barres/an
├── data/binance.py        téléchargement incrémental Binance USDM (klines + funding)
├── backtest/
│   ├── costs.py           modèle de coûts : frais + demi-spread + impact √(participation)
│   ├── engine.py          moteur mono-actif, exécution décalée, funding, bande de rebalancement
│   └── portfolio.py       moteur multi-actifs : risque égalisé, vol du portefeuille ciblée
├── metrics/performance.py Sharpe, Sortino, PSR, DSR, Calmar, Monte Carlo du drawdown
├── features/labeling.py   triple-barrière, poids d'unicité, CUSUM (pour la phase ML)
├── strategies/
│   ├── base.py            interface + vol targeting (taille ∝ 1/σ)
│   ├── momentum.py        EMACross, Donchian, TimeSeriesMomentum, BuyHold
│   ├── meanrev.py         ZScoreReversion avec filtre de tendance
│   └── carry.py           arbitrage de funding, delta neutre
├── validation/
│   ├── walkforward.py     walk-forward mono-actif, embargo, ratio de dégradation
│   └── wf_portfolio.py    walk-forward portefeuille, un seul jeu de paramètres pour tous
├── data/panels.py         chargement de l'univers en panels alignés {ts x symbole}
└── live/
    ├── feed.py            flux websocket Binance (prix de marque + funding)
    ├── broker.py          broker papier : positions, fills, PnL latent, allers-retours
    ├── engine.py          moteur live + replay accéléré, même code de décision
    └── server.py          API JSON + websocket + tableau de bord local
```

### Le moteur (`backtest/engine.py`)

Convention temporelle stricte — le signal calculé à la clôture de `t` est exécuté
à l'open de `t+1`. Cette seule règle élimine la fuite de données la plus fréquente
(exécuter au close de la barre qui a généré le signal), qui gonfle artificiellement
les Sharpe d'un facteur 2 à 5 sur des données horaires.

**Bande de rebalancement** (`rebalance_band`, défaut 5 %) : la position ne bouge que
si l'écart au poids cible dépasse la bande. Sans elle, un signal continu rebalance
à chaque barre — mesuré ici : 62 954 trades au lieu de 3 683, pour un Sharpe inférieur.

### Le modèle de coûts (`backtest/costs.py`)

Construit **avant** tout modèle de prédiction, parce que c'est lui qui décide si un
edge survit. Volontairement pessimiste :

| composant | valeur | justification |
|---|---|---|
| frais | 4,5 bp (taker) | on suppose taker même quand on vise maker |
| demi-spread | 1,0 bp | réaliste sur BTC/ETH perp |
| impact | `0.10 × √(notionnel / volume_barre)` | forme Almgren-Chriss / Kyle |
| pessimisme | ×2 sur le slippage | marge de sécurité |

Trois presets : `FRICTIONLESS` (pour mesurer ce que les coûts mangent),
`REALISTIC` (défaut), `MAKER_ONLY` (ordres limites, utilisé pour le carry).

### La validation (`validation/walkforward.py`)

Walk-forward **ancré** : entraîner sur 2 ans, laisser un **embargo** de 168 barres
(coupe l'autocorrélation entre train et test), tester sur le trimestre suivant,
glisser. Les paramètres sont choisis **uniquement in-sample**, ce qui reproduit la
seule situation qui existe en live : on ne connaît jamais les meilleurs paramètres
du futur.

Deux garde-fous :
- **DSR** : probabilité que l'edge soit réel compte tenu du nombre d'essais.
- **Ratio de dégradation** `Sharpe_OOS / Sharpe_IS` : en dessous de 0,4, c'est du
  surapprentissage caractérisé, quel que soit le Sharpe affiché.

## Données

Binance USDM futures, endpoints publics (aucune clé API nécessaire), Parquet local,
téléchargement incrémental et idempotent.

**Univers : 21 perps USDT**, sélectionnés sur critères objectifs
(`scripts/select_universe.py`) — volume 24 h > 25 M$ et listés avant 2022, pour que
chaque marché ait traversé plusieurs régimes.

`BTC ETH ZEC SOL XRP NEAR DOGE BNB UNI XMR LINK ADA AAVE BCH AVAX LTC FIL ONE TRX DOT XLM`

Le funding moyen est le premier edge mesuré du projet, et il ne demande aucune
prédiction — seulement de la plomberie. Il est positif sur 19 des 21 marchés,
entre +5 % et +18 %/an.

**Biais de survivance** : cette sélection ne retient que les marchés vivants
aujourd'hui. Les perps délistés (LUNA, FTT…) en sont absents, ce qui flatte
mécaniquement les résultats.

**Holdout final** : les 18 derniers mois sont réservés et ne sont touchés qu'une
seule fois, à la toute fin, avant tout passage en réel.

## Tester le système : tableau de bord temps réel

Broker **papier** : aucun ordre réel, aucune clé API, écoute sur `127.0.0.1` seulement.

**Mode replay** — rejoue l'historique en accéléré, pour voir le système travailler
en quelques minutes :

```powershell
.\.venv\Scripts\python.exe scripts\run_live.py --mode replay --start 2024-06-01 --speed 150
```

**Carry en live** — le mode recommandé, et le seul edge validé :

```powershell
.\.venv\Scripts\python.exe scripts\run_live.py --engine carry --mode live --state data\live_carry.json
```

Puis ouvrir <http://127.0.0.1:8777>.

`--state` sauvegarde le portefeuille chaque minute (écriture atomique) et le reprend
au redémarrage : indispensable pour un test papier qui dure des semaines. `--fresh`
repart de zéro. `--engine directional` bascule sur la stratégie de tendance, rejetée
par le DSR mais conservée pour comparaison.

Paramètres du carry : `--top-n` (taille du panier), `--entry` (seuil de funding
annualisé à l'entrée ; 0.03, 0.05 et 0.10 ont tous été testés en backtest),
`--carry-leverage` (notionnel total / equity), `--equity`, `--symbols`, `--port`.

### Garde-fous codés dans le moteur live

Chacun vient d'un défaut observé en faisant tourner l'outil, pas d'une précaution
théorique.

| Garde-fou | Ce qu'il empêche |
|---|---|
| base max 2 % | le ticker spot renvoie un prix figé pour une paire délistée (XMR, février 2024) → base apparente de 243 % et position totalement déséquilibrée |
| volume 24 h > 5 M$ | sur un marché trop fin, l'impact facturé dépasse le funding encaissé (mesuré : 102 bp d'entrée sur ONE contre 1,8 bp de frais) |
| taille ≤ 0,5 % du volume 24 h | déplacer le prix contre soi en entrant |
| poids ≤ 1/top_n par marché | sans ce plafond, un seul carry portait 132 % de l'equity |
| marge croisée au niveau compte | le short est couvert par le spot ; le traiter en marge isolée produisait 29 liquidations fantômes sur deux ans |
| décision sous `try/except` | une exception tuait la boucle en silence : flux toujours verts, plus aucune décision prise |
| fermeture si la jambe spot disparaît | un carry dont un côté est délisté ne peut plus être tenu |

**Le replay bascule tout seul en temps réel** quand il rattrape le présent : il sert
alors de préchauffage (historique et portefeuille déjà constitués) avant de passer
sur le flux live. C'est le mode recommandé — sans cela l'interface s'arrête net à la
fin de l'historique et paraît figée.

**Transport du flux** : websocket Binance si le réseau le permet, sinon repli
automatique sur du polling REST toutes les 2 s (un seul appel `premiumIndex` donne
prix de marque et funding des 21 marchés). Beaucoup de réseaux d'entreprise et de
VPN bloquent les websockets sortants tout en laissant passer le HTTPS. Le transport
utilisé est affiché dans l'en-tête du tableau de bord.

Le tableau de bord affiche l'équity et sa courbe, le drawdown, le PnL latent et
réalisé, le levier, l'exposition nette, le funding encaissé/payé, les coûts, les
positions ouvertes marché par marché, les poids visés par le modèle, le journal
des transactions et les décisions prises à chaque barre.

**Les deux modes partagent le même code de décision.** Le replay précalcule les
poids d'un coup pour la vitesse ; `tests/test_replay_equivalence.py` vérifie que
c'est rigoureusement identique au calcul barre par barre, ce qui prouve au passage
l'absence de look-ahead :

```powershell
.\.venv\Scripts\python.exe tests\test_replay_equivalence.py
```

## Utilisation

```powershell
.\.venv\Scripts\python.exe scripts\download_data.py 1h BTCUSDT,ETHUSDT
```

```powershell
.\.venv\Scripts\python.exe scripts\run_baselines.py
```

Les rapports atterrissent dans `reports/` (`baselines.md`, `baselines.csv`).

## Critères go/no-go avant tout capital réel

| critère | seuil |
|---|---|
| Sharpe net hors échantillon | > 1,0 |
| Deflated Sharpe Ratio | > 0,95 |
| drawdown max | < 20 % |
| nombre de trades | > 300 |
| semestres profitables | ≥ 3 sur les 4 derniers |
| paper trading live | 3 mois dans l'intervalle de confiance du backtest |

Si le paper trading diverge du backtest, **c'est le backtest qui est faux** — c'est
le cas le plus fréquent, et la raison d'être du modèle de coûts pessimiste.

## Attentes réalistes

| scénario | Sharpe | rendement annuel net | drawdown attendu |
|---|---|---|---|
| échec (cas majoritaire) | < 0 | négatif | −50 % |
| correct | 0,8 | 10–20 % | −15 à −25 % |
| très bon (retail) | 1,5 | 25–45 % | −12 à −20 % |
| exceptionnel | 2,5 | 50–80 % | −10 à −15 % |

2 %/jour composé = ×148/an. Ce rendement n'existe nulle part de façon soutenue.
Viser ce chiffre force mécaniquement un levier dont la probabilité de ruine est
proche de 1.

## Risques non modélisés

Ces risques ne sont **pas** dans les chiffres des backtests et doivent être traités
en production :

- **risque de contrepartie exchange** (FTX) — ne jamais laisser tout le capital sur un seul
- **liquidation de la jambe short** du carry si le collatéral est mal dimensionné
- **décalage de base** à la sortie d'un carry
- **funding négatif prolongé** en bear market : le carry paie au lieu d'encaisser
- **panne, déconnexion, ordre non rempli** : traités par la couche exécution, pas encore écrite
- **changement de régime** : aucun backtest ne couvre un régime jamais observé

## Feuille de route

- [x] Phase 0 — infra data, moteur de backtest, modèle de coûts, métriques
- [x] Phase 1 — baselines sans ML + walk-forward + carry
- [x] Phase 2a — portefeuille multi-actifs, 21 marchés, walk-forward à paramètres partagés
- [x] Phase 3 — moteur de carry deux jambes (spot + perp), base et marge modélisées,
      tableau de bord temps réel, persistance d'état
- [ ] Phase 2b — features microstructure, triple-barrier labeling, meta-labeling LightGBM
- [ ] Phase 3 — sizing Kelly fractionnaire, couche risque, exécution testnet
- [ ] Phase 4 — portefeuille multi-stratégies décorrélées
- [ ] Phase 5 — capital réel, levier 1, montée progressive
