# Phase 2a - Portefeuille multi-actifs

Univers : **21 perps USDT** | 2019-09-08 -> 2026-11-27 | 63291 barres 1h

`BTCUSDT ETHUSDT ZECUSDT SOLUSDT XRPUSDT NEARUSDT DOGEUSDT BNBUSDT UNIUSDT XMRUSDT LINKUSDT ADAUSDT AAVEUSDT BCHUSDT AVAXUSDT LTCUSDT FILUSDT ONEUSDT TRXUSDT DOTUSDT XLMUSDT`

Vol cible par actif 20%, vol cible portefeuille 15%, poids max 25%/marche, exposition brute max 2.0x. Couts realistes.

Holdout final jamais touche : 2025-05-29 -> 2026-11-27.

## Diversification reelle de l'univers

- correlation moyenne entre marches : **0.51** (min 0.20 / max 0.80)
- nombre de paris independants equivalents : **1.9** pour 21 marches
- gain de Sharpe theorique attendu : **x1.37**

C'est le chiffre qui plafonne tout le reste : ajouter des marches fortement correles n'ajoute pas de paris independants.

## Walk-forward portefeuille (un seul jeu de parametres pour tous les marches)

| strategie | Sharpe OOS | CAGR OOS | maxDD OOS | DSR | degradation | verdict |
|---|---|---|---|---|---|---|
| donchian | 0.13 | +0.9% | -12.3% | 0.197 | -0.13 | rejete |
| tsmom | 0.65 | +8.3% | -17.7% | 0.393 | 0.35 | rejete |
| ema_cross | 0.71 | +8.5% | -11.9% | 0.756 | 0.39 | rejete |

## Apport reel du multi-actifs (Donchian, meme pipeline)

| univers | marches | Sharpe OOS | maxDD OOS | folds positifs |
|---|---|---|---|---|
| BTC seul | 1 | 0.81 | -11.0% | 9/14 |
| top 5 | 5 | 0.25 | -12.9% | 5/14 |
| 21 marches | 21 | 0.13 | -12.3% | 6/14 |

## Detail des folds (meilleure famille)

| test_start                | test_end                  | params                      |   is_sharpe |   oos_sharpe |   avg_gross |
|:--------------------------|:--------------------------|:----------------------------|------------:|-------------:|------------:|
| 2021-09-14 17:00:00+00:00 | 2021-12-14 22:00:00+00:00 | donchian(entry=336,exit=48) |   1.65454   |   -2.64187   |   0.108399  |
| 2021-12-14 23:00:00+00:00 | 2022-03-16 04:00:00+00:00 | donchian(entry=336,exit=96) |   1.33701   |   -0.0448631 |   0.0951523 |
| 2022-03-16 05:00:00+00:00 | 2022-06-15 10:00:00+00:00 | donchian(entry=336,exit=48) |   0.649141  |    3.02033   |   0.11128   |
| 2022-06-15 11:00:00+00:00 | 2022-09-14 16:00:00+00:00 | donchian(entry=96,exit=96)  |   0.556482  |   -3.25644   |   0.150391  |
| 2022-09-14 17:00:00+00:00 | 2022-12-14 22:00:00+00:00 | donchian(entry=96,exit=48)  |   0.600089  |   -1.52708   |   0.171168  |
| 2022-12-14 23:00:00+00:00 | 2023-03-16 04:00:00+00:00 | donchian(entry=168,exit=48) |   0.834007  |    1.93889   |   0.193058  |
| 2023-03-16 05:00:00+00:00 | 2023-06-15 10:00:00+00:00 | donchian(entry=168,exit=48) |   0.546702  |   -0.0379173 |   0.176282  |
| 2023-06-15 11:00:00+00:00 | 2023-09-14 16:00:00+00:00 | donchian(entry=168,exit=96) |   0.359307  |    0.0510037 |   0.222538  |
| 2023-09-14 17:00:00+00:00 | 2023-12-14 22:00:00+00:00 | donchian(entry=168,exit=48) |  -0.0369599 |    1.6508    |   0.214089  |
| 2023-12-14 23:00:00+00:00 | 2024-03-15 04:00:00+00:00 | donchian(entry=168,exit=48) |   0.46342   |    0.6357    |   0.166435  |
| 2024-03-15 05:00:00+00:00 | 2024-06-14 10:00:00+00:00 | donchian(entry=168,exit=96) |   1.24354   |   -1.11525   |   0.158583  |
| 2024-06-14 11:00:00+00:00 | 2024-09-13 16:00:00+00:00 | donchian(entry=336,exit=48) |   0.128783  |   -0.229684  |   0.114119  |
| 2024-09-13 17:00:00+00:00 | 2024-12-13 22:00:00+00:00 | donchian(entry=168,exit=96) |   0.428616  |    1.862     |   0.190144  |
| 2024-12-13 23:00:00+00:00 | 2025-03-15 04:00:00+00:00 | donchian(entry=168,exit=96) |   1.10774   |   -1.57729   |   0.122748  |

## Impact des couts (portefeuille, Donchian 168/48)

- Sharpe sans frictions : **1.06**
- Sharpe couts realistes : **0.66**
- ponction annuelle : **+5.0%**

## Contribution au PnL par marche

| marche | PnL (USD) | part |
|---|---|---|
| BCHUSDT | 1,074 | +11.5% |
| AVAXUSDT | 907 | +9.7% |
| BTCUSDT | 901 | +9.6% |
| DOGEUSDT | 830 | +8.8% |
| ETHUSDT | 716 | +7.6% |
| FILUSDT | 715 | +7.6% |
| ONEUSDT | 605 | +6.5% |
| XRPUSDT | 506 | +5.4% |
| ADAUSDT | 496 | +5.3% |
| SOLUSDT | 494 | +5.3% |
| LINKUSDT | 474 | +5.1% |
| NEARUSDT | 418 | +4.5% |
| BNBUSDT | 406 | +4.3% |
| XLMUSDT | 391 | +4.2% |
| ZECUSDT | 259 | +2.8% |
| UNIUSDT | 207 | +2.2% |
| TRXUSDT | 169 | +1.8% |
| DOTUSDT | 68 | +0.7% |
| AAVEUSDT | -22 | -0.2% |
| LTCUSDT | -26 | -0.3% |
| XMRUSDT | -210 | -2.2% |

Un PnL concentre sur un ou deux marches signifie que le portefeuille n'est pas diversifie : c'est un pari deguise.
