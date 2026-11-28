# Carry de funding sur l'univers complet

Periode de developpement : 2019-09-08 -> 2025-05-29 | seuil d'entree 10% annualise

## Carry marche par marche

| marche | funding moyen | CAGR | Sharpe | maxDD | exposition |
|---|---|---|---|---|---|
| ETHUSDT | +16.3%/an | +14.8% | 9.51 | -2.0% | 66% |
| XRPUSDT | +17.7%/an | +14.4% | 5.55 | -3.9% | 67% |
| LTCUSDT | +18.4%/an | +12.8% | 4.67 | -5.5% | 70% |
| BTCUSDT | +13.3%/an | +11.8% | 10.53 | -1.6% | 68% |
| LINKUSDT | +16.9%/an | +11.6% | 4.04 | -4.0% | 70% |
| ADAUSDT | +16.0%/an | +10.9% | 3.05 | -6.9% | 63% |
| BCHUSDT | +7.1%/an | +9.0% | 3.76 | -5.0% | 47% |
| UNIUSDT | +16.5%/an | +8.7% | 2.68 | -6.9% | 66% |
| DOTUSDT | +10.8%/an | +7.5% | 3.17 | -8.9% | 39% |
| AAVEUSDT | +17.3%/an | +6.8% | 1.76 | -10.1% | 58% |
| DOGEUSDT | +14.7%/an | +6.4% | 1.63 | -15.4% | 53% |
| FILUSDT | +8.0%/an | +6.3% | 2.01 | -8.9% | 60% |
| XLMUSDT | +17.6%/an | +5.6% | 1.00 | -31.0% | 60% |
| ZECUSDT | +15.5%/an | +5.4% | 0.96 | -13.4% | 75% |
| AVAXUSDT | +8.6%/an | +4.4% | 1.50 | -8.5% | 43% |
| SOLUSDT | +0.3%/an | +4.1% | 1.14 | -18.2% | 45% |
| NEARUSDT | +12.4%/an | +4.0% | 1.03 | -10.5% | 50% |
| BNBUSDT | -1.0%/an | +3.9% | 1.49 | -6.3% | 28% |
| TRXUSDT | +5.3%/an | +1.4% | 0.37 | -22.1% | 44% |
| ONEUSDT | +8.1%/an | +1.2% | 0.29 | -18.1% | 50% |
| XMRUSDT | +11.5%/an | -4.2% | -0.60 | -27.9% | 57% |

## Panier equipondere (18 marches viables)

- CAGR **+8.2%** | Sharpe **6.31** | maxDD **-5.4%**
- correlation moyenne des rendements de carry : **0.22**
- paris independants equivalents : **3.8** pour 18 marches

## Panier top-N, selection glissante trimestrielle

Classement sur le carry realise des 12 mois precedents uniquement, reselection chaque trimestre. Aucune information future n'entre dans le choix.

| taille du panier | CAGR | Sharpe | maxDD |
|---|---|---|---|
| top 4 | +11.8% | 9.02 | -2.5% |
| top 6 | +12.0% | 9.48 | -2.2% |
| top 8 | +12.1% | 9.34 | -2.8% |
| top 12 | +10.5% | 8.12 | -4.2% |

Dernier panier selectionne (top 12) : XRPUSDT, BTCUSDT, LTCUSDT, DOGEUSDT, ETHUSDT, SOLUSDT, FILUSDT, LINKUSDT, ADAUSDT, ONEUSDT, UNIUSDT, AVAXUSDT

Rappel : ces Sharpe sont surevalues parce que le modele ignore le risque de base a l'entree/sortie, la liquidation de la jambe short et le risque de contrepartie exchange. Diviser par 2 a 3 pour une estimation reelle.
