# TP9 — Prévision de consommation électrique

J'ai utilisé le jeu *ElectricityLoadDiagrams20112014* (UCI, 2015, [DOI 10.24432/C58C86](https://doi.org/10.24432/C58C86), CC BY 4.0), réduit ici à **321 clients et 26 304 heures** (2012–2014).

## Exercice 0 — Environnement

Python 3.10.22, PyTorch 2.14.1+cu126, Transformers 5.20.2, Chronos 2.3.2, GPU **NVIDIA L4 (23,7 Go)**. Le test Chronos-2-small sur une sinusoïde donne `(1, 24, 3)`, une **MAE de 0,017** pour une amplitude de 1, en **548 ms sur CPU**. L'erreur est faible : le modèle retrouve bien la périodicité.

## Exercice 1 — Exploration

Les consommations moyennes vont de **2,46 à 50 133 kW** (médiane : **147,5 kW**, rapport : **20 384**). Une MAE globale serait dominée par le plus gros client. La MASE compare mieux les séries d'échelles différentes.

![Consommations de trois clients](figs/clients.png)

![Semaine type](figs/semaine_type.png)

Le cycle journalier domine : je retiens **m = 24** pour la MASE et je teste aussi **168 h** pour prendre en compte la semaine. Le contraste semaine/week-end est moins net que le cycle jour/nuit en moyenne.

![Changements d'heure](figs/changement_heure.png)

À 1 h, le profil descend à **0,16–0,20** en mars et monte à **1,05–1,12** en octobre. Selon la notice UCI, ces valeurs viennent du traitement des heures locales : heure manquante au printemps, heure répétée à l'automne. Ce ne sont pas des mesures habituelles ; je les traiterais avec les dates de changement d'heure et les points voisins.

**8 clients** ont plus de 1 % de zéros, dont **6** plus de 10 %. Il peut s'agir d'arrêts ou de compteurs inactifs. Si l'entraînement est constant, le dénominateur de la MASE vaut zéro ; `eps` évite l'erreur numérique, sans régler le problème d'interprétation.

## Exercice 2 — Backtesting sans fuite

**336 h de contexte → 24 h à prévoir**, une origine par jour à minuit. Entraînement expansif, puis **28 jours de validation** et **28 jours de test**.

| Pli | Fin entraînement | Validation | Test | SHA |
|---|---|---|---|---|
| 1 | 09/03/2014 | 10/03–06/04 | 07/04–04/05 | `079a44a0eed12fb4` |
| 2 | 06/07/2014 | 07/07–03/08 | 04/08–31/08 | `7a9a691a76f9b503` |
| 3 | 02/11/2014 | 03/11–30/11 | 01/12–28/12 | `50c49821067a0891` |

Chaque pli compte **8 988 fenêtres de validation** et **8 988 de test**. **Les 27 tests anti-fuite passent.** Le SHA empêche d'évaluer des prédictions sur d'autres fenêtres.

Je calcule la normalisation sur **l'entraînement uniquement** : sinon, les niveaux futurs ou les périodes d'arrêt influencent le modèle. Ce calcul global serait impossible au moment de la prévision réelle. **RevIN n'est pas une fuite**, car il utilise le contexte déjà observé ; il ne remplace pas pour autant la normalisation par pli. Je prévoyais donc un faible effet de la fuite de normalisation, à vérifier à l'exercice 4.

Utiliser dans le contexte des jours de validation ou de test déjà passés est normal : ces données sont connues à l'origine. Un tirage aléatoire des fenêtres mélangerait passé et futur, avec des fenêtres qui se recouvrent.

## Exercice 3 — Baselines

J'évalue la **MASE de la médiane**, le **CRPS approximé par neuf pertes pinball et normalisé (WQL)**, et la couverture de l'intervalle à 80 %.

| Pli | Baseline | MASE | CRPS | Couverture 80 % |
|---|---|---:|---:|---:|
| 1 | Naïve | 3,057 | 0,2541 | 76,6 % |
| 1 | Saisonnière 24 h | **0,919** | **0,0639** | 77,8 % |
| 1 | Saisonnière 168 h | 1,101 | 0,0905 | 73,0 % |
| 2 | Naïve | 3,742 | 0,2803 | 80,6 % |
| 2 | Saisonnière 24 h | **0,992** | **0,0590** | 82,1 % |
| 2 | Saisonnière 168 h | 1,300 | 0,0784 | 79,2 % |
| 3 | Naïve | 3,419 | 0,2339 | 70,7 % |
| 3 | Saisonnière 24 h | 1,265 | 0,0891 | 75,3 % |
| 3 | Saisonnière 168 h | **1,163** | **0,0768** | 76,5 % |

La **24 h gagne sur les plis 1 et 2**, la **168 h sur le pli 3**. La première confond parfois semaine et week-end ; la seconde ne suit pas les changements récents. Répéter la dernière valeur est mauvais pour prévoir toute une journée.

La MASE de la 24 h n'est pas forcément 1 : son échelle vient de l'entraînement, ses erreurs du test. **MASE = 0,8** signifie 20 % d'erreur en moins que cette échelle. La MASE donne le même poids aux clients ; le WQL, calculé sur les volumes totaux, favorise les gros consommateurs.

La couverture varie de **70,7 à 82,1 %** : les résidus de validation ne décrivent pas parfaitement ceux du test, et leurs quantiles restent estimés sur un échantillon limité.

## Exercice 4 — Modèles entraînés

**LSTM, du CI4 au CI9 :** `Embedding` devient `Linear(1,64)` pour traiter des valeurs réelles. Le dernier état du LSTM passe dans `Linear(256,216)` et donne directement **24 × 9 quantiles**. On utilise la perte **pinball** au lieu de l'entropie croisée. Contrairement à la génération de texte, on ne prédit pas ici une valeur à réinjecter à chaque pas : on sort les 24 heures d'un coup.

Paramètres du LSTM avec RevIN : projection **128** ; LSTM **329 728** ; tête **55 512** ; RevIN **2** ; total **385 370**, comme dans le journal.

**TCN :** champ réceptif `1 + 2(3−1)(1+2+4+8+16+32+64) = 509` h, donc supérieur aux 336 h du contexte. **6 blocs** suffisent pour couvrir 168 h (253 h de champ ; 5 blocs : 125 h).

**PatchTST :** `(336−16)/8+1 = 41` tokens. L'attention traite environ **67 fois moins** de paires qu'avec 336 tokens. La tête contient **1 133 784 paramètres**, soit environ **74 %** du modèle.

Le pli 1 offre **6 040 257 fenêtres** possibles. Un modèle partagé apprend sur les 321 clients ; en revanche, l'indépendance par canal ignore les liens entre leurs consommations.

| Modèle | Pinball val. P1 | P2 | P3 | Meilleur pas P1 / P2 / P3 |
|---|---:|---:|---:|---|
| DLinear | 0,07666 | 0,09494 | 0,07893 | 2000 / 1800 / 2000 |
| LSTM | 0,09078 | 0,10968 | 0,09780 | 2000 / 2000 / 2000 |
| TCN | 0,08054 | 0,09798 | 0,08398 | 2000 / 2000 / 2000 |
| **PatchTST** | **0,07297** | **0,08891** | **0,07415** | 2000 / 1400 / 2000 |

PatchTST gagne les trois validations. En test, **PatchTST, DLinear et TCN** battent la naïve 24 h en MASE moyenne, mais pas le LSTM. La plupart des meilleurs pas sont à 2 000 : un budget plus long pourrait aider, sans certitude.

**Fuite volontaire — pli 1 :**

| DLinear | MASE test | CRPS | Pinball val. |
|---|---:|---:|---:|
| Référence | 0,816 | **0,0603** | **0,07662** |
| Scaler global | 0,817 | 0,0604 | 0,07733 |
| Fenêtres futures | **0,813** | 0,0607 | 0,07730 |

Les écarts sont minimes. RevIN réduit l'effet des changements d'échelle ; DLinear reste simple et les fenêtres de test occupent une petite partie de l'ensemble. Ma prévision d'un faible effet est confirmée, mais **une fuite reste incorrecte**, même si le score ne s'améliore pas.

## Exercice 5 — Chronos-2 zéro-shot

J'ai gardé les **mêmes fenêtres, 336 h de contexte, 24 h d'horizon, neuf quantiles et le même évaluateur**. Aucun entraînement local. C'est équitable à contexte égal, mais Chronos-2 peut normalement recevoir jusqu'à 8 192 pas : on ne teste donc pas tout son potentiel.

| Modèle | Pli | MASE | CRPS | Couverture 80 % |
|---|---:|---:|---:|---:|
| Chronos-2-small | 1 | 0,731 | 0,0516 | 76,2 % |
| Chronos-2-small | 2 | 0,798 | 0,0490 | 76,0 % |
| Chronos-2-small | 3 | 0,987 | 0,0644 | 72,2 % |
| **Chronos-2** | 1 | **0,716** | **0,0507** | 77,5 % |
| **Chronos-2** | 2 | **0,758** | **0,0460** | 78,1 % |
| **Chronos-2** | 3 | **0,878** | **0,0574** | 74,7 % |
| Chronos-2-synth | 1 | 0,802 | 0,0576 | 75,0 % |
| Chronos-2-synth | 2 | 0,841 | 0,0519 | 76,2 % |
| Chronos-2-synth | 3 | 1,011 | 0,0647 | 72,1 % |

**Attention au pré-entraînement :** la table 6 de l'[article Chronos-2](https://arxiv.org/html/2510.15821) contient **Electricity (370 séries)** aux fréquences **15 min, 1 h, 1 semaine et 1 jour**. On ne sait pas si les mêmes périodes de notre test ont été vues. Je ne considère donc pas le score de Chronos-2 comme totalement indépendant. La version **synth**, entraînée uniquement sur des données synthétiques, est moins bonne ; cela suggère un effet possible, sans le prouver.

Pour **1 000 fenêtres**, Chronos-2-small prend **3,58 s sur CPU** contre **0,725 s sur GPU L4** ; Chronos-2 prend **1,229 s sur L4**. Il faut garder en tête que les autres modèles ont été entraînés sur H100.

## Exercice 6 — Prévisions probabilistes

**Calibration :** TCN est le plus proche des 80 % (**79,5 %**). Chronos-2 (**76,7 %, largeur 0,170**) et PatchTST (**77,4 %, largeur 0,201**) ont des intervalles plus serrés, mais trop confiants. À couverture assez proche, **Chronos-2 est plus étroit** que PatchTST. La moyenne peut cacher de mauvaises couvertures sur certains clients ou horaires.

**Croisements de quantiles :** DLinear **9,08 %**, PatchTST **4,24 %**, LSTM **2,71 %**, TCN **0,87 %**, Chronos-2 **0,14 %** (small **0,11 %**, synth **0,13 %**). Les modèles entraînés prédisent les quantiles séparément ; ils peuvent s'inverser. Le tri remet les valeurs dans l'ordre et **n'augmente pas la somme des pertes pinball** pour des niveaux croissants.

Pour une prévision ponctuelle, la distribution est concentrée en `ŷ`. L'intégrale du CRPS entre les fonctions de répartition prédite et observée vaut **`|y − ŷ|`**, soit l'erreur absolue. On peut donc comparer prévisions ponctuelles et probabilistes avec le CRPS.

![Prévisions du 15 décembre 2014 — client MT_297](figs/prevision_2014-12-15_MT_297.png)

Les baselines ont une **largeur constante selon l'heure** pour un client, car elles réutilisent les mêmes quantiles de résidus. Les modèles produisent un intervalle différent pour chaque heure. La figure montre un exemple, pas une preuve de calibration générale.

## Bilan final

**Protocole :** 3 plis chronologiques ; contexte **336 h**, horizon **24 h** ; normalisation sur l'entraînement ; **2 000 pas, batch 256**, pour chaque modèle appris ; sélection sur validation ; 9 quantiles et fenêtres de test identiques. Entraînement sur **H100 NVL**, Chronos sur **L4**.

### Précision moyenne des trois plis

| Modèle | MASE ± σ | Gain vs 24 h | CRPS ± σ | Couv. 80 % | Largeur 80 % | Croisements |
|---|---|---:|---|---:|---:|---:|
| **Chronos-2** | **0,784 ± 0,069** | **+25,4 %** | **0,0514 ± 0,0047** | 76,7 % | 0,170 | 0,14 % |
| Chronos-2-small | 0,839 ± 0,108 | +20,7 % | 0,0550 ± 0,0067 | 74,8 % | 0,174 | 0,11 % |
| PatchTST | 0,881 ± 0,087 | +16,3 % | 0,0580 ± 0,0061 | 77,4 % | 0,201 | 4,24 % |
| Chronos-2-synth | 0,885 ± 0,090 | +16,0 % | 0,0581 ± 0,0052 | 74,4 % | 0,193 | 0,13 % |
| DLinear | 0,921 ± 0,100 | +12,6 % | 0,0633 ± 0,0068 | 77,2 % | 0,290 | 9,08 % |
| TCN | 0,960 ± 0,098 | +8,9 % | 0,0640 ± 0,0060 | 79,5 % | 0,253 | 0,87 % |
| LSTM | 1,062 ± 0,089 | −1,1 % | 0,0697 ± 0,0045 | 76,2 % | 0,258 | 2,71 % |
| Saisonnière 24 h | 1,059 ± 0,149 | 0,0 % | 0,0707 ± 0,0132 | 78,4 % | 0,233 | 0 % |
| Saisonnière 168 h | 1,188 ± 0,083 | −14,3 % | 0,0819 ± 0,0061 | 76,3 % | 0,304 | 0 % |
| Naïve | 3,406 ± 0,280 | −226,7 % | 0,2561 ± 0,0190 | 76,0 % | 0,925 | 0 % |

### Coût

| Modèle | Paramètres | Entraînement total | Inférence / 1 000 fenêtres | Matériel |
|---|---:|---:|---:|---|
| Chronos-2 | 119 477 664 | 0 s local | 1,2294 s | L4 |
| Chronos-2-small | 27 934 624 | 0 s local | 0,7250 s | L4 |
| Chronos-2-small CPU (pli 1) | 27 934 624 | 0 s local | 3,5848 s | CPU |
| Chronos-2-synth | 118 985 888 | 0 s local | 1,2411 s | L4 |
| PatchTST | 1 538 650 | 39 s | 0,0031 s | H100 NVL |
| DLinear | 145 586 | 15 s | 0,0003 s | H100 NVL |
| TCN | 175 002 | 46 s | 0,0070 s | H100 NVL |
| LSTM | 385 370 | 76 s | 0,0063 s | H100 NVL |
| Saisonnière 24 h | 0 | 0 s | 0,0031 s | CPU |
| Saisonnière 168 h | 0 | 0 s | 0,0030 s | CPU |
| Naïve | 0 | 0 s | 0,0112 s | CPU |

![Coût mesuré / CRPS](figs/cout_crps.png)

Face au **CRPS 0,0707** de la naïve 24 h : Chronos-2 atteint **0,0514** (−27,3 %), PatchTST **0,0580** (−18,0 %), DLinear **0,0633** (−10,5 %) et TCN **0,0640** (−9,5 %). Chronos n'a pas d'entraînement local, mais son inférence coûte plus cher. Les temps restent indicatifs : **GPU différents et mesures en lot**. Les petits écarts de CRPS, comme Chronos-2 face à PatchTST, sont proches des variations entre plis ; la supériorité sur la naïve simple est plus nette.

### Choix pour 300 000 clients et limites

Je choisirais **PatchTST**, avec la **naïve 24 h en secours** et DLinear si le coût devient prioritaire. Réentraînement régulier sur les données récentes, validation chronologique, puis recalibrage des intervalles. En production, je suivrais **MASE, CRPS, couverture par client et par heure, largeur, dérive, zéros et latence**.

Je ne retiendrais Chronos-2 qu'après un test sur des clients **absents du pré-entraînement**. Si la licence interdisait un usage commercial, je l'écarterais.

Les résultats sur les baselines et les tests anti-fuite sont convaincants. Le classement précis des meilleurs modèles reste à confirmer : **3 plis, une seule graine, peu de réglages, matériels différents et contamination possible**. Les bonus n'ont pas été faits.

**Références :** [ElectricityLoadDiagrams20112014 — UCI](https://doi.org/10.24432/C58C86) ; [Ansari et al., *Chronos-2* (2025), table 6](https://arxiv.org/html/2510.15821).
