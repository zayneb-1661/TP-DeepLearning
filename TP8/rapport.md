# TP8 — Recommandation de films

## Exercice 0 — Environnement

PyTorch 2.14.1, NumPy 2.2.6, FAISS 1.14.3, GPU NVIDIA L4. Le test FAISS donne 100 % de correspondance avec PyTorch sur 1 000 requêtes (12,5 ms).

## Exercice 1 — Données MovieLens

**1.** Je trouve 6 040 utilisateurs, 3 706 films et 1 000 209 interactions (densité : 4,47 %). La médiane est de 96 interactions par utilisateur, avec un minimum de 20 et un maximum de 2 314. Les 20 % de films les plus vus concentrent 65,2 % des interactions : la popularité sera donc une baseline solide.

**2.** 53,2 % des interactions consécutives ont le même horodatage. Pour 42,1 % des utilisateurs, les deux derniers films sont ex aequo. Le départage par identifiant rend le découpage reproductible, mais introduit un ordre artificiel pour SASRec.

**3.** Avec les notes ≥ 4, il reste 575 281 interactions et la densité tombe à 2,70 %. La concentration des films populaires monte à 72,8 %. Un positif représente alors un film apprécié plutôt que simplement noté. Je conserve toutes les notes pour la suite.

## Exercice 2 — Popularité

**1.** Recall@10 = 3,53 %, NDCG@10 = 1,73 %, Recall@20 = 6,36 %, NDCG@20 = 2,44 %.

**2.** Avec 100 négatifs, HR@10 atteint 43,63 %. Le classement est plus facile que sur tout le catalogue : cette métrique surestime les performances.

**3.** Sans filtrage, Recall@10 chute à 1,64 %, car les films déjà vus prennent des places.

**4.** Un modèle constant obtient 0 % avec les ex aequo pessimistes et 100 % avec les optimistes. La popularité peut aussi produire des scores identiques.

**5.** Popularité moyenne : 0,4163 ; couverture : 5,34 %. Le ΔGAP est positif pour les groupes niche (2,8355), divers (1,6637) et blockbuster (1,0338). Le biais touche surtout les utilisateurs de niche.

## Exercice 3 — Two-Tower

**1. Test de la perte.** Les cinq valeurs sont 0,0492 (vecteurs identiques), 6,9315 (indépendants), 6,2383 (tous égaux), 0 (doublon masqué) et 0,0492 (logQ uniforme). Les scores aléatoires expliquent la perte supérieure à log(512) pour les vecteurs indépendants. Une correction logQ constante ne change rien.

**2. Résultats des quatre runs**

| Modèle | R@10 | NDCG@10 | HR@10 s100 | Pop. | Couv. | ΔGAP N / D / B | Ép. | Min |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Popularité | 3,53 % | 1,73 % | 43,63 % | .4163 | 5,34 % | 2.836 / 1.664 / 1.034 | — | — |
| sm | 4,34 % | 2,04 % | 52,05 % | .0493 | 99,57 % | -.879 / -.739 / -.465 | 5 | .51 |
| sm-logq | 7,90 % | 3,94 % | 70,08 % | .1948 | 56,26 % | .134 / .255 / .273 | 16 | .33 |
| sm-logq-feat | 8,23 % | 4,09 % | 69,44 % | .1927 | 58,20 % | .141 / .240 / .252 | 20 | .71 |
| sm-logq-t05 | 7,75 % | 3,75 % | 66,56 % | .1814 | 66,03 % | .047 / .166 / .196 | 18 | .38 |

![Validation Two-Tower](images/fig_ex3_ndcg.png)

**3.** logQ fait passer Recall@10 de 4,34 % à 7,90 %, mais augmente aussi la popularité moyenne de 0,0493 à 0,1948. La correction compense le suréchantillonnage des films populaires parmi les négatifs in-batch.

**4.** Avec les features, R@20_tail passe de 5,33 % à 5,70 %, et Recall@10 de 7,90 % à 8,23 %. Le gain est léger, mais intéressant pour les films peu vus et le cold-start.

**5.** FAISS retrouve exactement les listes PyTorch. Latence : 836,3 ms pour 6 040 requêtes en lot et 0,418 ms par requête seule. Il faut récupérer 2 323 voisins pour filtrer jusqu'à 2 313 films déjà vus. Cette sur-sélection serait coûteuse sur 10 millions d'articles.

**Bonus.** Avec IVF, je choisirais nprobe=16 : 98,35 % de rappel de l'index en 2,6 µs par requête dans ce test.

## Exercice 4 — Comparaison des pertes

**1. Moyenne ± écart-type sur trois graines**

| Perte | Recall@10 (%) | NDCG@10 (%) | Pop. |
|---|---:|---:|---:|
| BCE | 6,62 ± 0,35 | 3,17 ± 0,17 | .2227 |
| BPR | 6,30 ± 0,08 | 3,12 ± 0,06 | .1697 |
| Softmax | 4,37 ± 0,20 | 2,06 ± 0,02 | .0480 |
| Softmax + logQ | **8,10 ± 0,17** | **3,96 ± 0,02** | .1949 |

Softmax + logQ est devant. Les écarts entre pertes dépassent généralement les variations entre graines, sauf BCE et BPR qui restent proches.

**2.** BCE et BPR utilisent un négatif par positif. Softmax en utilise jusqu'à 1 023 par batch, hors doublons. Le nombre et la distribution des négatifs comptent autant que la perte choisie.

**3.** Avec BPR, les paires faciles passent de 32,3 % à 68,3 %. Les négatifs uniformes deviennent moins utiles, comme dans la séance 7. Des négatifs plus difficiles pourraient améliorer l'apprentissage.

![Paires faciles BPR](images/fig_ex4_bpr_easy_frac.png)

**4.** Avec HR@10_s100, le classement reste logQ (69,87 %), BCE (66,54 %), BPR (65,18 %), Softmax (52,57 %). Les scores sont néanmoins gonflés par l'échantillonnage, comme le signalent Krichene et Rendle (2020).

## Exercice 5 — SASRec

**1.** SASRec atteint Recall@10 = 32,58 % et NDCG@10 = 18,87 %, contre 8,23 % et 4,09 % pour le meilleur Two-Tower. Sa popularité moyenne est de 0,1297 et sa couverture de 69 %. Il est plus précis, tout en couvrant davantage le catalogue.

![Validation SASRec](images/fig_ex5_sasrec_ndcg.png)

**2.** En mélangeant les séquences, Recall@10 tombe de 32,58 % à 7,24 %. L'ordre joue donc un rôle majeur, même si les nombreux horodatages identiques limitent cette conclusion.

**3.** Les pertes de première époque sont proches : 7,6635 sans masque et 7,6632 avec padmask. Pourtant, le diagnostic détecte des NaN en évaluation sur CPU et GPU, mais pas en entraînement. Avec le padding à gauche et le masque causal, les premières positions ne voient aucune clé valide.

Le Recall@10 de padmask est de 0,91 % (NDCG@10 : 0,45 %), contre 32,58 % (NDCG@10 : 18,87 %) pour SASRec. Ce run ne dure aussi qu'une époque. Sans la protection finale de rank_of_target, les NaN donneraient un rang artificiel de -1, donc un Recall parfait et un NDCG infini.

**4.** FAISS retrouve les mêmes listes pour 100 % des utilisateurs : Recall@10 = 32,58 %. Le produit scalaire non normalisé convient puisque SASRec calcule directement ses scores ainsi.

## Rapport final

### 1. Tableau général — Leave-last-out

| Modèle | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10 s100 | Pop. | Couv. | ΔGAP N / D / B | Min |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Popularité | 0,0353 | 0,0173 | 0,0636 | 0,0244 | 0,4363 | 0,4163 | 0,0534 | 2,836 / 1,664 / 1,034 | — |
| Softmax | 0,0434 | 0,0204 | 0,0808 | 0,0297 | 0,5205 | 0,0493 | 0,9957 | -0,879 / -0,739 / -0,465 | 0,51 |
| Softmax + logQ | 0,0790 | 0,0394 | 0,1387 | 0,0544 | 0,7008 | 0,1948 | 0,5626 | 0,134 / 0,255 / 0,273 | 0,33 |
| logQ + features | 0,0823 | 0,0409 | 0,1386 | 0,0551 | 0,6944 | 0,1927 | 0,5820 | 0,141 / 0,240 / 0,252 | 0,71 |
| logQ, τ=0,05 | 0,0775 | 0,0375 | 0,1358 | 0,0521 | 0,6656 | 0,1814 | 0,6603 | 0,047 / 0,166 / 0,196 | 0,38 |
| BCE | 0,0695 | 0,0334 | 0,1174 | 0,0453 | 0,6753 | 0,2222 | 0,4895 | 0,452 / 0,425 / 0,385 | 0,70 |
| BPR | 0,0632 | 0,0307 | 0,1132 | 0,0432 | 0,6543 | 0,1696 | 0,5861 | -0,054 / 0,079 / 0,160 | 0,61 |
| **SASRec** | **0,3258** | **0,1887** | **0,4293** | **0,2148** | **0,8275** | 0,1297 | 0,6900 | -0,196 / -0,166 / -0,175 | 1,21 |
| SASRec shuffled | 0,0724 | 0,0364 | 0,1240 | 0,0492 | 0,6844 | 0,1910 | 0,6989 | 0,016 / 0,231 / 0,296 | 1,12 |
| SASRec padmask | 0,0091 | 0,0045 | 0,0157 | 0,0062 | 0,0974 | 0,1660 | 0,0545 | 1,105 / 0,077 / -0,517 | 0,01 |

### 2. Biais de popularité

La popularité amplifie le biais pour les trois groupes, surtout les utilisateurs de niche (ΔGAP = 2,8355). BCE et Softmax + logQ donnent aussi des ΔGAP positifs pour tous les groupes. La softmax sans correction favorise au contraire fortement les films moins populaires (ΔGAP négatifs et couverture de 99,57 %).

SASRec est le meilleur en NDCG@10 et réduit nettement le biais face à la popularité : ΔGAP = -0,1957 / -0,1659 / -0,1752 et couverture de 69 %. Ce n'est toutefois pas le moins biaisé au sens des ΔGAP les plus proches de zéro : BPR est plus équilibré sur ce critère.

### 3. Coupure temporelle globale

J'obtiens **523 utilisateurs en validation** et **1 180 en test**, dont **171 sans historique d'entraînement (14,5 %)**.

| Modèle | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10 s100 | Pop. | Couv. | ΔGAP N / D / B |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Popularité | 0,0568 | **0,0309** | 0,0949 | **0,0405** | 0,4805 | 0,3400 | 0,0399 | 8,916 / 1,708 / 1,059 |
| Two-Tower + logQ | 0,0398 | 0,0193 | 0,0746 | 0,0280 | 0,4559 | 0,1431 | 0,6082 | 0,626 / 0,289 / 0,291 |
| SASRec | **0,0610** | 0,0297 | **0,1008** | 0,0398 | **0,5720** | 0,1007 | 0,4692 | 1,771 / -0,241 / -0,197 |

En leave-last-out, SASRec domine largement. Avec la coupure globale, il garde le meilleur Recall@10, mais la popularité obtient le meilleur NDCG@10 et dépasse le Two-Tower. Cette coupure représente mieux un déploiement : on entraîne sur le passé et on prédit le futur.

Pour un utilisateur sans historique, le Two-Tower par identifiants n'a pas d'embedding utilisateur réellement appris ; SASRec n'a pas de séquence exploitable. Il faut alors une solution de repli, par exemple la popularité ou des caractéristiques de contenu.

### 4. Métriques échantillonnées

Le classement n'est pas toujours conservé : sur le catalogue complet, sm-logq-feat dépasse sm-logq (8,23 % contre 7,90 % en Recall@10), mais passe derrière avec 100 négatifs (69,44 % contre 70,08 % en HR@10_s100). Je privilégie donc le classement complet.

### 5. Architecture pour 10 millions d'articles

Je choisirais deux étages : un **Two-Tower** entraîné avec **softmax in-batch + correction logQ**, complété par des négatifs difficiles, pour récupérer quelques centaines de candidats via un index **FAISS approximatif** ; puis **SASRec** pour reclasser ces candidats selon l'historique récent, avec une perte de classement et des négatifs difficiles. Les films déjà vus seraient retirés.

Pour l'évaluation hors ligne, je garderais une **coupure temporelle globale** et un classement sur le catalogue complet, avec un suivi séparé du cold-start. En plus de Recall et NDCG, je mesurerais la couverture, le ΔGAP par groupe, la diversité et la **latence P95**. Les 50 ms devront être vérifiées sur le vrai catalogue.
