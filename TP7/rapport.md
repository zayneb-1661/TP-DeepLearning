# TP7 — Représentations contrastives

**CSC8607 — Deep Learning**  
**Compte rendu des exercices 0 à 5**

## Objectif et protocole

Dans ce TP, j'ai cherché à comprendre ce qu'un réseau peut apprendre d'images sans disposer de leurs étiquettes. J'ai commencé par pré-entraîner un ResNet18 avec SimCLR sur CIFAR-10, puis j'ai évalué ses représentations gelées. Ensuite, j'ai étudié l'influence de la température, des augmentations et du batch. Enfin, sur CUB-200-2011, j'ai comparé deux fonctions de perte pour retrouver des oiseaux de la même espèce, y compris parmi des espèces absentes de l'entraînement.

Les tableaux reprennent mes fichiers `results_simclr.csv`, `results_sup.csv`, `results_eval.csv` et `results_cub.csv`, ainsi que les journaux Slurm. Les courbes reconstruites à partir des journaux sont signalées ; les six images du projector proviennent de mes captures TensorBoard.

## Exercice 0 — Mise en place

Le job `57791` s'est exécuté sur `arcadia-slurm-node-2`. J'ai réutilisé l'environnement Conda `deeplearning_tp6`, sans réinstaller PyTorch.

| Élément | Valeur observée |
|---|---|
| Python | 3.10.22 |
| PyTorch | 2.14.1+cu126 |
| Torchvision | 0.29.1+cu126 |
| TensorBoard | 2.21.0 |
| CUDA | 12.6 |
| GPU réellement alloué | NVIDIA H100 NVL entier, 93,09 GiB |
| CPU alloués | 4 |
| BF16 | disponible |
| CIFAR-10 et CUB-200 | disponibles dans `/tmp/zfathalli/tp7/` |
| Checkpoints de référence | accessibles dans `/mnt/hdd/homes/jromero/tp7/checkpoints` |
| Poids ImageNet ResNet18 | téléchargés, 11 689 512 paramètres |

La mémoire affichée et le nom du GPU indiquent un H100 entier pour ce job, pas une tranche MIG. Les autres expériences ont été soumises au compte `csc_8607` ; je n'assimile pas le matériel de chaque job à celui du job 57791 sans son propre journal.

## Exercice 1 — Pré-entraîner SimCLR sans étiquettes

### Principe et vérification de NT-Xent

Pour chaque image, je génère deux vues augmentées. Les deux vues d'une même image forment une paire positive ; les vues des autres images servent de négatifs. L'encodeur produit une représentation $h$ de 512 dimensions, puis la tête de projection produit $z$ de 128 dimensions. La perte est calculée sur les projections normalisées :

$$
\ell_i=-\log\left(\frac{\exp(s_{i,j(i)}/\tau)}{\sum_{k\ne i}\exp(s_{i,k}/\tau)}\right),
\qquad s_{i,k}=\frac{z_i^\top z_k}{\lVert z_i\rVert\lVert z_k\rVert}.
$$

Le test de `losses.py` vérifie trois cas. Avec des vues identiques, la perte doit être inférieure à celle obtenue avec des vues indépendantes. Si toutes les projections sont confondues, tous les candidats se ressemblent et la perte vaut $\log(2N-1)$ : la fonction ne récompense donc pas l'effondrement des représentations. Le script `test_ex1.py` contient ces assertions ; je ne dispose pas dans les journaux transmis de ses trois sorties numériques exactes.

Pour le batch du run principal, $N=512$ images donnent $2N=1024$ vues :

- matrice des logits : $1024\times1024$ ;
- candidats après exclusion de soi : $1023$ par ancre, dont **un positif** et **1022 négatifs** ;
- stockage FP32 de cette seule matrice : $1024^2\times4=4\,194\,304$ octets, soit **4 Mio**.

La perte initiale observée est **6,8996**, proche de $\log(1023)\approx6,9305$. C'est cohérent avec des représentations initialement peu discriminantes. Le pic mémoire de **2,64 Go** comprend beaucoup plus que la matrice des logits : activations de ResNet18 pour le passage arrière, gradients, paramètres, état de l'optimiseur et espaces de travail CUDA.

Si j'oublie de masquer la diagonale, chaque image devient son propre candidat négatif. Pour des vecteurs normalisés, sa similarité avec elle-même vaut exactement $s_{ii}=1$. Cette similarité maximale occupe inutilement une place dans la normalisation softmax et perturbe les gradients utiles aux véritables paires. C'est pour cette raison qu'on exclut $k=i$.

Avec dix classes équilibrées, la probabilité qu'un exemple négatif tiré sans utiliser les étiquettes appartienne en réalité à la même classe est d'environ **10 %**. À $N=512$, cela représente environ **102 vues parmi les 1022 négatifs**. Ce sont des *faux négatifs* : SimCLR peut repousser des images sémantiquement proches, ce qui limite l'apprentissage.

### Entraînement sur 30 époques

Mon job `57792` a traité 50 000 images d'entraînement, batch 512, température $\tau=0,2$, avec SGD et un taux d'apprentissage maximal de 0,6. La précision mixte BF16 a servi au réseau ; la perte NT-Xent a été calculée en FP32.

| Mesure | Valeur |
|---|---:|
| Perte initiale | 6,8996 |
| Perte finale | 3,0812 |
| k-NN interne après 30 époques | 77,85 % |
| Alignement | 0,2964 |
| Uniformité | −3,7679 |
| Temps total | 9,8 min |
| Dernière époque | 19,8 s |
| Pic mémoire GPU | 2,64 Go |

![Évolution de la perte SimCLR, journal ex1](images/fig01_simclr_perte.png)

![Évolution de la précision k-NN, journal ex1](images/fig02_simclr_knn.png)

La perte baisse fortement puis plus lentement. La précision k-NN passe de **62,29 % à l'époque 5** à **77,85 % à l'époque 30**. Elle progresse encore de 1,19 point entre les époques 25 et 30, donc je n'interprète pas les 30 époques comme une convergence complète. Les courbes sont ici reconstruites à partir des valeurs de mes journaux ; les événements originaux existent aussi dans `runs/simclr_e30/`.

## Exercice 2 — Évaluer les représentations

J'ai gelé les encodeurs et comparé une classification par voisins cosinus ($k=20$) à une sonde linéaire. L'entraînement supervisé fournit une autre référence.

### Comparaison avec toutes les étiquettes

| Encodeur / checkpoint | k-NN sur $h$ | Sonde sur $h$ |
|---|---:|---:|
| ResNet18 aléatoire | 39,10 % | 42,58 % |
| Référence SimCLR, ép. 10 | 66,90 % | 73,18 % |
| Référence SimCLR, ép. 25 | 70,34 % | 75,92 % |
| **Mon SimCLR, ép. 30** | **77,80 %** | **80,44 %** |
| Référence SimCLR, ép. 50 | 72,64 % | 77,00 % |
| Référence SimCLR, ép. 100 | 71,43 % | 77,48 % |
| Référence SimCLR, ép. 200 | 75,05 % | 79,59 % |
| Référence SimCLR, ép. 500 | 87,59 % | 88,88 % |
| Supervisé, ép. 30 | 92,91 % | 92,82 % |

La propre tête du modèle supervisé atteint **92,85 %** au test, d'après `results_sup.csv`. La différence mineure avec la sonde réentraînée n'est pas problématique. Le k-NN enregistré à la fin de mon entraînement SimCLR (77,85 %) diffère légèrement du k-NN d'évaluation du même checkpoint (77,80 %) ; je conserve les valeurs de leurs protocoles respectifs.

![k-NN et sonde linéaire selon le budget d'entraînement](images/fig03_checkpoints.png)

Les six checkpoints de référence correspondent à **un même entraînement de 500 époques**, pas à six entraînements indépendants. La progression n'est pas monotone au k-NN (72,64 % à 50 époques, puis 71,43 % à 100), mais la tendance globale s'améliore jusqu'à 500. Le calendrier du taux d'apprentissage est important : un checkpoint pris au début d'un entraînement long n'a pas le même taux d'apprentissage qu'un run planifié pour s'achever à 30 époques.

Mon entraînement complet de 30 époques dépasse le checkpoint de référence à 25 époques : **+7,46 points** en k-NN et **+4,52 points** en sonde. Ce n'est pas une contradiction : mon run dispose de son propre calendrier d'apprentissage et termine son annealing, alors que la référence n'est qu'un instantané d'une trajectoire beaucoup plus longue.

### Espace $h$ et espace $z$

| Checkpoint / labels | Sonde sur $h$ (512 dimensions) | Sonde sur $z$ (128 dimensions) |
|---|---:|---:|
| Mon SimCLR, 100 % | 80,44 % | 76,01 % |
| Mon SimCLR, 10 % | 77,16 % | 74,51 % |
| Mon SimCLR, 1 % | 67,33 % | 65,73 % |
| Référence 500, 10 % | 87,32 % | 86,41 % |
| Référence 500, 1 % | 80,72 % | 79,60 % |

Je retrouve le constat central de SimCLR : **$h$ est généralement plus utile que $z$ pour une classification linéaire**. La tête de projection est optimisée pour la perte contrastive et peut écarter des informations qui restent utiles à d'autres tâches. Je distingue cette sonde linéaire des résultats k-NN : avec 1 % d'étiquettes, mon k-NN sur $z$ atteint 69,19 %, un peu au-dessus de celui sur $h$ (67,83 %).

### Quantité d'étiquettes et comparaison des budgets

| Encodeur / entraînement | Étiquettes pour l'évaluation | k-NN | Sonde |
|---|---:|---:|---:|
| Aléatoire, $h$ | 100 % | 39,10 % | 42,58 % |
| Aléatoire, $h$ | 10 % | 32,47 % | 37,67 % |
| Aléatoire, $h$ | 1 % | 24,83 % | 26,45 % |
| Mon SimCLR, $h$ | 100 % | 77,80 % | 80,44 % |
| Mon SimCLR, $h$ | 10 % | 73,59 % | 77,16 % |
| Mon SimCLR, $h$ | 1 % | 67,83 % | 67,33 % |
| Référence 500, $h$ | 100 % | 87,59 % | 88,88 % |
| Référence 500, $h$ | 10 % | 85,75 % | 87,32 % |
| Référence 500, $h$ | 1 % | 80,88 % | 80,72 % |
| Supervisé, 100 % des étiquettes à l'entraînement | 100 % | 92,91 % | 92,82 % |
| Supervisé, 10 % des étiquettes à l'entraînement | 10 % | 65,70 % | 66,21 % |

À 10 % des étiquettes, mon SimCLR (sonde 77,16 %) dépasse de **10,95 points** le supervisé entraîné directement sur 10 % des données (66,21 %). La référence SimCLR de 500 époques obtient 87,32 %. Ce gain est particulièrement intéressant quand les images non annotées sont nombreuses et les annotations rares. Il faut cependant compter le coût du pré-entraînement et préciser que SimCLR a vu les images sans étiquettes.

J'identifie trois définitions possibles d'un budget égal : **nombre d'époques**, **nombre d'images passées dans le réseau**, et **temps GPU**. Pour mes deux entraînements de 30 époques, les chiffres ne donnent pas la même conclusion :

| Budget | SimCLR 30 ép. | Supervisé 30 ép. |
|---|---:|---:|
| Époques | 30 | 30 |
| Images/vues passées dans le réseau, ordre de grandeur | 3 000 000 vues (2 × 50 000 × 30) | 1 500 000 images (50 000 × 30) |
| Temps rapporté | 9,8 min | 3,8 min |

À nombre d'époques identique, SimCLR utilise environ deux fois plus de vues et **2,58 fois plus de temps mesuré**. Pour un budget réellement égal, il faudrait contrôler également le matériel, le débit et les lectures d'images. Le modèle aléatoire obtient plus de 10 % car un ResNet non entraîné conserve certaines structures visuelles (textures, couleurs et formes) ; ses embeddings ne sont pas un tirage aléatoire de classes.

## Exercice 3 — Température, augmentations et batch

### Six expériences de 10 époques

| Configuration | k-NN | Perte finale | Alignement ↓ | Uniformité |
|---|---:|---:|---:|---:|
| Complète, $\tau=0,2$ | **70,37 %** | 2,6950 | 0,3588 | −3,7010 |
| Complète, $\tau=0,05$ | 66,92 % | 0,6952 | 0,3804 | −3,4578 |
| Complète, $\tau=0,5$ | 66,92 % | 4,6806 | 0,2777 | −3,2851 |
| Complète, $\tau=1$ | 61,86 % | 5,4332 | 0,2431 | −2,8000 |
| Sans distorsion de couleur | 45,97 % | 2,0172 | 0,1585 | −3,8421 |
| Sans recadrage | 42,93 % | 1,6043 | 0,0204 | −3,9248 |

![Ablations SimCLR](images/fig04_ablations.png)

La température contrôle la concentration du softmax : quand $\tau$ diminue, les négatifs les plus similaires prennent davantage de poids dans le gradient. Cela peut être utile pour apprendre à discriminer les détails, mais augmente aussi le rôle des faux négatifs. Quand $\tau$ augmente, les similarités se ressemblent davantage et la discrimination peut être moins marquée. Ici, **$\tau=0,2$ donne le meilleur k-NN**, malgré une perte plus grande que $\tau=0,05$. Je ne compare donc pas directement les pertes numériques obtenues avec deux températures : l'échelle des logits change.

Supprimer la couleur coûte **24,40 points** de k-NN ; supprimer le recadrage, **27,44 points**. Sans variations de couleurs, le modèle peut utiliser des teintes ou statistiques de couleur comme raccourci pour reconnaître les vues plutôt que des caractéristiques plus stables. Sans recadrage, il peut reconnaître la disposition globale ou l'arrière-plan, et les paires deviennent trop faciles. L'alignement très bas de `abl-nocrop` (0,0204) n'est donc pas forcément le signe d'une meilleure représentation.

Ces conclusions portent sur **10 époques et une graine**. Pour les généraliser à 500 époques, il faudrait reproduire les configurations sur la même durée et avec d'autres graines. Une extrapolation très grossière à partir de 2,0 à 3,6 min par run de 10 époques donnerait de l'ordre de 100 à 180 min par configuration, mais ce n'est pas une mesure et les coûts ne sont pas nécessairement linéaires.

### Batch réel ou accumulation de gradients ?

| Configuration | Batch physique | Accumulation | k-NN | Temps dernière époque | Pic GPU |
|---|---:|---:|---:|---:|---:|
| `abl-ref` | 256 | 1 | **70,37 %** | 22,3 s | 1,42 Go |
| `abl-b64` | 64 | 1 | 70,17 % | 14,6 s | 0,82 Go |
| `abl-b64-acc4` | 64 | 4 | 69,67 % | 21,5 s | 0,87 Go |

Avec un vrai batch 256, chaque vue dispose de 510 négatifs dans NT-Xent ; avec un micro-batch 64, elle n'en voit que 126. L'accumulation agrège les gradients sur quatre micro-batchs mais **ne crée pas les interactions négatives entre les micro-batchs**. Le batch effectif de 256 ne suffit donc pas à reproduire la même perte contrastive.

L'accumulation ramène le pic mémoire à 0,87 Go, mais augmente le temps de la dernière époque par rapport à `abl-b64`. Les runs sans distorsion de couleur ou sans recadrage ont une dernière époque à 11,0 s et 14,0 s, contre 22,3 s pour la référence. Cela suggère que les augmentations côté CPU/DataLoader peuvent constituer une part importante du coût, comme dans l'étude de performance du TP6 ; cette mesure ne suffit pas à isoler précisément le goulot CPU/GPU.

## Exercice 4 — Recherche d'images CUB-200-2011

### Méthodes et protocole

J'utilise un ResNet18 initialisé avec les poids ImageNet. La recherche d'images compare des embeddings normalisés et considère une requête réussie si **au moins un des $k$ plus proches voisins** appartient à la même espèce ; la requête elle-même est exclue.

La séparation utilisée est la suivante : **80 espèces pour l'entraînement** (4 672 images), **20 autres espèces pour sélectionner la meilleure époque** (1 192 images), puis **100 espèces jamais vues pour le test** (5 924 images). Le modèle de base ImageNet utilise les 512 dimensions avant projection ; les modèles adaptés utilisent une projection de 128 dimensions.

Dans la *batch-hard triplet loss*, je sélectionne pour chaque ancre le positif le plus éloigné et le négatif le plus proche :

$$
L_{\mathrm{triplet}}=\frac{1}{B}\sum_i\max\big(0, d(a_i,p_i^{\mathrm{dur}})-d(a_i,n_i^{\mathrm{dur}})+m\big),\quad m=0,2.
$$

Si les classes sont parfaitement séparées avec une distance interclasse supérieure à la distance intraclasse d'au moins $m$, cette perte vaut **zéro** : aucune ancre ne viole la marge. Le test CPU vérifie cette propriété et l'existence de gradients finis. Pour ArcFace, les logits de la vraie classe deviennent $s\cos(\theta_y+m)$ (avec $s=30$ et $m=0,3$ par défaut), ce qui pousse à une séparation angulaire. Les valeurs des deux pertes ne sont pas directement comparables car elles ne représentent pas la même quantité.

### Résultats sur espèces inédites

| Configuration | Graine | R@1 | R@2 | R@4 | R@8 | Époque choisie |
|---|---:|---:|---:|---:|---:|---:|
| ImageNet, sans adaptation | 0 | 47,84 % | 60,58 % | 73,23 % | 83,83 % | — |
| Triplet, LR $10^{-4}$ | 0 | 47,20 % | 60,04 % | 71,62 % | 81,48 % | 13 |
| ArcFace, LR $10^{-4}$ | 0 | 48,67 % | 61,78 % | 73,35 % | 82,80 % | 5 |
| Triplet, LR $10^{-4}$ | 1 | 47,69 % | 60,50 % | 72,11 % | 82,49 % | 6 |
| ArcFace, LR $10^{-4}$ | 1 | 47,75 % | 59,64 % | 71,69 % | 82,01 % | 4 |
| ArcFace, marge 0,5 | 0 | 48,85 % | 61,23 % | 72,42 % | 82,07 % | 5 |
| Triplet, LR $3\cdot10^{-5}$ | 0 | 49,29 % | 62,37 % | 74,36 % | 84,20 % | 13 |
| **ArcFace, LR $3\cdot10^{-5}$** | **0** | **50,37 %** | **63,08 %** | **74,51 %** | **84,25 %** | **10** |

![Recall@1 des configurations CUB](images/fig05_cub_r1.png)

La première comparaison montre peu d'amélioration par rapport à ImageNet : ArcFace gagne seulement 0,83 point à R@1 et Triplet perd 0,64 point. En baissant le taux d'apprentissage de l'encodeur, les deux méthodes progressent : **49,29 % pour Triplet** et **50,37 % pour ArcFace**, soit un gain d'ArcFace de 2,53 points par rapport à ImageNet. Ce sont des résultats d'une seule graine pour cette variante.

### Validation, généralisation et choix de l'époque

| Modèle initial | R@1 classes d'entraînement | R@1 validation | R@1 test |
|---|---:|---:|---:|
| ImageNet | 60,98 % | 86,24 % | 47,84 % |
| Triplet | 82,83 % | 85,91 % | 47,20 % |
| ArcFace | 87,48 % | 86,66 % | 48,67 % |

Les deux pertes améliorent nettement les voisinages sur les classes vues, mais cela ne se traduit pas par une forte progression sur les espèces inédites. Les ensembles de validation et de test correspondent à **des espèces différentes**, et les pourcentages reflètent aussi leur difficulté et leur taille ; je ne lis donc pas leurs écarts comme une mesure pure de surapprentissage.

![Rappel@1 de validation CUB, reconstruit du journal ex4](images/fig06_cub_val.png)

![Pertes d'entraînement CUB, reconstruites du journal ex4](images/fig07_cub_pertes.png)

La Triplet Loss continue à baisser jusqu'à l'époque 15, mais la meilleure validation pour ce run est **l'époque 13**. ArcFace a sa meilleure validation dès **l'époque 5**, alors que sa perte continue ensuite à diminuer. Cela montre pourquoi le checkpoint doit être choisi avec la validation et non avec la seule perte d'entraînement.

La fraction d'ancres actives diminue de 100 % pendant les huit premieres epoques a 69,43 % a l'epoque 15.

![Evolution des ancres actives - Triplet Loss](images/fig08_triplet_ancres_actives.png)

Je constate que de plus en plus de triplets satisfont la contrainte de marge. Cependant, 69,43 % des ancres restent actives a la fin : le batch-hard mining continue donc a selectionner des exemples difficiles. La diminution de cette proportion accompagne celle de la perte, sans garantir a elle seule une meilleure generalisation sur les especes jamais vues.

### Robustesse et hyperparamètres

L'écart Triplet–ArcFace est de **1,47 point** en faveur d'ArcFace à la graine 0, mais seulement **0,06 point** à la graine 1. Entre les deux graines, Triplet varie de 0,49 point et ArcFace de 0,92 point. Les écarts entre méthodes ne paraissent donc pas très robustes avec ces seules expériences.

En passant la marge ArcFace de 0,3 à 0,5, le R@1 validation est identique (**86,66 %**), et le R@1 test passe de 48,67 % à 48,85 %. Comme le choix doit se faire **sur la validation**, cette mesure ne donne pas d'argument clair pour préférer la marge 0,5 ; choisir la meilleure marge à partir du test introduirait un biais.

Le plus grand gain vient ici de la diminution du taux d'apprentissage de l'encodeur. Des essais plus longs, plusieurs graines, d'autres stratégies d'échantillonnage P×K, des augmentations adaptées aux oiseaux et une séparation de classes plus vaste seraient utiles pour confirmer les tendances.

Enfin, le recouvrement possible entre les espèces de CUB et les catégories d'ImageNet rend la référence « sans adaptation » potentiellement avantagée : certains concepts ou espèces ont pu être vus pendant le pré-entraînement initial. Cela touche **tous les modèles utilisant cette initialisation**, y compris Triplet et ArcFace, donc aussi la comparaison absolue de leurs performances sur des espèces prétendument « inédites » relativement à ImageNet. Un protocole plus strict utiliserait un pré-entraînement sur des catégories explicitement disjointes, ou un encodeur entraîné sans informations sur ces espèces.

## Exercice 5 — Projector et échecs de recherche

### Projections sur CIFAR-10

Les quatre captures suivantes montrent le projecteur TensorBoard en UMAP, sur **2 000 images de test** représentées dans un espace initial de **512 dimensions**. Les images sont affichées sous forme de vignettes.

**Encodeur aléatoire.** Quelques amas apparaissent, mais la représentation ne sépare pas clairement les dix classes. Les images peuvent quand même être groupées par caractéristiques visuelles simples.

![UMAP CIFAR-10 encodeur aléatoire](images/umap_cifar_aleatoire.png)

**Mon SimCLR à 30 époques.** L'espace est plus structuré : on retrouve des voisinages visuellement cohérents, notamment parmi des animaux ou des moyens de transport, mais les groupes se recouvrent encore.

![UMAP CIFAR-10 SimCLR à 30 époques](images/umap_cifar_simclr30.png)

**SimCLR de référence à 500 époques.** La représentation présente plusieurs ensembles plus développés. Les mesures de la sonde confirment l'amélioration : 88,88 % contre 80,44 % pour mon run.

![UMAP CIFAR-10 SimCLR référence 500 époques](images/umap_cifar_teacher500.png)

**Supervisé à 30 époques.** Plusieurs groupes sont visiblement plus isolés, ce qui est cohérent avec la sonde à 92,82 %. Il faut néanmoins éviter de conclure à la qualité de la classification uniquement en regardant le nombre d'îlots.

![UMAP CIFAR-10 supervisé](images/umap_cifar_supervise.png)

Ces projections montrent des voisinages et des mélanges que les seuls scores globaux ne décrivent pas. En revanche, la fonction **Color by** était sur « No color map » dans mes captures : je ne peux donc pas affirmer, sans examen des étiquettes, que chaque amas représente une classe pure ni attribuer précisément les zones mixtes à telle ou telle paire de classes.

### Projections sur CUB-200

J'ai projeté **1 165 images** appartenant à un sous-ensemble de **20 espèces du test**, à partir d'embeddings de **128 dimensions**. Les deux méthodes produisent des regroupements de photos d'oiseaux, avec des zones plus mélangées et des îlots isolés.

![UMAP CUB-200 Triplet Loss](images/umap_cub_triplet.png)

![UMAP CUB-200 ArcFace](images/umap_cub_arcface.png)

Je ne peux pas établir que les amas ArcFace sont globalement plus compacts ou plus purs en comparant leur taille dans deux projections UMAP indépendantes. En revanche, les voisinages mesurés sur le **test complet de 5 924 requêtes** sont comparables : 47,20 % de R@1 pour Triplet et 48,67 % pour ArcFace dans les configurations initiales. Le fait que les modèles n'obtiennent pas des voisinages parfaits apparaît également dans les erreurs ci-dessous.

### Analyser les échecs

Le script `visualize.py` a sélectionné **8 requêtes en échec par méthode**, chacune présentée avec ses cinq voisins. La requête est entourée en **bleu**, les voisins de la même espèce en **vert**, les autres en **rouge**.

![Échecs de recherche — Triplet](images/failures_triplet.png)

![Échecs de recherche — ArcFace](images/failures_arcface.png)

Les journaux donnent **3 128 échecs de premier voisin sur 5 924 requêtes** pour Triplet et **3 039** pour ArcFace. Parmi les requêtes affichées, une *Cape May Warbler* est rapprochée de *Pine*, *Prairie* ou *Palm Warblers* ; une *Black Tern* est rapprochée de *Forster's Tern* et *Common Tern*. Ces exemples illustrent la difficulté de distinguer des espèces visuellement voisines. Pour d'autres types d'échecs, il faudra confronter le nom à la photo :

| Type d'échec à vérifier sur la grille | Hypothèse possible | Piste d'amélioration |
|---|---|---|
| Espèces d'apparence proche | Plumage et silhouette similaires | Augmentations et résolution permettant de conserver les détails fins |
| Pose ou cadrage | L'oiseau occupe peu d'espace ou change d'orientation | Recadrage centré sur l'oiseau, détection/localisation préalable |
| Arrière-plan dominant | Le modèle retient la végétation, le ciel ou l'eau | Masquage partiel du fond, recadrage plus serré |
| Mâle et femelle différents | Forte variation d'apparence dans la même espèce | Plus d'exemples diversifiés pour chaque espèce |
| Occultation | Certaines caractéristiques sont cachées | Augmentations d'occlusion, multi-vues |

Ce tableau propose des **hypothèses**, pas des causes visuellement vérifiées de chaque requête : il faudrait inspecter les deux grilles à taille lisible pour faire une classification image par image.

Enfin, UMAP et t-SNE ramènent une géométrie à 128 ou 512 dimensions vers deux dimensions. Ils peuvent changer les distances, les tailles des amas et les positions relatives ; deux exécutions peuvent aussi donner des projections différentes. Je m'appuie donc surtout sur les voisinages réels et sur les scores k-NN/Recall@k pour tirer mes conclusions.

## Bilan et mise en situation

Pour une entreprise disposant **d'un million d'images non annotées et de 5 000 images annotées**, je recommanderais d'étudier un pré-entraînement auto-supervisé si les images sont pertinentes pour le métier, si les annotations sont coûteuses et si le modèle sera réutilisé sur plusieurs tâches. Dans ce TP, un SimCLR à 30 époques suivi d'une sonde entraînée avec 10 % des étiquettes atteint 77,16 %, contre 66,21 % pour un apprentissage supervisé directement limité à 10 % des étiquettes. Le gain s'accompagne d'un coût de pré-entraînement réel : **9,8 min sur le H100** pour le petit CIFAR-10, chiffre qu'on ne peut pas extrapoler directement à un million d'images réelles.

Pour un moteur de recherche de produits similaires, j'essaierais d'abord un encodeur pré-entraîné fort, puis **Triplet** et **ArcFace** avec validation sur des produits ou catégories jamais vus. ArcFace est intéressant quand les classes sont fiables et suffisamment représentées ; Triplet apporte un apprentissage direct des distances et dépend beaucoup des paires et négatifs échantillonnés. Ici, la meilleure expérience testée est ArcFace avec un taux d'apprentissage réduit, à **50,37 % de R@1**, contre 49,29 % pour Triplet avec le même taux. L'écart reste faible et ne justifie pas, à lui seul, un choix définitif. Je tiendrais compte du coût d'entraînement, de l'annotation disponible, de la qualité des voisinages, de la latence et de la capacité à généraliser à de nouveaux produits.

**Conclusion.** Ce TP m'a montré qu'une bonne représentation ne se résume ni à une petite perte d'entraînement, ni à une jolie projection en deux dimensions. Les vues augmentées, le nombre de négatifs, la durée de pré-entraînement et le protocole de validation jouent un rôle majeur. Sur CUB, améliorer les classes vues pendant l'entraînement était facile ; obtenir un gain fiable sur des espèces inédites était beaucoup plus difficile.
