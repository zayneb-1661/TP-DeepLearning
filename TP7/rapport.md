# TP7 — Représentations contrastives

## Exercice 0 — Environnement

J'ai utilisé l'environnement `deeplearning_tp6` : PyTorch **2.14.1+cu126**, Torchvision **0.29.1+cu126** et TensorBoard **2.21.0**. Le job `57791` a tourné sur une **NVIDIA H100 NVL entière (93,09 GiB)**, avec 4 CPU. Les données CIFAR-10 et CUB étaient accessibles.

## Exercice 1 — SimCLR sur CIFAR-10

### Test de NT-Xent et première itération

Le test CPU avec la graine 0 donne **1,5690** pour deux vues identiques, **6,3559** pour deux vues indépendantes et **6,2364** quand tous les embeddings sont identiques. Dans ce dernier cas, la perte vaut bien $\log(511) \approx 6,2364$ : le modèle ne gagne rien à produire le même vecteur pour toutes les images.

Pendant mon entraînement, la première perte vaut **6,8996**, proche de $\log(1023) = 6,9305$. Avec $N=512$ images et deux vues par image, la matrice des logits mesure **$1024\times1024$**. Chaque ancre a **1022 négatifs** et un positif, après exclusion d'elle-même. En FP32, cette matrice occupe **4 Mio**, contre un pic mémoire de **2,64 Go** : l'essentiel vient des activations du ResNet18, des gradients et de l'optimiseur.

La diagonale doit être masquée : $s_{ii}=1$ pour des vecteurs normalisés, et sa dérivée par rapport au vecteur normalisé est nulle puisque la similarité avec soi-même reste constante. Laisser ce terme dans le dénominateur de la perte changerait malgré tout la normalisation du softmax et les gradients des autres similarités.

CIFAR-10 ayant dix classes équilibrées, environ **10 %** des négatifs d'une ancre sont en réalité de la même classe. Ces faux négatifs peuvent pousser le réseau à éloigner des images pourtant similaires.

### Entraînement et courbes TensorBoard

| Mesure | Résultat |
|---|---:|
| Époques / batch / température | 30 / 512 / 0,2 |
| Perte initiale → finale | 6,8996 → 3,0812 |
| k-NN final | 77,85 % |
| Durée | 9,8 min |
| Pic mémoire | 2,64 Go |

![Perte SimCLR — TensorBoard](images/fig01_simclr_perte.png)

![Précision k-NN — TensorBoard](images/fig02_simclr_knn.png)

La perte diminue régulièrement. Le k-NN passe de **62,29 %** à l'époque 5 à **77,85 %** à l'époque 30 ; il gagne encore **1,19 point** sur les cinq dernières époques. Il reste donc une marge de progression.

## Exercice 2 — Évaluer les représentations

### k-NN et sonde linéaire (100 % des étiquettes)

| Encodeur | k-NN | Sonde linéaire | Coût du pré-entraînement |
|---|---:|---:|---:|
| Aléatoire | 39,10 % | 42,58 % | Aucun |
| SimCLR référence, ép. 10 | 66,90 % | 73,18 % | Non mesuré |
| SimCLR référence, ép. 25 | 70,34 % | 75,92 % | Non mesuré |
| **Mon SimCLR, ép. 30** | **77,80 %** | **80,44 %** | **9,8 min** |
| SimCLR référence, ép. 50 | 72,64 % | 77,00 % | Non mesuré |
| SimCLR référence, ép. 100 | 71,43 % | 77,48 % | Non mesuré |
| SimCLR référence, ép. 200 | 75,05 % | 79,59 % | Non mesuré |
| SimCLR référence, ép. 500 | 87,59 % | 88,88 % | Non mesuré (500 ép.) |
| Supervisé, ép. 30 | 92,91 % | 92,82 % | 3,8 min |

La tête propre du modèle supervisé atteint **92,85 %** sur le test.

![Checkpoints SimCLR — abscisse logarithmique](images/fig03_checkpoints.png)

Les six checkpoints de référence viennent **d'un seul entraînement de 500 époques**. Les résultats ne montent pas à chaque étape, mais progressent nettement à long terme. Mon modèle à 30 époques dépasse celui de référence à 25 époques (**80,44 % contre 75,92 %** en sonde). Mon entraînement a déjà terminé sa décroissance du taux d'apprentissage, contrairement à ce checkpoint intermédiaire. Les résultats à 500 époques montrent aussi qu'un pré-entraînement plus long peut apporter un gain important.

### Représentations $h$ et $z$, étiquettes limitées

| Modèle | Étiquettes | Sonde sur $h$ | Sonde sur $z$ |
|---|---:|---:|---:|
| Mon SimCLR 30 | 100 % | 80,44 % | 76,01 % |
| Mon SimCLR 30 | 10 % | 77,16 % | 74,51 % |
| Mon SimCLR 30 | 1 % | 67,33 % | 65,73 % |
| SimCLR référence 500 | 10 % | 87,32 % | 86,41 % |
| SimCLR référence 500 | 1 % | 80,72 % | 79,60 % |

La sonde sur **$h$ (512 dimensions)** est meilleure que sur **$z$ (128 dimensions)** dans tous ces essais : la tête de projection apprend surtout à optimiser la perte contrastive, pas directement la classification.

Avec **10 % des étiquettes**, le supervisé entraîné sur cette fraction atteint **66,21 %** en sonde (coût **0,7 min**), contre **77,16 %** avec mon SimCLR et **87,32 %** avec la référence à 500 époques. À **1 %**, mon SimCLR atteint encore **67,33 %**, contre **26,45 %** pour l'encodeur aléatoire. Le pré-entraînement sans étiquettes devient particulièrement utile lorsqu'on dispose de beaucoup d'images mais de peu d'annotations.

Un « budget égal » peut signifier : **30 époques** chacun, **autant d'images/vues traitées**, ou **autant de temps GPU**. Ici, 30 époques représentent environ **3 millions de vues** pour SimCLR et **1,5 million d'images** pour le supervisé ; les temps sont **9,8 min contre 3,8 min**. Comparer seulement les époques n'est donc pas équitable. Enfin, l'encodeur aléatoire dépasse 10 % car un réseau convolutif non entraîné conserve déjà des informations visuelles sur les images.

## Exercice 3 — Température, augmentations et batch

| Configuration (10 ép.) | k-NN | Perte finale | Alignement ↓ | Uniformité | Temps/ép. |
|---|---:|---:|---:|---:|---:|
| $\tau=0,2$, complet | **70,37 %** | 2,6950 | 0,3588 | −3,7010 | 22,3 s |
| $\tau=0,05$ | 66,92 % | 0,6952 | 0,3804 | −3,4578 | 18,3 s |
| $\tau=0,5$ | 66,92 % | 4,6806 | 0,2777 | −3,2851 | 14,0 s |
| $\tau=1$ | 61,86 % | 5,4332 | 0,2431 | −2,8000 | 23,2 s |
| Sans distorsion de couleur | 45,97 % | 2,0172 | 0,1585 | −3,8421 | 11,0 s |
| Sans recadrage | 42,93 % | 1,6043 | 0,0204 | −3,9248 | 14,0 s |

Dans ces essais, **$\tau=0,2$ donne le meilleur k-NN**. Une petite température donne plus de poids aux négatifs les plus difficiles, mais aussi aux faux négatifs. Les pertes de deux températures ne sont pas directement comparables, puisque diviser les similarités par $\tau$ change leur échelle.

Sans distorsion de couleur, je perds **24,40 points** ; sans recadrage, **27,44 points**. Le réseau peut alors s'appuyer sur la couleur ou sur la disposition générale de l'image plutôt que sur des caractéristiques robustes. Ces conclusions portent seulement sur **10 époques** : pour savoir si elles tiennent à 500 époques, il faudrait refaire les mêmes essais, avec plusieurs graines. À durée proportionnelle, cela représenterait grossièrement **100 à 180 min par configuration**, sans garantie que le temps évolue exactement ainsi.

| Batch réel / accumulation | k-NN | Temps/ép. | Pic GPU |
|---|---:|---:|---:|
| 256 / ×1 | 70,37 % | 22,3 s | 1,42 Go |
| 64 / ×1 | 70,17 % | 14,6 s | 0,82 Go |
| 64 / ×4 | 69,67 % | 21,5 s | 0,87 Go |

L'accumulation économise de la mémoire, mais **ne remplace pas un vrai batch de 256** pour InfoNCE : chaque micro-batch de 64 ne contient que **126 négatifs par vue**, au lieu de **510**. Les expériences sans couleur ou sans recadrage sont aussi plus rapides, ce qui suggère que les augmentations et le DataLoader peuvent limiter une partie du débit, comme au TP6.

## Exercice 4 — Recherche d'images CUB-200

### Test des pertes et résultats

Sur CPU, la *batch-hard triplet loss* donne **0,353352** avec des embeddings aléatoires (100 % d'ancres actives), et **0** pour des classes parfaitement séparées (0 % d'ancres actives). Dans ce second cas, le positif le plus éloigné reste plus proche que le négatif le plus proche, avec une marge de 0,2 : aucune contrainte n'est violée. Le test ArcFace donne **13,420139** et des gradients finis.

J'ai entraîné les modèles sur **80 espèces (4 672 images)**, choisi les checkpoints sur **20 espèces de validation (1 192 images)**, puis évalué sur **100 espèces non utilisées pour l'adaptation (5 924 images)**.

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

![Recall@1 en validation — TensorBoard](images/fig06_cub_val.png)

![Pertes d'entraînement — TensorBoard](images/fig07_cub_pertes.png)

![Part des ancres actives — Triplet](images/fig08_triplet_ancres_actives.png)

La proportion d'ancres actives de Triplet est de **100 % jusqu'à l'époque 8**, puis descend à **69,43 %** à l'époque 15 : davantage de triplets respectent la marge. Pourtant, la meilleure validation de Triplet est à l'époque **13** et celle d'ArcFace à l'époque **5**, même si leur perte continue ensuite à diminuer. Je sélectionne donc l'époque avec le Recall@1 de **validation**, pas avec la perte d'entraînement.

| Modèle initial | R@1 classes vues | R@1 validation | R@1 test |
|---|---:|---:|---:|
| ImageNet | 60,98 % | 86,24 % | 47,84 % |
| Triplet | 82,83 % | 85,91 % | 47,20 % |
| ArcFace | 87,48 % | 86,66 % | 48,67 % |

Le fine-tuning améliore beaucoup le rappel sur les **classes vues**, mais peu sur les **espèces de test**. Comme la validation et le test portent sur des espèces différentes, cet écart dépend aussi de leur difficulté. De plus, certaines espèces de CUB peuvent recouvrir des catégories apprises lors du pré-entraînement ImageNet : cela peut favoriser **la référence ImageNet et les deux modèles initialisés avec ces poids**. Pour isoler cet effet, il faudrait des données de pré-entraînement dont les espèces sont disjointes de CUB.

À la graine 0, ArcFace dépasse Triplet de **1,47 point** ; à la graine 1, l'écart n'est plus que **0,06 point**. Entre graines, Triplet varie de **0,49 point** et ArcFace de **0,92 point** : leur classement n'est pas très stable. Avec la marge ArcFace **0,5**, la validation reste à **86,66 %**, donc je n'ai pas de raison de préférer cette marge sur la base de la validation.

En réduisant le taux d'apprentissage de l'encodeur à **$3\cdot10^{-5}$**, Triplet atteint **49,29 %** et ArcFace **50,37 %**, contre **47,84 %** pour ImageNet. Le taux initial était donc probablement trop élevé pour cette adaptation. Les gains restent modestes : j'essaierais aussi davantage de graines, un échantillonnage mieux adapté et des augmentations conservant les détails fins des oiseaux.

## Exercice 5 — Projector et échecs

### CIFAR-10 : quatre projections UMAP

![Encodeur aléatoire](images/umap_cifar_aleatoire.png)

![Mon SimCLR — 30 époques](images/umap_cifar_simclr30.png)

![SimCLR de référence — 500 époques](images/umap_cifar_teacher500.png)

![Encodeur supervisé — 30 époques](images/umap_cifar_supervise.png)

Sur les **2 000 images projetées**, l'aléatoire regroupe assez mal les catégories. Mon SimCLR forme des voisinages plus cohérents, mais on voit encore des vignettes d'**animaux proches les uns des autres** et des **voitures/camions** dans des zones communes. La référence à 500 époques est plus structurée ; le supervisé montre plusieurs groupes mieux isolés. Les scores de l'exercice 2 le confirment, mais les captures font surtout apparaître **les zones de mélange** que la précision globale ne montre pas. Comme les captures ne colorent pas les classes (« No color map »), je ne peux pas établir précisément la composition de chaque amas.

### CUB-200 : Triplet et ArcFace

![Triplet — UMAP](images/umap_cub_triplet.png)

![ArcFace — UMAP](images/umap_cub_arcface.png)

Les deux projections (**1 165 images, embeddings de 128 dimensions**) contiennent des groupes et des images isolées. Je ne peux pas dire qu'ArcFace forme des groupes plus compacts en comparant la taille d'amas issus de deux UMAP calculés séparément. Sur le test complet, son R@1 est seulement un peu meilleur (**48,67 % contre 47,20 %** dans les essais initiaux).

### Erreurs de recherche

![Échecs — Triplet](images/failures_triplet.png)

![Échecs — ArcFace](images/failures_arcface.png)

J'ai **3 128 erreurs de premier voisin** avec Triplet et **3 039** avec ArcFace, sur 5 924 requêtes. En regardant les grilles, je distingue les cas suivants :

| Type | Exemple ou observation | Hypothèse et correction possible |
|---|---|---|
| Espèces proches | *Cape May Warbler* confondue avec d'autres warblers ; *Black Tern* rapprochée d'autres sternes | Plumages et silhouettes voisins ; mieux conserver les détails fins |
| Pose et cadrage | *American Redstart* photographiée ailes ouvertes | La pose change beaucoup l'apparence ; varier davantage les cadrages |
| Arrière-plan / occultation | Plusieurs oiseaux sont entourés de branches et de feuillage | Le fond peut gêner ; recadrer davantage sur l'oiseau |
| Mâle / femelle | Pas de cas certain identifiable sur ces seules grilles | Vérifier les sexes dans les annotations avant de conclure ; varier les exemples |
| Autres | Certaines erreurs concernent des oiseaux d'aspect assez différent | Examiner les voisins et les images une par une plutôt que supposer une seule cause |

Enfin, **UMAP et t-SNE réduisent les dimensions et déforment certaines distances**. La taille et la position des groupes en 2D ne suffisent pas pour comparer deux modèles ; je privilégie les voisins effectivement retrouvés et les scores k-NN/Recall@k.

## Rapport final — Choix pour une application

Pour **un million d'images non annotées et 5 000 annotées**, je recommanderais un pré-entraînement auto-supervisé si les images sont pertinentes pour la tâche et si le modèle sera réutilisé. Dans mes résultats, avec **10 % des étiquettes**, la sonde de SimCLR atteint **77,16 %**, contre **66,21 %** pour le supervisé limité à cette fraction. Il faut cependant compter les **9,8 min de pré-entraînement** mesurées sur CIFAR-10, qui ne se transposent pas directement à un million d'images.

Pour rechercher des **produits similaires**, je partirais d'abord d'un encodeur pré-entraîné, puis je comparerais Triplet et ArcFace sur des catégories nouvelles. Ici, avec le taux d'apprentissage réduit, ArcFace donne **50,37 % de R@1** en **1,2 min**, contre **49,29 %** en **1,4 min** pour Triplet. Je choisirais provisoirement ArcFace pour un essai, mais pas définitivement : la différence reste faible et dépend des graines et du jeu de données.
