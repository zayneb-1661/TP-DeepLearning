# TP6 — Accélérer un ResNet-50

**CSC8607 — Deep Learning · CI6**  
**Compte rendu des expérimentations du 26 novembre 2026 — cluster de Télécom SudParis**

## Introduction

Mon objectif était de voir, avec des mesures concrètes, ce qui ralentit l'entraînement d'un ResNet-50 et ce qui permet vraiment de l'accélérer. J'ai commencé par une référence en FP32. J'ai ensuite regardé séparément le calcul GPU et le chargement des images, puis testé TF32, BF16, `channels_last` et `torch.compile`. J'ai terminé par un essai d'entraînement distribué sur deux L4 et par la quantification INT8 pour l'inférence sur CPU.

J'ai utilisé **ImageNet10**, soit **12 894 images pour l'entraînement et 500 pour la validation**. J'ai gardé un batch de 64 pour les benchmarks sur un GPU, sauf quand j'ai cherché le batch maximal. Pour les comparaisons de débit, je me base sur les mesures effectuées après les itérations de chauffe et les synchronisations CUDA. Je garde à part les temps d'époque, car ils comprennent aussi d'autres opérations.

### Matériel utilisé : vérification des allocations GPU

Au début, j'ai voulu m'assurer du type de GPU réellement attribué. Ce contrôle était nécessaire, car le cluster ne m'a pas toujours donné la même allocation. Le job `54660` utilisait une instance **H100 MIG 1g.12gb**, alors que les mesures suivantes ont été exécutées sur un **NVIDIA H100 NVL entier, avec 93,09 GiB de mémoire CUDA**. J'ai conservé cette dernière configuration pour les expériences sur un seul GPU et je l'indique clairement, puisque les résultats ne seraient pas les mêmes sur une instance MIG.

Pour garder une trace de chaque allocation, j'ai ajouté `gpu_info.py` au démarrage des scripts. Les jobs `56866`, `56867`, `56869`, `56870` et `56871` ont tous tourné sur **`arcadia-slurm-node-4`**, avec le **H100 NVL entier** et **4 CPU alloués**. Pour le DDP, j'ai utilisé **deux NVIDIA L4 entiers**, sur deux machines. Enfin, les tests de quantification se font bien sur **CPU** : le H100 demandé par Slurm pour ce job ne sert pas au calcul d'inférence.

Cette précision est importante pour interpréter la mémoire consommée, le batch maximal et les débits. Dans la suite, je ne présente pas les résultats du H100 entier comme s'ils avaient été obtenus sur un MIG.

---

## Exercice 0 — Mise en place

### 1. Environnement et matériel

J'ai rencontré un premier problème dès la vérification de l'environnement : PyTorch **2.5.1** ne fonctionnait pas avec **TorchAO 0.18.0**, à cause de l'attribut `torch.int1` absent. Plutôt que de modifier l'environnement de mes TP précédents, j'en ai créé un nouveau, `deeplearning_tp6`. Après installation des versions compatibles, le job `56866` s'est exécuté jusqu'au bout, y compris le chargement des données et des poids de ResNet-50.

| Élément vérifié | Résultat du job 56866 |
|---|---|
| Nœud | `arcadia-slurm-node-4` |
| Python | 3.10.22 |
| PyTorch / CUDA | `2.14.1+cu126` / CUDA 12.6 |
| Torchvision | `0.29.1+cu126` |
| TorchAO | `0.18.0` |
| GPU | NVIDIA H100 NVL **entier** (pas de MIG) |
| Mémoire CUDA | 95 321 Mio au total, 94 795 Mio libres au moment du contrôle |
| Mémoire annoncée par PyTorch | 93,09 GiB |
| CPU alloués | 4, architecture x86_64 |
| Drapeaux CPU détectés | `avx512f`, `avx512_vnni`, `avx512_bf16` |
| Compilateur | `/usr/bin/gcc` |
| BF16 GPU | Disponible |
| Images `raw` | 12 894 entraînement, 500 validation |
| Images `small` | 12 894 entraînement, 500 validation |
| Poids ResNet-50 pré-entraînés | Chargés correctement |

J'ai utilisé **Torchvision 0.29.1**, avec PyTorch **2.14.1+cu126**. Je précise cette version car elle diffère légèrement de la version 0.29.2 prévue dans l'environnement de référence. J'ai aussi vu un avertissement `KernelPreference` lors de l'import de TorchAO, mais il n'a pas interrompu les expériences.

### 2. Quatre CPU pour alimenter le GPU

Les images JPEG doivent être décodées et transformées sur le CPU avant d'être envoyées au GPU. Avec **quatre CPU réservés**, je pensais qu'utiliser plusieurs workers serait indispensable pour éviter que le H100 attende les batches. Je voulais surtout vérifier deux choses : jusqu'où trois workers pouvaient améliorer le débit, et ce qui se passerait lorsque le GPU calculerait beaucoup plus vite grâce au BF16. Le fait d'utiliser un H100 entier rend cette question encore plus importante.

---

## Exercice 1 — Mesure de référence

### 1. Débit, mémoire et temps d'époque

| Configuration | Données | Débit (images/s) | Pic mémoire allouée (Go) | Temps d'une époque (s) |
|---|---|---:|---:|---:|
| `ref-synth` | Synthétiques | **723,7** | **5,93** | — |
| `ref-raw` | JPEG d'origine, 3 workers | **708,6** | **5,93** | **24,3** |

![Référence FP32](images/fig01_reference_fp32.png)

Ces deux mesures me servent de points de comparaison. Avec `ref-synth`, j'évalue le calcul GPU sans chargement de fichiers. Avec `ref-raw`, je mesure ce qui se passe quand les batches viennent réellement des JPEG.

### 2. Estimation du pic mémoire

Pour estimer la mémoire nécessaire, je pars de **23,5 millions de paramètres**, avec environ **16 octets par paramètre** pendant l'entraînement FP32 sous AdamW (poids, gradients et états de l'optimiseur). J'ajoute ensuite une estimation de **84 Mo d'activations par image**.

$$
M_{\text{paramètres+AdamW}} \simeq 23{,}5\times10^6\times16 = 0{,}376\ \text{Go}
$$
$$
M_{\text{activations}} \simeq 64\times0{,}084 = 5{,}376\ \text{Go}
$$
$$
M_{\text{estimée}} \simeq 5{,}752\ \text{Go}
$$

La mesure est de **5,93 Go**, soit **0,178 Go de plus** que mon estimation (**environ 3,1 %**). J'obtiens donc un ordre de grandeur assez proche. L'écart peut venir des allocations temporaires et des espaces de travail nécessaires aux convolutions. Je garde aussi en tête que `max_memory_allocated` mesure ce que PyTorch a réellement alloué aux tenseurs, et non toute la mémoire utilisée par le contexte CUDA.

### 3. Pourquoi la synchronisation est indispensable

Avec `ref-async`, j'ai obtenu **12,6 ms** au moment où Python rend la main, contre **86,9 ms** quand j'attends réellement la fin du calcul GPU. Au début, cette différence peut paraître étrange, mais elle vient du fonctionnement asynchrone de CUDA : Python peut continuer pendant que le GPU travaille encore. Si je chronomètre seulement l'appel Python, je sous-estime ici le temps d'un facteur proche de **6,9**. Pour mes autres mesures, j'ai donc gardé la chauffe, la synchronisation et les répétitions.

### 4. Batch maximal FP32

J'ai trouvé un batch maximal de **1 128 images** en FP32. C'est beaucoup plus que l'ordre de grandeur d'environ **120 images** attendu sur une instance MIG 1g.12gb. La différence vient surtout du matériel : mon GPU entier offre environ **93 GiB**, alors qu'un MIG 1g.12gb a un budget mémoire bien plus réduit. Pendant la recherche, plusieurs allocations ont échoué avec des messages `OOM`. Je ne les ai pas considérés comme un échec du job, puisque le script augmente volontairement le batch jusqu'à rencontrer la limite mémoire.

### 5. Synthétique contre vraies images

$$
\frac{D_{\text{raw}}}{D_{\text{synth}}}=\frac{708{,}6}{723{,}7}=97{,}9\ \%
$$

Avec trois workers, je retrouve **97,9 %** du débit obtenu sans charger d'images. La différence est faible (**2,1 %**). En FP32, le chargement ne semble donc pas beaucoup pénaliser l'entraînement. Je m'attends en revanche à une situation différente après les optimisations GPU : si le calcul devient plus court, le temps passé à attendre les images prendra plus de place.

---

## Exercice 2 — Chargement des données et profilage

### 1. Débits mesurés

| Configuration | Workers | `pin_memory` | Débit (images/s) | Min–max des répétitions (images/s) |
|---|---:|---|---:|---:|
| `raw-w0` | 0 | Oui | 199,1 | 171,1 – 227,0 |
| `raw-w1` | 1 | Oui | 347,2 | 343,9 – 350,4 |
| `raw-w2` | 2 | Oui | 592,8 | 472,5 – 713,1 |
| `raw-w3` | 3 | Oui | **716,7** | 716,5 – 716,9 |
| `raw-w3-nopin` | 3 | Non | 612,4 | 605,0 – 619,8 |
| `small-w0` | 0 | Oui | 329,9 | 329,8 – 329,9 |
| `small-w3` | 3 | Oui | 711,5 | 710,5 – 712,4 |

![Débit selon les workers](images/fig02_dataloader_workers.png)

### 2. Influence des workers

Sur les JPEG d'origine, le changement est net : je passe de **199,1 images/s sans worker** à **716,7 avec trois workers**, soit **3,60 fois plus**. Sans worker, le même processus s'occupe à la fois de préparer les images et d'alimenter le GPU. Avec trois, ces tâches peuvent se chevaucher. Je suis restée à trois workers au maximum, car j'avais quatre CPU alloués et je voulais en laisser un pour le processus principal. J'ai aussi remarqué une forte variation avec deux workers (**472,5 à 713,1 images/s**) : les performances ne sont pas parfaitement régulières d'une répétition à l'autre.

### 3. `pin_memory`

J'ai ensuite gardé les trois workers et désactivé `pin_memory`. Le débit est descendu de **716,7 à 612,4 images/s**. En réactivant cette option, j'obtiens donc un gain d'environ **17,0 %**. Elle permet de préparer les batches dans une mémoire CPU épinglée, plus adaptée aux transferts asynchrones vers le GPU avec `non_blocking=True`. Le modèle n'a pas changé : c'est simplement le transfert des données qui est plus efficace.

### 4. Pourquoi les images `small` se chargent plus vite

Sans worker, les images déjà redimensionnées donnent **329,9 images/s**, contre **199,1** pour les JPEG d'origine. Le gain est de **1,66 fois**, ce qui se comprend : le CPU a moins de pixels à décoder. Mais lorsque je passe à trois workers, les débits deviennent presque identiques (**711,5** pour `small` et **716,7** pour `raw`). À ce niveau, réduire davantage le coût du chargement ne change presque plus rien. Je précise aussi que, même si les deux pipelines produisent des tenseurs de 224 × 224, les pixels peuvent différer légèrement à cause du redimensionnement préalable.

### 5. Estimation du temps de préparation d'une image

Pour avoir une idée du coût de préparation d'une image, j'utilise le débit mesuré sans worker et l'approximation suivante :

$$
\frac{1}{D_{w0}}\simeq t_d+\frac{1}{D_{\text{synth}}}
$$

| Source | Temps estimé $t_d$ | Capacité estimée par worker | Seuil théorique à 3 workers |
|---|---:|---:|---:|
| `raw` | **3,64 ms/image** | **275 images/s** | **824 images/s** |
| `small` | **1,65 ms/image** | **606 images/s** | **1 819 images/s** |

Je prends ces valeurs comme des **estimations**, pas comme un chronométrage direct du décodage JPEG. Elles mélangent aussi les transformations et les petits surcoûts du pipeline. Elles me donnent toutefois une première idée de ce qu'un worker peut fournir et du moment où le CPU risque de devenir insuffisant. Les mesures suivantes permettront de voir si cette approximation tient encore lorsque le GPU est accéléré.

### 6. Traces du profiler et nature du goulot

J'ai généré les deux traces `raw-w3.json` et `small-w3.json`. Dans la sortie du profiler, `aten::convolution_backward` représente environ **246 ms de temps CUDA cumulé** dans chacune d'elles, et `aten::cudnn_convolution` environ **86,5 ms**. Cela confirme que les convolutions et le calcul des gradients occupent une place importante dans le travail du GPU.

**Trace `raw-w3`** — profilage sur les images d’origine :

![Trace Perfetto - images originales](images/raw-w3.png)

**Trace `small-w3`** — profilage sur les images redimensionnées :

![Trace Perfetto - images redimensionnees](images/small-w3.png)

À partir des débits, je pense qu'en **FP32 avec trois workers**, je suis surtout **limitée par le calcul** : les performances restent très proches de la référence synthétique. Je ne veux cependant pas conclure sur l'aspect visuel des traces sans les avoir ouvertes dans Perfetto. Il me reste à vérifier les éventuels espaces vides sur le flux CUDA et les temps d'attente dans `enumerate(DataLoader)...__next__`, puis à insérer les deux captures correspondantes. Pour le moment, je distingue donc clairement ce que montrent les mesures et ce que je dois encore vérifier dans les traces.

### 7. Part du débit synthétique atteinte

La meilleure configuration de chargement est `raw-w3`, à **716,7 images/s** :

$$
\frac{716{,}7}{723{,}7}\times100=\mathbf{99{,}0\ \%}
$$

Dans cette configuration FP32, trois workers avec `pin_memory=True` me suffisent presque pour atteindre le débit du calcul seul.

---

## Exercice 3 — TF32, BF16, `channels_last` et compilation

### 1. Tableau des mesures

**Calcul seul, données synthétiques :**

| Configuration | Débit (images/s) | Pic mémoire (Go) | Compilation (s) |
|---|---:|---:|---:|
| `fp32-synthetic` | 723,7 | 5,93 | — |
| `tf32-synthetic` | 1 650,4 | 5,92 | — |
| `bf16-synthetic` | 1 966,6 | 3,29 | — |
| `bf16-cl-synthetic` | 2 645,8 | 3,29 | — |
| `bf16-cl-compile-synthetic` | **3 872,0** | **3,07** | **38,9** |

![Progression du débit synthétique](images/fig03_optimisations_gpu.png)

**Images réelles, avec et sans compilation :**

| Images | Workers | BF16 + CL (img/s) | BF16 + CL + compile (img/s) | Compilation (s) |
|---|---:|---:|---:|---:|
| Raw | 1 | 268,7 | 299,8 | 4,8 |
| Raw | 3 | 2 410,8 | **3 988,2** | 3,8 |
| Small | 1 | 502,0 | 502,7 | 3,3 |
| Small | 3 | 2 011,9 | **3 974,9** | 3,5 |

Pour toutes ces lignes BF16, le pic mesuré est d'environ **3,29 Go sans compilation** et **3,08 Go avec compilation**. Les colonnes `img_s_min` et `img_s_max` des fichiers CSV sont conservées pour ne pas masquer la dispersion.

![Effet de la compilation selon les données](images/fig04_compile_donnees.png)

### 2. Reproductibilité de la référence FP32

J'ai obtenu **723,7 images/s** lors de la première mesure FP32 et exactement **723,7 images/s** en reprenant cette configuration plus tard. Sur les chiffres arrondis, l'écart est donc de **0,0 %**. Les plages des répétitions ne sont pas tout à fait les mêmes (**722,3–724,9** puis **722,7–726,3 images/s**), mais elles restent très proches. Je peux donc considérer ma référence FP32 comme assez stable pour comparer les optimisations suivantes.

### 3. Gains de chaque optimisation

| Étape | Débit (images/s) | Gain par rapport à l'étape précédente | Gain total vs FP32 |
|---|---:|---:|---:|
| FP32 → TF32 | 1 650,4 | **×2,28** | ×2,28 |
| TF32 → BF16 | 1 966,6 | **×1,19** | ×2,72 |
| BF16 → BF16 + CL | 2 645,8 | **×1,35** | ×3,66 |
| BF16 + CL → compilation | 3 872,0 | **×1,46** | **×5,35** |

Les résultats montrent d'abord l'intérêt des **Tensor Cores** : TF32 fait déjà plus que doubler le débit par rapport au FP32 strict. Avec BF16, le calcul devient encore plus rapide et le pic mémoire descend de **5,93 à 3,29 Go**. Le passage à `channels_last` apporte un gain supplémentaire sur les convolutions, puis `torch.compile` permet d'optimiser et de regrouper certaines opérations. Au total, j'obtiens un débit **5,35 fois supérieur** à la référence FP32. Je garde en tête que ce résultat est propre à mon **H100 entier** et à cette configuration de benchmark.

### 4. Pourquoi les images réelles ne profitent pas toujours de `compile`

C'est probablement la comparaison qui m'a le plus aidée à comprendre le rôle du DataLoader. Avec **un seul worker**, je reste à **502,0 images/s** sur `small` sans compilation et **502,7** avec compilation : le gain est pratiquement nul. Le GPU peut calculer plus vite, mais il doit toujours attendre les batches. Sur les images `raw`, le débit passe seulement de **268,7 à 299,8 images/s**, avec des répétitions assez instables (**222,1–343,0** et **224,8–342,2 images/s**).

Avec **trois workers**, la situation change : je passe de **2 410,8 à 3 988,2 images/s** sur `raw` et de **2 011,9 à 3 974,9 images/s** sur `small` après compilation. Je reste prudente sur l'ampleur exacte du gain. Par exemple, `raw` sans compilation varie de **1 319,0 à 3 037,7 images/s**, et le débit compilé sur données réelles dépasse un peu celui des données synthétiques (**3 988,2 contre 3 872,0**). Ce dernier point ne signifie évidemment pas que lire des images accélère le GPU ; il montre surtout que ces mesures courtes sont sensibles au préchargement et à ce qui se passe sur le nœud.

Mon estimation du temps de préparation annonçait déjà ce risque : dès que le GPU devient rapide, les workers peuvent ne plus suivre. Elle explique assez bien les essais à un worker, même si elle ne prédit pas précisément les résultats à trois workers. Je retrouve ici l'idée de la **loi d'Amdahl** : accélérer une étape n'apporte presque plus rien lorsqu'une autre étape fixe la vitesse de l'ensemble.

### 5. Combien de workers pour un H100 entier ?

Une instance **MIG 1g.12gb** dispose d'environ **un septième des multiprocesseurs** d'un H100 entier. Si je suppose, pour avoir un ordre de grandeur, que le débit GPU augmente dans les mêmes proportions et que chaque worker prépare les images à la même vitesse, **3 workers pour un MIG** correspondraient à environ **21 workers pour un H100 entier**. Les **30 cœurs d'un nœud Arcadia** pourraient théoriquement suffire, mais seulement si les ressources étaient réellement réservées et si le stockage suivait. Dans mes jobs, je ne disposais que de **4 CPU**, donc je n'avais pas la possibilité de monter à 21 workers dans de bonnes conditions.

### 6. Coût de compilation et amortissement

Les cinq coûts mesurés sont **38,9 s**, puis **4,8 s**, **3,8 s**, **3,3 s** et **3,5 s**.

![Coût de compilation](images/fig05_cout_compilation.png)

La première compilation prend **38,9 secondes**, alors que les quatre suivantes prennent seulement quelques secondes. Je pense qu'une partie des artefacts compilés est réutilisée grâce au cache. Pour évaluer l'intérêt de `torch.compile`, je dois donc distinguer un premier lancement à froid d'un lancement où une partie de la compilation est déjà en cache.

Sur le **benchmark synthétique**, avec un batch de 64 :

$$
t_{\text{sans compile}}=\frac{64}{2645{,}8}\simeq24{,}19\ \text{ms/pas}
$$
$$
t_{\text{avec compile}}=\frac{64}{3872{,}0}\simeq16{,}53\ \text{ms/pas}
$$

J'économise donc environ **7,66 ms par pas** une fois le modèle compilé. Pour récupérer les **38,9 s** de la première compilation, il faudrait environ **5 078 pas**. Si je repars avec un cache déjà utilisé, le seuil est beaucoup plus bas : environ **431 à 627 pas** pour des coûts de compilation de 3,3 à 4,8 s. Même dans ce second cas, cela dépasse légèrement les **402 pas** de mon entraînement sur deux époques, si je raisonne uniquement à partir du débit synthétique.

Avec de vraies images et trois workers, le gain par pas semble plus grand, mais les résultats varient davantage. J'ai donc regardé aussi le temps complet de l'entraînement : **40,6 + 9,2 = 49,8 s** pour mes deux époques optimisées. Si je prends les **24,3 s** de l'époque FP32 comme référence et que je la multiplie par deux, j'obtiens **48,6 s**. Les deux durées sont quasiment identiques. Je ne peux donc pas dire que la compilation a fait gagner du temps sur ce lancement très court, malgré les **9,2 s** de la deuxième époque. Cette comparaison reste indicative, car je n'ai pas chronométré deux époques FP32 dans exactement le même entraînement.

### 7. Batch maximal BF16 contre FP32

| Configuration | Batch maximal |
|---|---:|
| FP32, format standard | 1 128 |
| BF16 + `channels_last` | **2 200** |

![Batch maximal](images/fig06_batch_maximal.png)

Le rapport est de **2 200 / 1 128 = 1,95**. Je retrouve donc presque un facteur deux, ce qui est cohérent avec des activations moins coûteuses en BF16. L'écart n'est pas exactement égal à deux, car les états de l'optimiseur et certains buffers restent dans d'autres formats. De plus, j'ai aussi activé `channels_last` pour le second test : je ne peux donc pas attribuer toute la différence au seul changement de précision.

### 8. Fine-tuning sur deux époques

| Époque | Temps complet (s) | Débit affiché (images/s) | Top-1 validation |
|---|---:|---:|---:|
| 1 (index 0) | **40,6** | 317 | **98,6 %** |
| 2 (index 1) | **9,2** | 1 393 | **99,4 %** |

![Fine-tuning sur deux époques](images/fig07_finetuning.png)

La première époque a pris **40,6 s**, mais la seconde seulement **9,2 s** : c'est l'effet visible de la compilation et de l'initialisation au premier passage. Si je compare les temps d'époque complets, le gain par rapport à `ref-raw` est de **24,3 / 9,2 = 2,64**. En comparant les débits affichés, j'obtiens plutôt **1 393 / 708,6 = 1,97** ; ce n'est pas contradictoire, car un débit de benchmark ne couvre pas exactement les mêmes opérations qu'une époque entière. La validation a atteint **99,4 % sur 500 images**, et j'ai sauvegardé ce modèle sous `best.pth` (environ 90 Mo).

---

## Exercice 4 — Entraînement distribué avec DDP sur deux L4

Pour le test distribué, mon job `56872` a tourné sur `starfighter-slurm-node-03-1` et `starfighter-slurm-node-04-1`. Chaque nœud avait **une NVIDIA L4 entière (22,04 GiB de mémoire CUDA)** et **8 CPU alloués**. J'ai utilisé des données synthétiques pour regarder avant tout le calcul et les échanges entre les deux machines, sans ajouter le temps de lecture des images. J'ai d'abord mesuré le réseau, puis les cinq configurations de débit enregistrées dans `results_ddp.csv`.

### 1. Transport NCCL et débit réseau

J'ai mesuré **876,9 ms** pour un `all-reduce` de **102 Mo** entre les deux processus, avec un débit estimé à **0,12 Go/s**, soit environ **0,96 Gbit/s**. Les journaux indiquent `NET/IB: No device found` et `Using network Socket` sur l'interface `ens18`. La communication est donc passée par des **sockets réseau** lors de ce test, sans utilisation d'InfiniBand détectée. Je peux constater un débit de l'ordre du gigabit par seconde, mais je ne peux pas en déduire à lui seul la capacité nominale du réseau.

### 2. Débit, accélération et efficacité

| Configuration | GPU | Accumulation | Temps/pas (ms) | Débit global (img/s) | Accélération | Efficacité sur 2 GPU |
|---|---:|---:|---:|---:|---:|---:|
| `l4-x1` | 1 | 1 | 139,1 | **460,2** | Référence 1× | — |
| `l4-x2` | 2 | 1 | 868,0 | **147,5** | **0,32×** vs `l4-x1` | **16,0 %** |
| `l4-x2-bf16hook` | 2 | 1 | 463,4 | **276,2** | **0,60×** vs `l4-x1` | **30,0 %** |
| `l4-x1-accum8` | 1 | 8 | 1 056,6 | **484,6** | Référence accum. 1× | — |
| `l4-x2-accum8-bf16hook` | 2 | 8 | 1 378,3 | **742,9** | **1,53×** vs `l4-x1-accum8` | **76,7 %** |

![Débit distribué DDP](images/fig08_ddp_l4.png)

Je m'attendais à gagner du temps en passant à deux GPU, mais j'ai obtenu l'inverse avec le DDP classique : **147,5 images/s** sur deux L4 contre **460,2** sur une seule. Le résultat devient plus compréhensible quand je regarde le temps du `all-reduce` : les GPU doivent souvent attendre la synchronisation des gradients. Le meilleur résultat arrive quand je combine **accumulation de huit micro-batchs** et **compression BF16 des gradients**.

### 3. Coût de communication et recouvrement avec le calcul

Pour estimer le coût des échanges pendant l'entraînement, je pars d'environ **94 Mo de gradients FP32** pour le modèle, alors que mon test réseau portait sur **102 Mo**.

$$
t_c\simeq876{,}9\times\frac{94}{102}=808{,}1\ \text{ms}
$$

Si je suppose que le calcul et la communication se font l'un après l'autre, j'obtiens **139,1 + 808,1 = 947,2 ms** par pas. Or j'ai mesuré **868,0 ms**. La différence, environ **79,2 ms**, peut correspondre à un **recouvrement partiel** entre calcul et échanges. Je reste prudente : c'est une estimation à partir d'un modèle simple, pas une mesure directe du temps réseau pendant le backward, qui répartit les échanges en plusieurs buckets.

### 4. Effet de la compression BF16 des gradients

Avec `--bf16-hook`, je passe de **868,0 à 463,4 ms** par pas, et le débit monte de **147,5 à 276,2 images/s**, soit **1,87 fois plus**. Les gradients circulent en BF16 plutôt qu'en FP32, ce qui réduit approximativement de moitié leur volume. Les calculs du modèle sont déjà en BF16 dans les deux essais ; ce que je change ici, c'est surtout la communication. Je n'ai pas mesuré la convergence sur un entraînement long, donc je ne peux pas dire si cette compression aurait un effet sur la qualité finale du modèle.

### 5. Effet de l'accumulation et limites du modèle d'Amdahl

J'ai ensuite regardé ce qui se passe lorsque j'accumule huit micro-batchs avant de mettre à jour les poids. Une L4 prend **1 056,6 ms** pour un pas d'optimiseur ; deux L4 avec compression BF16 prennent **1 378,3 ms**, mais traitent **1 024 images au lieu de 512**. Le pas est plus long, pourtant le débit global passe à **742,9 images/s**.

Pour comprendre cet écart, je suppose que transmettre les gradients en BF16 coûte environ la moitié du temps FP32, soit **808,1 / 2 ≈ 404,1 ms**. Avec le résultat `l4-x2-bf16hook`, j'estime un recouvrement d'environ **139,1 + 404,1 − 463,4 = 79,8 ms**. En reprenant cette estimation pour huit micro-batchs, j'obtiens :

$$
T_2(8)\simeq 8\times139{,}1+404{,}1-79{,}8=1\,437{,}1\ \text{ms}
$$

J'ai mesuré **1 378,3 ms**, soit une valeur assez proche de l'estimation. Si je remplace le calcul théorique par le temps **réellement mesuré** sur une L4 avec accumulation (**1 056,6 ms**), la prédiction devient **1 380,9 ms**. Ce résultat suggère que le coût de communication est mieux amorti, même si le modèle reste approximatif. Je ne peux pas appliquer directement la loi d'Amdahl comme pour une charge fixe : ici, le batch effectif et la fréquence des synchronisations changent aussi.

### 6. Dans quels cas le multi-nœuds devient-il rentable ?

Avec ce réseau, je ne choisirais pas le DDP classique pour ce ResNet-50 : deux L4 atteignent seulement **0,32 fois** le débit d'une seule. La compression BF16 améliore le résultat, mais reste à **0,60 fois** la référence. C'est seulement avec l'accumulation ×8 et le hook BF16 que j'obtiens un gain : **1,53 fois** le débit d'une L4 avec accumulation. J'en retiens que deux GPU deviennent utiles s'ils peuvent calculer suffisamment longtemps entre les synchronisations. En contrepartie, je change le batch effectif et la précision des gradients échangés.

### 7. Batch effectif et learning rate

Sans accumulation, j'ai un batch effectif de **2 × 64 = 128** images sur deux L4. Avec huit micro-batchs, il passe à **2 × 64 × 8 = 1 024** images, contre **512** sur une seule L4 avec la même accumulation. Cela signifie aussi moins de mises à jour des poids pour une même quantité d'images. Pour le learning rate, je pourrais tester une mise à l'échelle linéaire avec SGD, mais je ne multiplierais pas automatiquement celui d'AdamW par huit : je préférerais vérifier la convergence, éventuellement avec une courte phase de warm-up.

### 8. Graines, `sampler.set_epoch` et `no_sync`

Pour pouvoir comparer les essais, je fixe les graines aléatoires, tout en gardant des données différentes selon les processus. Avec un `DistributedSampler` sur de vraies images, j'utiliserais `sampler.set_epoch(epoch)` pour renouveler la permutation à chaque époque. Et pendant l'accumulation, `model.no_sync()` évite d'échanger les gradients après chaque micro-batch intermédiaire. Sans cette précaution, le réseau resterait sollicité trop souvent et l'intérêt de l'accumulation serait fortement réduit. Dans ces essais, les données étaient synthétiques : je décris donc aussi ce que je ferais dans un entraînement complet.

---

## Exercice 5 — Quantification INT8 pour l'inférence CPU

Pour cette dernière partie, j'ai repris mon propre checkpoint `best.pth`, sauvegardé après les deux époques de fine-tuning. J'ai évalué les variantes sur **500 images de validation**, avec un **batch de 1**. J'ai séparé le premier appel, parfois long à cause de la compilation, des latences CPU mesurées ensuite, après chauffe.

### 1. Comparaison des variantes (4 threads, calibration 200)

| Variante | Taille des poids (Mo) | Latence (ms) | Premier appel (s) | Top-1 |
|---|---:|---:|---:|---:|
| FP32 eager | 94,3 | 38,10 | 0,1 | 99,4 % |
| FP32 compilé | 94,3 | 21,39 | 22,8 | 99,4 % |
| BF16 compilé | 47,2 | 17,51 | 5,7 | 99,4 % |
| **INT8 compilé** | **23,9** | **11,29** | **4,7** | **99,4 %** |

![Latences CPU](images/fig09_quant_latence.png)

### 2. Pourquoi la taille n'est-elle pas divisée exactement par quatre ?

$$
\frac{94{,}3}{23{,}9}=\mathbf{3{,}95}
$$

La taille est presque divisée par quatre, mais pas tout à fait. Certains éléments, comme les biais, les échelles de quantification ou les parties non quantifiées, ne sont pas stockés en INT8. J'ai également retenu qu'il vaut mieux mesurer les **poids réellement utilisés** par le modèle converti : son `state_dict` peut encore contenir des tenseurs FP32 qui ne servent plus au calcul. C'est pour cette raison que j'utilise la mesure `weights_mb` plutôt que la taille brute du `state_dict`.

![Taille des variantes](images/fig10_quant_taille.png)

### 3. Gain en latence et caractéristiques CPU

Le passage de FP32 compilé à INT8 compilé fait descendre la latence de **21,39 à 11,29 ms**. J'obtiens donc un gain de **1,89 fois**, soit **47,2 % de temps en moins** par image. En prenant FP32 sans compilation (**38,10 ms**), le gain serait de **3,37 fois**, mais je préfère comparer les deux versions compilées pour ne pas mélanger le gain lié à la compilation et celui lié à la quantification.

J'ai relevé le drapeau CPU `avx512_vnni`, adapté à certaines opérations sur entiers, ainsi que `avx512f` et `avx512_bf16`. Ces instructions peuvent contribuer aux bons résultats en INT8. Je n'ai en revanche **pas relevé de drapeau AMX** lors du contrôle de l'environnement, donc je ne lui attribue pas le gain sans preuve supplémentaire.

### 4. Précision, accord avec FP32 et calibration

| Variante INT8 | Images de calibration | Top-1 | Accord avec FP32 | Écart moyen des logits |
|---|---:|---:|---:|---:|
| `calib200` | 200 | **99,4 %** | **99,8 %** | 0,0906 |
| `calib10` | 10 | **99,4 %** | **99,8 %** | 0,0818 |

Dans les deux calibrations, je conserve **497 bonnes prédictions sur 500**, soit **99,4 %**. Pourtant, l'accord avec FP32 vaut **99,8 %** : il y a donc **une image sur 500** pour laquelle la classe prédite est différente. Cette mesure m'a intéressée, car elle montre qu'avoir exactement le même top-1 ne signifie pas obtenir les mêmes prédictions.

Je pensais qu'une calibration sur 200 images serait forcément plus proche du FP32. Or, dans ces mesures, l'écart moyen des logits est légèrement **plus faible avec 10 images**. Je ne peux pas en conclure que dix images suffisent toujours ; je constate seulement que la calibration sur 200 images n'a pas apporté de gain visible ici. Ce n'est pas seulement le nombre d'images qui compte, mais aussi leur représentativité. Pour être plus sûre, je referais l'essai avec d'autres échantillons de calibration.

### 5. Un thread contre quatre threads

| Variante | Latence avec 1 thread | Latence avec 4 threads | Accélération |
|---|---:|---:|---:|
| FP32 compilé | 72,79 ms | 21,39 ms | **3,40×** |
| INT8 compilé | 21,29 ms | 11,29 ms | **1,89×** |

![Influence des threads](images/fig11_quant_threads.png)

Avec quatre threads, les deux variantes sont plus rapides, mais je n'obtiens pas un facteur quatre. L'INT8 passe de **21,29 à 11,29 ms**, alors que le FP32 compilé passe de **72,79 à 21,39 ms**. Je suppose qu'une partie du coût ne se parallélise pas aussi bien, et que les accès mémoire jouent aussi un rôle. Pour un déploiement, je ne fixerais donc pas automatiquement quatre threads : je testerais ce réglage sur la machine cible.

### 6. Pourquoi la quantification dynamique aiderait peu ResNet-50

La quantification dynamique classique est surtout intéressante pour les couches `Linear`. Dans ResNet-50, l'essentiel du calcul vient des **convolutions** ; quantifier uniquement la dernière couche linéaire ne changerait donc pas beaucoup la latence. Pour ce modèle, la quantification statique est plus adaptée, car elle permet aussi de travailler en INT8 sur les convolutions et leurs activations.

---

## Bilan final — Choix des configurations

### 1. Synthèse des mesures principales

| Cas | Matériel | Données | Débit (images/s) | Pic mémoire (Go) | Temps d'époque |
|---|---|---|---:|---:|---|
| Référence FP32 | H100 NVL entier | Synthétiques | 723,7 | 5,93 | — |
| Référence FP32 | H100 NVL entier | Raw, 3 workers | 708,6 | 5,93 | 24,3 s |
| BF16 + `channels_last` | H100 NVL entier | Synthétiques | 2 645,8 | 3,29 | — |
| BF16 + `channels_last` + `compile` | H100 NVL entier | Synthétiques | **3 872,0** | **3,07** | — |
| BF16 + CL + `compile` | H100 NVL entier | Raw, 3 workers | **3 988,2** | 3,08 | — |
| Fine-tuning optimisé, époque 2 | H100 NVL entier | Images réelles | 1 393 | — | **9,2 s** |
| DDP classique | 2 L4 entières / 2 nœuds | Synthétiques | 147,5 | — | — |
| DDP, accum. ×8 et hook BF16 | 2 L4 entières / 2 nœuds | Synthétiques | **742,9** | — | — |
| Inférence INT8, 4 threads | CPU | Validation, batch 1 | — | — | **11,29 ms/image** |

J'ai laissé un tiret lorsque la mesure n'a pas été enregistrée. Je préfère ne pas remplir ces cases avec des chiffres estimés qui pourraient passer pour des résultats expérimentaux. Je ne compare pas non plus directement les débits des H100 et des L4 sans rappeler que les GPU et les conditions de mesure sont différents.

### 2. Pourquoi les deux L4 ne donnent pas un gain idéal

Dans mes essais DDP, le problème principal n'est pas le chargement : j'utilise des **données synthétiques**. Ce sont plutôt les échanges de gradients qui ralentissent l'entraînement, avec un `all-reduce` de **102 Mo en 876,9 ms** sur le réseau Socket. La rétropropagation peut masquer une partie de ce coût, mais pas suffisamment dans le cas classique. Quand je réduis les échanges avec le hook BF16 et que j'accumule les gradients, le débit passe de **147,5 à 742,9 images/s**. Je ne présente toutefois pas ce rapport comme un gain à batch identique : le batch effectif change aussi.

### 3. Configuration que je retiendrais

Si je devais refaire un entraînement plus long sur le **H100 NVL entier**, je partirais sur **BF16 avec `channels_last`**, **trois workers** et `pin_memory=True`. J'activerais `torch.compile` seulement si le nombre d'itérations est suffisant, ou si je peux profiter d'un cache existant. Le débit synthétique final est **5,35 fois** celui du FP32, mais mes deux époques montrent qu'un excellent débit une fois compilé ne garantit pas un temps total plus court sur un entraînement très bref.

Pour les images, je garderais plutôt `raw` lorsque trois workers sont disponibles : `small` aide beaucoup avec un seul worker, mais n'apporte pas de gain net avec trois workers dans mes résultats FP32. En plus, le redimensionnement préalable peut modifier légèrement les images. Pour le multi-nœuds sur **deux L4**, j'éviterais le DDP classique dans ces conditions réseau ; si j'avais besoin des deux GPU, je choisirais plutôt l'accumulation avec compression BF16, en vérifiant ensuite son effet sur la convergence.

Pour l'**inférence CPU**, je retiendrais **INT8 compilé avec quatre threads** : les poids occupent **23,9 Mo**, la latence est de **11,29 ms par image** et je garde **99,4 % de top-1** sur les 500 images de validation. Je vérifierais quand même l'accord avec FP32 sur un ensemble de test plus large avant un déploiement réel.

### Conclusion personnelle

Ce qui m'a le plus marquée, c'est que la limite change selon ce que j'optimise. En FP32, trois workers suffisent presque à atteindre le débit du calcul seul. Dès que je passe au BF16 et à la compilation, un seul worker devient clairement insuffisant. Sur les deux L4, c'est le réseau qui ralentit tout, alors que les données ne sont même pas lues depuis le disque. À l'inverse, pour l'inférence sur CPU, l'INT8 apporte un gain très concret sans perte de précision top-1 visible sur mes 500 images. Après ces essais, je retiens surtout qu'il faut **mesurer avant de choisir une optimisation** : la meilleure solution dépend de ce qui prend réellement du temps dans l'exécution.

---

## Figures, fichiers et reproductibilité

J'ai généré les figures **01 à 11** avec le script `generer_graphiques.py`, en utilisant les fichiers `results_*.csv` et les résultats de l'entraînement. Les graphiques sont enregistrés dans le dossier `images/`.

Il me reste une vérification visuelle pour le profilage : ouvrir `traces/raw-w3.json` et `traces/small-w3.json` dans [Perfetto](https://ui.perfetto.dev/), observer le flux CUDA et les événements du DataLoader, puis placer mes deux captures dans `images/raw-w3.png` et `images/small-w3.png`. Les emplacements sont déjà prévus dans la partie correspondante du rapport. Je n'ajouterai pas les traces JSON volumineuses au dépôt Git.

Je conserve avec le rapport les scripts Python et Slurm, les fichiers `results_bench.csv`, `results_maxbatch.csv`, `results_train.csv`, `results_ddp.csv`, `results_quant.csv` et les figures PNG. Je garde `best.pth` localement pour pouvoir refaire les essais de quantification, mais **je ne le mets pas sur Git**, car il est volumineux.
