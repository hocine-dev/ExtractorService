# ExtractorService

## 1. Présentation du projet

ExtractorService est un microservice d'extraction de documents basé sur
l'intelligence artificielle, développé dans le cadre du projet SmartLogiLab
en collaboration avec SOGET.

Il permet d'extraire automatiquement le contenu des documents PDF et des
images (JPG, JPEG, PNG) en utilisant le modèle PaddleOCR-VL.

Le service restitue le contenu extrait dans un fichier Markdown unique,
en conservant les textes, la structure des tableaux, les images et
l'ordre de lecture des différentes parties du document.

L'objectif est de fournir une extraction brute, sans correction,
interprétation ou traitement métier des données, afin de permettre
leur exploitation par des applications externes.

Le microservice est accessible via une API REST et disponible sous
deux versions Docker (CPU et GPU), entièrement autonomes et capables
de fonctionner sans connexion Internet.

## 2. Fonctionnalités principales

- **Formats supportés :** PDF, JPG, JPEG et PNG.

- **Préparation des documents :** récupération des images originales
  des PDF scannés lorsque cela est possible, ou conversion des pages
  PDF en images.

- **Découpage adaptatif :** division des images en régions avec
  chevauchement afin de faciliter la reconnaissance des caractères
  et de limiter les pertes d'informations.

- **Analyse de la structure :** détection des différents éléments
  du document (titres, textes, tableaux et images).

- **Relecture sélective :** analyse complémentaire des régions
  suspectes afin de récupérer les informations éventuellement
  oubliées lors de la première extraction.

- **Optimisation de l'attention visuelle :** réduction du pic de
  consommation de mémoire GPU tout en conservant le contexte
  visuel de la région traitée.

- **Parallélisation CPU :** traitement simultané de plusieurs
  régions pour réduire le temps d'extraction.

- **Gestion de la mémoire GPU :** possibilité de conserver le modèle
  chargé en mémoire entre plusieurs extractions ou de libérer
  les ressources après chaque traitement.

- **Consolidation des résultats :** génération d'un fichier Markdown
  unique accompagné des images extraites, dans une archive ZIP.

- **Gestion des erreurs :** messages explicites et codes HTTP
  adaptés aux différentes causes d'échec.

- **Fonctionnement hors ligne :** intégration de l'ensemble des
  dépendances et des modèles d'intelligence artificielle dans
  les images Docker, sans téléchargement au démarrage.

## 3. Architecture du projet

Le microservice repose sur une architecture modulaire permettant
de séparer les différentes étapes du processus d'extraction.

### 3.1. Composants principaux

| Composant | Rôle |
|---|---|
| `main.py` | Gestion de l'API REST, validation des requêtes et génération de l'archive ZIP. |
| `runner.py` | Gestion de l'exécution du processus OCR et du délai maximal de traitement. |
| `worker.py` | Coordination des différentes étapes du processus d'extraction. |
| `engine.py` | Initialisation et configuration du moteur PaddleOCR-VL. |
| `pdf.py` | Conversion des pages PDF en images et récupération des images originales lorsque cela est possible. |
| `regions.py` | Découpage et redimensionnement des images en régions avec chevauchement. |
| `recovery.py` | Relecture sélective et récupération des informations éventuellement manquantes. |
| `attention.py` | Optimisation du calcul de l'attention visuelle par blocs successifs afin de réduire la consommation de VRAM tout en conservant le contexte visuel. |
| `errors.py` | Centralisation, classification et gestion des erreurs. |
| `formats.py` | Définition des formats supportés et de leurs signatures binaires. |

### 3.2. Processus d'extraction

1. Réception et validation du document via l'API REST.
2. Conversion des pages en images si le document est un PDF.
3. Découpage des images en régions avec chevauchement.
4. Détection de la structure de chaque région.
5. Extraction des textes, tableaux et images.
6. Relecture sélective des régions suspectes.
7. Consolidation des résultats dans un fichier Markdown unique.
8. Création et transmission de l'archive ZIP.
9. Suppression des fichiers temporaires.

### 3.3. Schéma de fonctionnement

```mermaid
flowchart TD
    A[Document PDF ou image] --> B[API REST - Validation]
    B --> C{Document PDF ?}
    C -->|Oui| D[Conversion en images]
    C -->|Non| E[Découpage en régions]
    D --> E
    E --> F[PP-DocLayoutV3 - Détection et classification des blocs]
    F --> G[PaddleOCR-VL-1.6 - Extraction du contenu des blocs]
    G --> H{Régions suspectes ?}
    H -->|Oui| I[Relecture sélective]
    H -->|Non| J[Consolidation des résultats]
    I --> J
    J --> K[Génération du Markdown]
    K --> L[Création de l'archive ZIP]
    L --> M[Réponse HTTP]
```
## 4. Technologies utilisées

| Technologie | Rôle |
|---|---|
| Python 3.11 | Langage principal de développement du microservice. |
| FastAPI | Développement de l'API REST. |
| Uvicorn | Serveur d'exécution de l'API REST. |
| PaddlePaddle | Framework d'intelligence artificielle pour l'exécution des modèles. |
| PaddleOCR | Moteur de reconnaissance optique de caractères et d'analyse documentaire. |
| PaddleX | Intégration, configuration et exécution des pipelines d'intelligence artificielle. |
| PP-DocLayoutV3 | Détection, localisation et classification des éléments du document. |
| PaddleOCR-VL-1.6 | Reconnaissance du contenu des documents et reconstruction des tableaux. |
| PyMuPDF | Lecture et conversion des documents PDF en images. |
| Pillow | Manipulation, découpage et redimensionnement des images. |
| NumPy | Manipulation des données numériques et des matrices d'images. |
| Multiprocessing | Parallélisation du traitement des régions sur CPU. |
| NVIDIA CUDA | Accélération des calculs sur GPU NVIDIA. |
| NVIDIA cuDNN | Optimisation des opérations des réseaux de neurones sur GPU. |
| Docker | Conteneurisation et déploiement autonome du microservice. |
| Markdown / HTML | Restitution des textes, des images et de la structure des tableaux. |

## 5. Prérequis techniques

### 5.1. Prérequis logiciels

- Docker Engine.
- Docker Compose (facultatif).
- Un système compatible avec les conteneurs Linux.

Aucune installation locale de Python, PaddlePaddle ou PaddleOCR
n'est nécessaire. L'ensemble des dépendances et des modèles est
intégré directement dans les images Docker.

### 5.2. Version CPU

| Ressource | Configuration recommandée |
|---|---|
| Processeur | 8 cœurs ou plus |
| Mémoire RAM | 16 Go minimum, 32 Go recommandés pour le traitement parallèle |
| GPU | Non nécessaire |
| Docker | Obligatoire |

Le nombre de processus parallèles peut être configuré en fonction
des ressources matérielles disponibles.

### 5.3. Version GPU

| Ressource | Configuration recommandée |
|---|---|
| Processeur | 4 cœurs ou plus |
| Mémoire RAM | 16 Go ou plus |
| Carte graphique | NVIDIA compatible CUDA |
| Mémoire VRAM | 8 Go pour les documents courants, 16 à 32 Go recommandés |
| Environnement CUDA du conteneur | CUDA 12.6 |
| Pilote NVIDIA | Compatible avec CUDA 12.6 |
| NVIDIA Container Toolkit | Obligatoire |
| Docker | Obligatoire |

## 6. Installation et démarrage du microservice

Les deux versions du microservice sont disponibles sur Docker Hub :

https://hub.docker.com/r/hocineham/extractorservice

| Version | Image Docker | Taille compressée approximative |
|---|---|---|
| CPU | `hocineham/extractorservice:1.0.0-cpu` | 2,31 Go |
| GPU | `hocineham/extractorservice:1.0.0-gpu` | 8,13 Go |

Aucune compilation ni installation manuelle des dépendances
n'est nécessaire.

### 6.2. Installation de la version CPU

Télécharger l'image :

```bash
docker pull hocineham/extractorservice:1.0.0-cpu
```

Démarrer le microservice :

```bash
docker run -d \
  --name extractorservice-cpu \
  -p 8000:8000 \
  hocineham/extractorservice:1.0.0-cpu
```

### 6.3. Installation de la version GPU

Télécharger l'image :

```bash
docker pull hocineham/extractorservice:1.0.0-gpu
```

Démarrer le microservice :

```bash
docker run -d \
  --gpus all \
  --name extractorservice-gpu \
  -p 8000:8000 \
  hocineham/extractorservice:1.0.0-gpu
```

### 6.4. Vérification du fonctionnement

Vérifier que le conteneur est en cours d'exécution :

```bash
docker ps
```

Vérifier la disponibilité du microservice :

```bash
curl http://localhost:8000/health
```

La documentation interactive de l'API est accessible à l'adresse :

http://localhost:8000/docs

### 6.5. Consultation des logs

Version CPU :

```bash
docker logs -f extractorservice-cpu
```

Version GPU :

```bash
docker logs -f extractorservice-gpu
```

### 6.6. Arrêt du microservice

Version CPU :

```bash
docker stop extractorservice-cpu
```

Version GPU :

```bash
docker stop extractorservice-gpu
```

### 6.7. Redémarrage du microservice

Version CPU :

```bash
docker start extractorservice-cpu
```

Version GPU :

```bash
docker start extractorservice-gpu
```

### 6.8. Remarques

- Les deux versions utilisent le port 8000 par défaut.
- Pour exécuter les deux versions simultanément, il est nécessaire
  de leur attribuer des ports différents sur la machine hôte.
- Les dépendances et les modèles IA sont déjà intégrés aux images.
- Aucune reconstruction des images Docker n'est nécessaire.

## 7. Configuration du microservice

Le comportement du microservice peut être configuré à l'aide
de variables d'environnement transmises lors du démarrage
du conteneur Docker.

### 7.1. Variables d'environnement

| Variable | Version | Valeur par défaut | Description |
|---|---|---|---|
| `OCR_CPU_WORKERS` | CPU | `1` | Nombre de processus utilisés pour traiter les régions en parallèle. |
| `OCR_GPU_KEEP_LOADED` | GPU | `0` | Permet de conserver le modèle chargé en mémoire GPU entre plusieurs extractions. |

### 7.2. Configuration CPU

La version CPU permet de traiter plusieurs régions en parallèle
afin de réduire le temps d'extraction.

| Valeur | Comportement |
|---|---|
| `OCR_CPU_WORKERS=1` | Traitement séquentiel des régions. |
| `OCR_CPU_WORKERS=2` | Traitement parallèle avec deux processus. |
| `OCR_CPU_WORKERS=4` | Traitement parallèle avec quatre processus. |

Exemple de démarrage avec quatre processus :

```bash
docker run -d \
  --name extractorservice-cpu \
  -e OCR_CPU_WORKERS=4 \
  -p 8000:8000 \
  hocineham/extractorservice:1.0.0-cpu
```

L'augmentation du nombre de processus peut réduire le temps
d'extraction, mais augmente potentiellement la consommation
de mémoire RAM.

Cette valeur doit être adaptée aux ressources matérielles
disponibles.

### 7.3. Configuration GPU

La version GPU propose deux modes de gestion de la mémoire vidéo.

| Valeur | Comportement |
|---|---|
| `OCR_GPU_KEEP_LOADED=0` | Libération des ressources GPU après chaque extraction. |
| `OCR_GPU_KEEP_LOADED=1` | Conservation du modèle en mémoire GPU entre les extractions. |

#### Mode avec libération de la mémoire GPU

```bash
docker run -d \
  --gpus all \
  --name extractorservice-gpu \
  -e OCR_GPU_KEEP_LOADED=0 \
  -p 8000:8000 \
  hocineham/extractorservice:1.0.0-gpu
```

Ce mode est recommandé lorsque le GPU est partagé avec
d'autres applications ou lorsque les extractions sont occasionnelles.

#### Mode avec conservation du modèle en mémoire GPU

```bash
docker run -d \
  --gpus all \
  --name extractorservice-gpu \
  -e OCR_GPU_KEEP_LOADED=1 \
  -p 8000:8000 \
  hocineham/extractorservice:1.0.0-gpu
```

Ce mode évite de recharger le modèle à chaque extraction
et permet ainsi de réduire le temps de traitement des
documents suivants.

Il est recommandé lorsque le GPU est principalement dédié
au microservice et que les extractions sont fréquentes.

### 7.4. Limites de traitement

| Paramètre | Valeur |
|---|---|
| Taille maximale d'un document | 50 Mio |
| Résolution de conversion PDF par défaut | 120 DPI |
| Hauteur de bande initiale | 130 pixels |
| Marge de chevauchement de chaque côté | 5 pixels |
| Facteur d'agrandissement cible | 3 |

Les paramètres de découpage et de redimensionnement sont
automatiquement adaptés aux dimensions de l'image.

## 8. Documentation de l'API REST

Le microservice expose une API REST permettant de vérifier
sa disponibilité et d'effectuer des extractions documentaires.

### 8.1. Endpoints disponibles

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/health` | Vérification de la disponibilité du microservice. |
| POST | `/extract` | Extraction du contenu d'un document. |

### 8.2. Vérification de la disponibilité

**Endpoint :** `GET /health`

Cet endpoint permet de vérifier que le microservice est
accessible et en cours d'exécution.

Exemple de requête :

```bash
curl -X GET http://localhost:8000/health
```

En cas de succès, le service retourne une réponse JSON
avec un statut HTTP 200.

### 8.3. Extraction d'un document

**Endpoint :** `POST /extract`

**Content-Type :** `multipart/form-data`

#### Paramètres

| Paramètre | Type | Obligatoire | Description |
|---|---|---|---|
| `file` | Fichier | Oui | Document PDF, JPG, JPEG ou PNG à traiter. |

La taille maximale autorisée est de 50 Mio par fichier.

#### Exemple d'extraction d'un PDF

```bash
curl -X POST http://localhost:8000/extract \
  -F "file=@document.pdf" \
  -o extraction.zip
```

#### Exemple d'extraction d'une image

```bash
curl -X POST http://localhost:8000/extract \
  -F "file=@document.jpg" \
  -o extraction.zip
```

### 8.4. Réponse en cas de succès

- Statut HTTP : `200 OK`
- Content-Type : `application/zip`
- Nom du fichier : `extraction.zip`

L'archive ZIP contient un fichier Markdown unique regroupant
le contenu extrait du document ainsi que les images associées.

Exemple de structure :

```text
extraction.zip
├── document.md
└── regions/
    ├── page_0001_region_001/
    │   └── imgs/
    │       └── image_001.jpg
    └── page_0001_region_003/
        └── imgs/
            └── image_002.jpg
```

Les tableaux sont conservés au format HTML dans le fichier
Markdown afin de préserver leur structure.

Les chemins vers les images sont relatifs au fichier Markdown.

Les fichiers intermédiaires utilisés pendant l'extraction
ne sont pas inclus dans l'archive retournée.

### 8.5. Réponse en cas d'erreur

En cas d'échec, le microservice retourne une réponse JSON
contenant un message explicatif et un statut HTTP adapté.

Exemple :

```json
{
  "detail": "Ce PDF est protégé par un mot de passe."
}
```

### 8.6. Documentation interactive

FastAPI fournit automatiquement une documentation interactive
permettant de consulter et de tester les endpoints.

| Documentation | URL |
|---|---|
| Swagger UI | http://localhost:8000/docs |
| ReDoc | http://localhost:8000/redoc |
| OpenAPI | http://localhost:8000/openapi.json |

### 8.7. Comportement des requêtes

Le processus d'extraction est synchrone du point de vue du client.
La réponse HTTP est retournée lorsque le traitement du document
est terminé.

Le temps de traitement dépend notamment :

- Du nombre de pages du document.
- De la résolution des images.
- De la complexité du contenu.
- Du nombre de régions à traiter.
- Des ressources matérielles disponibles.
- De la configuration CPU ou GPU.
- Des éventuelles opérations de relecture sélective.
## 9. Gestion des erreurs et codes HTTP

Le microservice dispose d'un mécanisme centralisé de gestion
des erreurs permettant d'identifier les causes d'échec et
de retourner des messages explicites au client.

### 9.1. Codes HTTP

| Code HTTP | Signification | Causes possibles |
|---|---|---|
| `200` | OK | Extraction réalisée avec succès. |
| `413` | Payload Too Large | Fichier trop volumineux ou image dépassant les dimensions autorisées. |
| `422` | Unprocessable Entity | PDF protégé, vide ou invalide, image endommagée ou absence de résultat OCR. |
| `500` | Internal Server Error | Erreur interne lors de l'extraction, du découpage, de la relecture ou de la génération des résultats. |
| `503` | Service Unavailable | Modèle indisponible, erreur d'initialisation, manque de RAM ou de VRAM, processus interrompu ou périphérique indisponible. |
| `504` | Gateway Timeout | Dépassement du délai maximal de traitement autorisé. |
| `507` | Insufficient Storage | Espace disque insuffisant. |

### 9.2. Format des réponses d'erreur

Les erreurs sont retournées au format JSON avec un statut
HTTP adapté à la nature du problème.

Exemple pour un PDF protégé par un mot de passe :

```json
{
  "detail": "Ce PDF est protégé par un mot de passe."
}
```

### 9.3. Catégories d'erreurs

| Catégorie | Erreurs prises en charge |
|---|---|
| Document | PDF protégé, PDF vide, PDF invalide, image invalide ou trop volumineuse. |
| Modèles IA | Modèle absent ou échec de son initialisation. |
| Ressources matérielles | Mémoire RAM insuffisante, mémoire VRAM insuffisante ou périphérique indisponible. |
| Stockage | Espace disque insuffisant. |
| Exécution | Dépassement du délai maximal ou interruption du processus OCR. |
| Extraction | Erreur OCR, absence de résultat, erreur de conversion PDF, de découpage ou de relecture. |
| Génération des résultats | Markdown absent, erreur d'assemblage ou de création de l'archive ZIP. |
| Téléversement | Erreur lors de l'enregistrement du document reçu. |

### 9.4. Diagnostic et résolution des erreurs

| Problème | Solution recommandée |
|---|---|
| PDF protégé | Retirer la protection avant l'envoi. |
| Document invalide | Vérifier l'intégrité et le format du fichier. |
| Fichier trop volumineux | Réduire sa taille ou le diviser en plusieurs documents. |
| RAM insuffisante | Réduire le nombre de processus CPU parallèles ou augmenter la RAM disponible. |
| VRAM insuffisante | Libérer la mémoire GPU ou utiliser un GPU disposant de davantage de VRAM. |
| Espace disque insuffisant | Libérer de l'espace disque. |
| Délai maximal dépassé | Adapter la configuration du délai de traitement si nécessaire. |
| Erreur interne | Consulter les logs du conteneur Docker. |

### 9.5. Consultation des informations de diagnostic

Les informations techniques sont accessibles dans les logs
du conteneur Docker.

Pour la version CPU :

```bash
docker logs -f extractorservice-cpu
```

Pour la version GPU :

```bash
docker logs -f extractorservice-gpu
```

La gestion centralisée des erreurs permet de faciliter
l'intégration du microservice dans des applications externes,
de simplifier le diagnostic des problèmes et de fournir
des messages compréhensibles aux utilisateurs.

## 10. Performances et optimisation

Le microservice intègre plusieurs mécanismes d'optimisation
afin de réduire le temps d'extraction et la consommation
des ressources matérielles.

### 10.1. Optimisation du traitement CPU

La version CPU permet de traiter plusieurs régions en parallèle
à l'aide de plusieurs processus.

Le nombre de processus est configurable via la variable
d'environnement `OCR_CPU_WORKERS`.

Cette parallélisation permet de mieux exploiter les ressources
du processeur tout en préservant l'ordre des régions dans
le document Markdown final.

### 10.2. Optimisation du traitement GPU

La version GPU utilise CUDA pour accélérer les calculs
des modèles d'intelligence artificielle.

Plusieurs optimisations sont intégrées :

- Calcul de l'attention visuelle par blocs successifs afin
  de réduire le pic de consommation de VRAM.
- Traitement des régions directement en mémoire afin de
  limiter les opérations de lecture et d'écriture sur disque.
- Possibilité de conserver le modèle chargé en mémoire GPU
  entre plusieurs extractions.
- Réutilisation du modèle pendant le traitement du document.

### 10.3. Optimisation du traitement des documents

Les deux versions bénéficient également des optimisations
suivantes :

- Récupération directe des images originales des PDF scannés
  lorsque cela est possible.
- Adaptation du découpage et du redimensionnement aux
  dimensions des images.
- Relecture limitée aux régions nécessitant une vérification
  complémentaire.
- Assemblage progressif des résultats Markdown.
- Suppression des fichiers temporaires après le traitement.

### 10.4. Facteurs influençant les performances

Le temps d'extraction et la consommation de mémoire dépendent
de plusieurs facteurs :

- Nombre de pages du document.
- Dimensions et résolution des images.
- Nombre de régions générées.
- Complexité des textes et des tableaux.
- Nombre de régions nécessitant une relecture.
- Puissance du processeur et de la carte graphique.
- Quantité de RAM et de VRAM disponibles.
- Nombre de processus CPU parallèles.
- Conservation ou non du modèle en mémoire GPU.

### 10.5. Surveillance des ressources

La consommation des ressources du conteneur peut être
surveillée à l'aide de la commande suivante :

```bash
docker stats
```

Pour la version GPU, la consommation de mémoire vidéo
et l'utilisation du GPU peuvent être surveillées avec :

```bash
watch -n 1 nvidia-smi
```
## 11. Limitations connues

### 11.1. Qualité de la reconnaissance OCR

L'extraction repose sur des modèles d'intelligence artificielle.
Par conséquent, une reconnaissance parfaite du contenu ne peut
pas être garantie.

La qualité des résultats peut être affectée par :

- Une résolution insuffisante des documents.
- Des images floues ou mal contrastées.
- Des caractères de très petite taille.
- Des textes manuscrits.
- Des documents dégradés ou partiellement illisibles.
- Des mises en page particulièrement complexes.

Le modèle peut également produire des erreurs de reconnaissance,
des omissions ou des hallucinations.

### 11.2. Découpage en régions

Le découpage des images permet de limiter la consommation
de mémoire et d'améliorer la lisibilité des caractères.

Cependant, certains éléments peuvent être répartis entre
plusieurs régions, notamment les tableaux de grande taille
et les paragraphes.

Le chevauchement des régions et la relecture sélective
permettent de limiter les pertes d'informations, sans
garantir leur récupération complète.

### 11.3. Tableaux complexes

Les tableaux présentant des cellules fusionnées, des structures
irrégulières ou s'étendant sur plusieurs régions ou pages
peuvent être partiellement ou incorrectement reconstruits.

### 11.4. Ressources matérielles

La capacité de traitement dépend directement des ressources
matérielles disponibles.

- La version CPU peut nécessiter un temps de traitement important.
- La parallélisation CPU peut augmenter la consommation de RAM.
- La version GPU reste limitée par la quantité de VRAM disponible.
- Les documents volumineux peuvent nécessiter davantage
  d'espace disque temporaire.

Les optimisations intégrées réduisent ces contraintes,
sans les supprimer totalement.

### 11.5. Traitement synchrone

L'API retourne les résultats uniquement lorsque l'extraction
du document est terminée.

Le client doit maintenir la connexion HTTP pendant toute
la durée du traitement et adapter ses propres délais
d'attente en conséquence.

### 11.6. Absence de traitement métier

Le microservice fournit uniquement le contenu brut extrait.

Il ne réalise pas :

- De correction automatique du texte.
- De validation sémantique des informations.
- D'interprétation métier des données.
- De transformation vers un schéma JSON métier.
- De vérification de l'exactitude des informations extraites.

Ces traitements relèvent des applications clientes
utilisant le microservice.

## 12. Sécurité et confidentialité des données

### 12.1. Traitement local et fonctionnement hors ligne

L'ensemble des traitements est réalisé localement dans
le conteneur Docker.

Les documents transmis au microservice ne sont envoyés
vers aucun service externe.

Les modèles d'intelligence artificielle et les dépendances
sont intégrés directement dans les images Docker, permettant
un fonctionnement sans connexion Internet.

### 12.2. Validation des fichiers entrants

Avant chaque extraction, le microservice effectue plusieurs
vérifications :

- Vérification de l'extension du fichier.
- Vérification de la signature binaire du fichier.
- Vérification de la taille maximale autorisée.
- Vérification de la validité du document.
- Détection des PDF protégés par un mot de passe.
- Détection des images dépassant les limites autorisées.

Ces vérifications permettent de rejeter les fichiers
invalides avant leur traitement par le moteur OCR.

### 12.3. Isolation des traitements

Chaque demande d'extraction dispose de son propre répertoire
temporaire.

Les fichiers sources, les régions et les résultats
intermédiaires sont ainsi séparés entre les différentes
demandes d'extraction.

### 12.4. Gestion des données temporaires

Les documents reçus et les résultats intermédiaires sont
stockés temporairement pendant le traitement.

Les fichiers temporaires sont supprimés après la transmission
des résultats ou en cas d'erreur prise en charge par le service.

Le microservice ne dispose pas de base de données et
n'assure pas de stockage permanent des documents traités.