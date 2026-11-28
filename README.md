# MaintiDoc

MaintiDoc interroge un PDF à la fois depuis une interface Streamlit locale. La version livrée couvre l’activité RAG multimodale demandée. Elle fournit une aide documentaire aux techniciens habilités.

## Installation sous Windows

Installez Python 3.12, ouvrez Docker Desktop et installez Ollama 0.12.7 ou plus récent. Exécutez les commandes suivantes dans PowerShell, à la racine du projet.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Renseignez `POSTGRES_PASSWORD` dans `.env`. Puis démarrez la base et téléchargez les modèles Qwen.

```powershell
docker compose up -d --wait
ollama pull qwen3:4b
ollama pull qwen3-vl:4b-instruct
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Ouvrez `http://localhost:8501`. Si Ollama ne tourne pas, démarrez son application ou exécutez `ollama serve` dans un autre terminal. Le port PostgreSQL local est configurable dans `.env`. Si le volume PostgreSQL existe déjà, modifier `POSTGRES_PASSWORD` dans `.env` ne change pas le mot de passe de la base existante.

Le modèle de réponse configurable doit prendre en charge les outils natifs et le mode JSON de l’API Ollama. Le modèle de description doit prendre en charge les images. Les modèles par défaut sont [Qwen3](https://ollama.com/library/qwen3) et [Qwen3-VL 4B Instruct](https://ollama.com/library/qwen3-vl:4b-instruct).

## Parcours de démonstration

Déposez `attention is all you need.pdf`, cliquez sur **Indexer le PDF**, puis sélectionnez-le dans **Document interrogé**.

| Essai | Question ou action | Résultat attendu |
| --- | --- | --- |
| Texte | « Comment fonctionne l’attention par produit scalaire mis à l’échelle ? » | Citation du texte de la page 3 et/ou 4, selon le détail donné. |
| Tableau | « Quels scores BLEU anglais-allemand et anglais-français obtient Transformer (big) dans le tableau 2 ? » | 28,4 et 41,0, avec une citation du tableau en page 8. |
| Figure et photo | « Retrouve le schéma de l’architecture du Transformer et indique ce qu’il représente. » Puis recadrez le schéma affiché et joignez-le en demandant « Quelle figure ressemble à cette image ? ». | Figure 1 en page 3. Le recadrage teste le classement CLIP avec des visuels présentés comme correspondances possibles. |
| Hors corpus | « Que signifie un voyant orange sur ma machine ? » | Les extraits sont insuffisants pour identifier le voyant. |
| Doublons | Indexez deux fois le même fichier, puis recommencez avec une copie renommée. | « PDF déjà indexé » et le même décompte. La première appellation reste associée au contenu. |

## Fonctionnement

PyMuPDF extrait les blocs de texte et les tableaux et recadre les images et les dessins vectoriels sur leurs pages. LlamaIndex découpe et représente les passages, tableaux et figures. Le modèle E5 multilingue encode les passages, les tableaux et les figures avec leur légende et la description générée par Qwen-VL. PostgreSQL stocke les vecteurs E5 de dimension 384 et les vecteurs CLIP de dimension 512 dans des tables distinctes, avec un index cosinus HNSW pour CLIP. Les identifiants reposent sur le SHA-256 du PDF et la position de l’élément. La publication des entrées se fait dans une transaction.

LangChain propose quatre outils de recherche documentaire en lecture seule. Un appel Qwen choisit les outils, avec une exécution au plus une fois par outil et une recherche CLIP supplémentaire si une photo a été jointe. LlamaIndex récupère les résultats via PGVector avec un filtre sur le document actif. Un second appel Qwen rédige à partir d’un ensemble borné d’extraits, avec possibilité de signaler une insuffisance ou une contradiction. L’application transforme uniquement les identifiants de sources transmis à Qwen en citations. L’association entre une citation et une affirmation reste évaluée par le modèle.

Les pages potentiellement scannées et les légendes dont le contenu n’a pu être extrait sont signalées. L’extraction est heuristique pour les tableaux sans grille, les cellules fusionnées, les légendes atypiques et les dessins vectoriels. Certains éléments peuvent échapper à la détection. L’OCR est hors de cette version. Une description générée peut omettre des détails ou mal interpréter une figure.

## Données et réseau

Le téléchargement initial porte sur les paquets Python, l’image Docker, les deux modèles Ollama et les trois encodeurs Hugging Face chargés au premier usage (`intfloat/multilingual-e5-small`, `sentence-transformers/clip-ViT-B-32` et `sentence-transformers/clip-ViT-B-32-multilingual-v1`). Prévoyez plusieurs gigaoctets. Une fois les encodeurs en cache, définissez `HF_HUB_OFFLINE=1` avant de lancer Streamlit pour utiliser ce cache hors ligne.

Les PDF déposés sont traités en mémoire. Les extraits, figures, descriptions, vecteurs et métadonnées sont conservés dans le volume local `maintidoc_pg`. La photo de requête est traitée en mémoire pour le calcul CLIP. Les requêtes et extraits nécessaires à la réponse sont transmis au serveur Ollama local. Utilisez les modèles locaux indiqués ci-dessus.

## Vérification du parseur

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Ces tests relisent le PDF fourni et vérifient le passage sur l’attention, le tableau BLEU et le recadrage de la figure 1. Le parcours de démonstration vérifie ensuite la recherche, les réponses et la déduplication avec les services locaux.

Les PDF de travail sont locaux. Pour la démonstration et les tests, placez l’article à la racine sous le nom exact indiqué ci-dessus.
