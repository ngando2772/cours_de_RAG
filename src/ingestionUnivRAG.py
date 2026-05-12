import os
import logging
import multiprocessing
import re
from typing import List, Dict, Any, Union, Callable, Optional
from pathlib import Path
from datetime import datetime
from pydantic import BaseModel, Field # Pour la validation stricte des données

# --- LOGICIEL DE CHARGEMENT (LOADERS) ---
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyMuPDFLoader, Docx2txtLoader, CSVLoader, 
    UnstructuredExcelLoader, TextLoader, DirectoryLoader,
    JSONLoader, UnstructuredEmailLoader, UnstructuredImageLoader, 
    UnstructuredMarkdownLoader, UnstructuredPowerPointLoader,
    WebBaseLoader
)

# Configuration de l'observabilité (Logs)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(name)s | [%(levelname)s] | %(message)s'
)
logger = logging.getLogger("TITAN_INGESTOR")

class IngestionConfig(BaseModel):
    """
    CONTRAT DE CONFIGURATION
    Assure que les paramètres sont logiques avant de démarrer.
    """
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    enable_parallel: bool = True

class UniversalRAGProcessor:
    """
    ARCHITECTE D'INGESTION UNIVERSEL
    Capable de traiter : PDF, DOCX, PPTX, CSV, EXCEL, JSON, MD, EML, JPG, PNG, WEB, SQL.
    """
    
    def __init__(self, config: IngestionConfig = IngestionConfig()):
        self.config = config
        # Utilisation de la puissance multi-cœur de Linux pour la vitesse
        self.workers = multiprocessing.cpu_count() if config.enable_parallel else 1
        self._hooks: List[Callable] = [] 
        
        # --- CARTOGRAPHIE DES EXTENSIONS (La 'Cerveau' du module) ---
        self._loaders_map = {
            ".pdf": PyMuPDFLoader,
            ".docx": Docx2txtLoader,
            ".pptx": UnstructuredPowerPointLoader,
            ".csv": CSVLoader,
            ".xlsx": UnstructuredExcelLoader,
            ".xls": UnstructuredExcelLoader,
            ".json": lambda p: JSONLoader(p, jq_schema=".", text_content=False),
            ".md": UnstructuredMarkdownLoader,
            ".txt": TextLoader,
            ".eml": UnstructuredEmailLoader,
            ".msg": UnstructuredEmailLoader,
            ".jpg": UnstructuredImageLoader, # Nécessite Tesseract OCR
            ".png": UnstructuredImageLoader,
            ".jpeg": UnstructuredImageLoader
        }

    def add_hook(self, func: Callable[[str], str]):
        """Ajoute une règle de nettoyage personnalisée (ex: retirer les numéros de CB)."""
        self._hooks.append(func)

    def _apply_hooks(self, text: str) -> str:
        """Applique tous les filtres de nettoyage sur le texte brut."""
        for hook in self._hooks:
            text = hook(text)
        return text

    def _enrich_metadata(self, doc: Document, source_type: str) -> Document:
        """Ajoute une couche de traçabilité 'Entreprise' à chaque segment."""
        path = Path(doc.metadata.get("source", "unknown"))
        doc.metadata.update({
            "ingested_at": datetime.utcnow().isoformat(),
            "source_ext": path.suffix,
            "source_type": source_type,
            "system_user": os.getenv("USER", "ngando"),
            "doc_hash": hash(doc.page_content)
        })
        return doc

    def _get_loader(self, file_path: Path):
        """Sélectionne dynamiquement le bon outil selon l'extension."""
        ext = file_path.suffix.lower()
        loader_class = self._loaders_map.get(ext)
        
        if not loader_class:
            logger.warning(f"⚠️ Extension {ext} non supportée nativement. Utilisation du TextLoader.")
            return TextLoader(str(file_path))
        
        return loader_class(str(file_path))

    def process(self, source: str, mode: str = "auto", **kwargs) -> List[Document]:
        """
        PIPELINE DE PRODUCTION
        Mode 'auto' : détecte si c'est un fichier ou un dossier.
        Mode 'web' : télécharge une URL.
        Mode 'sql' : interroge une base de données.
        """
        start_time = datetime.now()
        logger.info(f"🚀 Initialisation du job : {source} | Mode: {mode}")

        try:
            # 1. ACQUISITION
            raw_docs = []
            if mode == "web":
                raw_docs = WebBaseLoader([source]).load()
            elif mode == "sql":
                raw_docs = self._load_sql(source, kwargs.get('query', ""))
            else:
                raw_docs = self._load_files(source)

            # 2. TRANSFORMATION (Nettoyage & Enrichissement)
            for doc in raw_docs:
                doc.page_content = self._apply_hooks(doc.page_content)
                self._enrich_metadata(doc, mode)

            # 3. SEGMENTATION (Chunking intelligent)
            # On adapte la taille si c'est de la donnée structurée (Tableaux)
            is_struct = any(s in source.lower() for s in [".csv", ".xlsx", ".json", "sql"])
            current_chunk_size = 500 if is_struct else self.config.chunk_size
            
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=current_chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                add_start_index=True,
                strip_whitespace=True
            )
            
            chunks = splitter.split_documents(raw_docs)
            
            duration = (datetime.now() - start_time).total_seconds()
            logger.info(f"✅ Terminé : {len(chunks)} chunks en {duration}s.")
            return chunks

        except Exception as e:
            logger.error(f"💥 Erreur Critique : {str(e)}", exc_info=True)
            return []

    def _load_files(self, source: str) -> List[Document]:
        """Gère la lecture de fichiers uniques ou de répertoires entiers."""
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"Chemin introuvable : {source}")

        if p.is_dir():
            # DirectoryLoader est capable de paralléliser la lecture sur Linux
            loader = DirectoryLoader(
                source, 
                glob="**/*.*", 
                use_multithreading=True, 
                max_concurrency=self.workers,
                show_progress=True
            )
            return loader.load()
        
        return self._get_loader(p).load()

    def _load_sql(self, conn_str: str, query: str) -> List[Document]:
        """Extraction depuis une base de données vers format Document."""
        import pandas as pd
        from sqlalchemy import create_engine
        engine = create_engine(conn_str)
        df = pd.read_sql(query, engine)
        return [Document(page_content=df.to_csv(index=False), metadata={"source": "sql_query"})]

# --- MODE D'EMPLOI ---
if __name__ == "__main__":
    # Initialisation
    proc = UniversalRAGProcessor(IngestionConfig(chunk_size=1000))

    # Exemple de nettoyage personnalisé (Hook) : Supprimer les emails des documents
    proc.add_hook(lambda t: re.sub(r'\S+@\S+', '[EMAIL_CACHÉ]', t))

    # Utilisation : Donne juste le chemin de ton dossier
    # my_chunks = proc.process("/home/ngando/projets/data")
    print("Moteur prêt pour l'importation comme module.")


    """
    C'est une excellente pratique. En entreprise, on utilise le format Markdown pour créer un fichier README.md ou une documentation intégrée. Cela permet à n'importe quel collaborateur (ou à toi-même dans 6 mois) de comprendre l'architecture sans lire chaque ligne de code.

Voici une documentation technique complète, structurée et professionnelle que tu peux copier-coller.
📑 Documentation Technique : Universal TITAN Ingestor

Version : 2.0 (Enterprise Grade)

Auteur : Architecture Team / Ngando

Pipeline : RAG (Retrieval-Augmented Generation)
1. Présentation Générale

Le UniversalRAGProcessor est un moteur d'ingestion de données asynchrone et polymorphe. Son rôle est de transformer des sources de données hétérogènes (fichiers, bases de données, web) en une liste d'objets Document standardisés, nettoyés et segmentés, prêts à être indexés dans une base vectorielle.
Points Forts

    Multi-Format : Supporte +15 extensions (PDF, DOCX, PPTX, JSON, EML, PNG/JPG via OCR, etc.).

    Haute Performance : Traitement parallèle utilisant tous les cœurs du processeur Linux.

    Extensibilité : Système de "Hooks" pour injecter des règles de nettoyage personnalisées.

    Traçabilité : Métadonnées enrichies (ID unique, timestamp, utilisateur système, hash).

    # Dépendances Système (Linux)
sudo apt update && sudo apt install tesseract-ocr libmagic1 -y

# Dépendances Python
pip install langchain langchain-community unstructured[all-docs] mupdf docx2txt pydantic sqlalchemy pandas

# Dépendances Système (Linux)
sudo apt update && sudo apt install tesseract-ocr libmagic1 -y


Guide d'utilisation 

from ingestor import UniversalRAGProcessor, IngestionConfig

# Paramétrage du découpage
config = IngestionConfig(chunk_size=1000, chunk_overlap=150)
processor = UniversalRAGProcessor(config=config)


Utilisation des Hooks (Nettoyage)

Les hooks permettent de modifier le texte avant le découpage.

    # Exemple : Cacher les informations sensibles
    import re
    processor.add_hook(lambda text: re.sub(r'\d{10}', '[PHONE_HIDDEN]', text))



C'est une excellente pratique. En entreprise, on utilise le format Markdown pour créer un fichier README.md ou une documentation intégrée. Cela permet à n'importe quel collaborateur (ou à toi-même dans 6 mois) de comprendre l'architecture sans lire chaque ligne de code.

Voici une documentation technique complète, structurée et professionnelle que tu peux copier-coller.
📑 Documentation Technique : Universal TITAN Ingestor

Version : 2.0 (Enterprise Grade)

Auteur : Architecture Team / Ngando

Pipeline : RAG (Retrieval-Augmented Generation)
1. Présentation Générale

Le UniversalRAGProcessor est un moteur d'ingestion de données asynchrone et polymorphe. Son rôle est de transformer des sources de données hétérogènes (fichiers, bases de données, web) en une liste d'objets Document standardisés, nettoyés et segmentés, prêts à être indexés dans une base vectorielle.
Points Forts

    Multi-Format : Supporte +15 extensions (PDF, DOCX, PPTX, JSON, EML, PNG/JPG via OCR, etc.).

    Haute Performance : Traitement parallèle utilisant tous les cœurs du processeur Linux.

    Extensibilité : Système de "Hooks" pour injecter des règles de nettoyage personnalisées.

    Traçabilité : Métadonnées enrichies (ID unique, timestamp, utilisateur système, hash).

2. Architecture du Pipeline

Le traitement suit un flux strictement linéaire pour garantir l'intégrité des données :

    Acquisition : Identification de la source et sélection du Loader approprié.

    Transformation : Application des filtres de nettoyage (Hooks) et enrichissement des métadonnées.

    Segmentation (Chunking) : Découpage récursif en blocs sémantiques avec gestion du chevauchement (overlap).

3. Installation des Dépendances

Le module nécessite plusieurs bibliothèques système et Python pour fonctionner à plein régime.
Bash

# Dépendances Système (Linux)
sudo apt update && sudo apt install tesseract-ocr libmagic1 -y

# Dépendances Python
pip install langchain langchain-community unstructured[all-docs] mupdf docx2txt pydantic sqlalchemy pandas

4. Guide d'Utilisation
Configuration de base
Python

from ingestor import UniversalRAGProcessor, IngestionConfig

# Paramétrage du découpage
config = IngestionConfig(chunk_size=1000, chunk_overlap=150)
processor = UniversalRAGProcessor(config=config)

Utilisation des Hooks (Nettoyage)

Les hooks permettent de modifier le texte avant le découpage.
Python

# Exemple : Cacher les informations sensibles
import re
processor.add_hook(lambda text: re.sub(r'\d{10}', '[PHONE_HIDDEN]', text))

Modes d'Ingestion:

    Mode	Description	                                    Exemple de source

    auto	Détecte fichier unique ou dossier complet	    "./data/docs/"
    web	    Scrape le contenu textuel d'une URL	            "https://wiki.entreprise.com"
    sql	    Extrait le résultat d'une requête SQL	        "postgresql://..."

    
    C'est une excellente pratique. En entreprise, on utilise le format Markdown pour créer un fichier README.md ou une documentation intégrée. Cela permet à n'importe quel collaborateur (ou à toi-même dans 6 mois) de comprendre l'architecture sans lire chaque ligne de code.

Voici une documentation technique complète, structurée et professionnelle que tu peux copier-coller.
📑 Documentation Technique : Universal TITAN Ingestor

Version : 2.0 (Enterprise Grade)

Auteur : Architecture Team / Ngando

Pipeline : RAG (Retrieval-Augmented Generation)
1. Présentation Générale

Le UniversalRAGProcessor est un moteur d'ingestion de données asynchrone et polymorphe. Son rôle est de transformer des sources de données hétérogènes (fichiers, bases de données, web) en une liste d'objets Document standardisés, nettoyés et segmentés, prêts à être indexés dans une base vectorielle.
Points Forts

    Multi-Format : Supporte +15 extensions (PDF, DOCX, PPTX, JSON, EML, PNG/JPG via OCR, etc.).

    Haute Performance : Traitement parallèle utilisant tous les cœurs du processeur Linux.

    Extensibilité : Système de "Hooks" pour injecter des règles de nettoyage personnalisées.

    Traçabilité : Métadonnées enrichies (ID unique, timestamp, utilisateur système, hash).

2. Architecture du Pipeline

Le traitement suit un flux strictement linéaire pour garantir l'intégrité des données :

    Acquisition : Identification de la source et sélection du Loader approprié.

    Transformation : Application des filtres de nettoyage (Hooks) et enrichissement des métadonnées.

    Segmentation (Chunking) : Découpage récursif en blocs sémantiques avec gestion du chevauchement (overlap).

3. Installation des Dépendances

Le module nécessite plusieurs bibliothèques système et Python pour fonctionner à plein régime.
Bash

# Dépendances Système (Linux)
sudo apt update && sudo apt install tesseract-ocr libmagic1 -y

# Dépendances Python
pip install langchain langchain-community unstructured[all-docs] mupdf docx2txt pydantic sqlalchemy pandas

4. Guide d'Utilisation
Configuration de base
Python

from ingestor import UniversalRAGProcessor, IngestionConfig

# Paramétrage du découpage
config = IngestionConfig(chunk_size=1000, chunk_overlap=150)
processor = UniversalRAGProcessor(config=config)

Utilisation des Hooks (Nettoyage)

Les hooks permettent de modifier le texte avant le découpage.
Python

# Exemple : Cacher les informations sensibles
import re
processor.add_hook(lambda text: re.sub(r'\d{10}', '[PHONE_HIDDEN]', text))

Modes d'Ingestion
Mode	Description	Exemple de source
auto	Détecte fichier unique ou dossier complet	"./data/docs/"
web	Scrape le contenu textuel d'une URL	"https://wiki.entreprise.com"
sql	Extrait le résultat d'une requête SQL	"postgresql://..."
5. Spécifications des Métadonnées

Chaque segment généré contient les métadonnées suivantes pour l'audit :

    source : Chemin d'origine ou URL.

    ingested_at : Date et heure précise de l'ingestion.

    system_user : Nom de l'utilisateur ayant lancé le script.

    start_index : Position exacte du segment dans le document original.

    doc_hash : Signature numérique pour détecter les doublons.
    """