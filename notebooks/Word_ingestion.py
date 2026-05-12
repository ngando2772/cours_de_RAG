import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from pathlib import Path
from langchain_community.document_loaders import (
    Docx2txtLoader, 
    UnstructuredODTLoader, 
    UnstructuredFileLoader
)

def clear_word_text(text : str) -> str:

    """
    Nettoyage léger mais robuste d'un texte
    -supprime les espaces multiples
    - réduit les sauts de ligne
    - normalise les puces
    """

    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\n+", "\n", text)
    text = text.replace("°", "-")
    return text.strip()

class WordIngestion:

    """
    classe pro pour :
    - Charger un document word
    - nettoyer le texte
    - découper en chunks
    - retourner une liste de docuents prêts pour le RAG
    """

    def __init__(self, chunk_size = 1000, chunk_overlap = 150):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size= chunk_size,
            chunk_overlap= chunk_overlap,
            separators=["\n\n", "\n", "."," ",""]
        )

    def _clear(self, text : str) -> str:
        return clear_word_text(text)

    def process(self, path: str):
        # 1. On récupère l'extension proprement (le fameux)
        ext = Path(path).suffix.lower()

        # 2. Mapping des loaders (Dictionnaire de configuration)
        # On associe chaque extension à sa classe de loader
        loaders_map = {
            ".docx": Docx2txtLoader,
            ".odt": UnstructuredODTLoader,
        }

        # 3. Sélection dynamique du loader
        # On récupère le loader spécifique, sinon on utilise UnstructuredFileLoader par défaut
        loader_class = loaders_map.get(ext, UnstructuredFileLoader)
        loader = loader_class(path)

        # 4. Pipeline de traitement
        docs = loader.load()
        
        # Nettoyage des documents
        for doc in docs:
            doc.page_content = self._clear(doc.page_content)
        
        # Découpage final
        return self.splitter.split_documents(docs)