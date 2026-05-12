import re
import unicodedata
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, PyMuPDFLoader


def clean_pdf_text(text: str) -> str:
    if not text:
        return ""

    # 1. Normalisation Unicode (NFKC)
    # Fusionne les caractères combinés (e + ´ = é) et normalise les symboles
    text = unicodedata.normalize("NFKC", text)

    # 2. Suppression des traits d'union de fin de ligne (De-hyphenation)
    # Gère le cas "manuscrit" coupé en "manu-\nscrit"
    text = re.sub(r"(\w)-\s*\n(\w)", r"\1\2", text)

    # 3. Suppression des numéros de page et headers/footers communs
    # Couvre "Page 1", "1/10", "page 1 sur 10", etc.
    text = re.sub(r"(?i)\bpage\s*\d+(?:\s*/\s*\d+|\s+sur\s+\d+)?\b", "", text)
    
    # 4. Nettoyage des puces et caractères spéciaux parasites
    # Supprime les symboles mathématiques isolés, puces bizarres, etc.
    # On garde la ponctuation standard et les symboles de pourcentage/monnaie
    text = re.sub(r"[•\t\r\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    
    # 5. Filtrage des caractères non désirés (Optionnel mais recommandé)
    # On garde les lettres, chiffres, ponctuation de base et espaces
    text = re.sub(r"[^a-zA-Z0-9À-ÿ.,!?;:()\'\"$€% \-_]", " ", text)

    # 6. Réduction des espaces multiples et strip
    text = re.sub(r"\s+", " ", text)
    
    return text.strip()


class WordIngestion:

    """
    Nettoyage robuste pour le texte PDF:
    - normalisation unicode
    - suppression des puces et ponctuation parasites
    - suppression des traits d'union PDF
    - suppression des numéro de page
    - Réduction des espaces multiples
    """

    def __init__(self, chunk_size = 1200, chunk_overlap = 150, use_pymupdf=True):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.use_pymupdf = use_pymupdf

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,          # taille ajustée pour plus de flexibilité
            chunk_overlap=self.chunk_overlap,        # overlap un peu plus large pour garder le contexte
            separators=[
                "\n\n",               # paragraphes
                "\n",                 # lignes
                ".",                  # phrases
                "?", "!", ",",        # ponctuation supplémentaire
                " ",                  # espaces
                                # fallback : découpe caractère par caractère
            ]
        )

    def load_pdf(self, path : str):
        """Charger un PDF avec PYMUPDFloader ou PyPDFloader selon préference. """
        loader_class = PyMuPDFLoader if self.use_pymupdf else PyPDFLoader
        loader = loader_class(path)
        return loader.load()

    # def _clear(self, text : str) -> str:
    #     return clear_pdf_text(text)

    def process(self, path: str):
        """Pipeline complet : load - clean - chunk """
        docs = self.load_pdf(path)

        cleaned_docs = []
        for d in docs:
            d.page_content = clean_pdf_text(d.page_content)
            cleaned_docs.append(d)
        return self.splitter.split_documents(cleaned_docs)