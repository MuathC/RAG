import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv
from typing import List, Dict, Any

import pandas as pd
import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
import google.generativeai as genai

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Load config
load_dotenv()
API_KEY = os.getenv('GEMINI_API_KEY')
if not API_KEY:
    logger.error("GEMINI_API_KEY not found in environment variables")
    sys.exit(1)

genai.configure(api_key=API_KEY)

# PDF preprocessing
from PyPDF2 import PdfReader
import re

def extract_text_from_pdf(file_path: Path) -> str:
    try:
        reader = PdfReader(str(file_path))
    except Exception:
        logger.exception(f"Failed to read PDF {file_path}")
        raise

    text = []
    for page in reader.pages[1:]:  # skip first page
        try:
            page_text = page.extract_text() or ""
            text.append(page_text)
        except Exception:
            logger.warning("Failed to extract text from a page", exc_info=True)
    return "\n".join(text)

# Clean text, preserving Arabic and Latin chars
def clean_text(text: str) -> str:
    # remove hyphen line-breaks
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    lines = text.splitlines()
    cleaned = []
    # Unicode ranges for Arabic: \u0600-\u06FF
    allowed = re.compile(r"[0-9A-Za-z\u0600-\u06FF\.,\$%\-\s]")
    for line in lines:
        raw = line.strip()
        if len(raw) < 20 or raw.isdigit():
            continue
        if re.match(r"^Page \d+ of ", raw):
            continue
        # filter noise, but keep Arabic
        filtered = ''.join(ch for ch in raw if allowed.match(ch))
        cleaned.append(filtered)
    return "\n\n".join(cleaned)

# Text splitting
from langchain.text_splitter import RecursiveCharacterTextSplitter

def split_text(text: str, chunk_size: int = 1000, overlap: int = 100) -> List[Dict[str, Any]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
        add_start_index=True
    )
    docs = splitter.create_documents([text])
    return [{"content": d.page_content, "start": d.metadata["start_index"]} for d in docs]

# Embedding function with batching
class GeminiEmbeddingFunction(EmbeddingFunction):
    def __init__(self, model: str = 'models/embedding-001', batch_size: int = 16):
        self.model = model
        self.batch_size = batch_size

    def __call__(self, input: Documents) -> Embeddings:
        texts = list(input)
        embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i+self.batch_size]
            resp = genai.embed_content(
                model=self.model,
                content=batch,
                task_type="retrieval_document",
                title="RAG Batch"
            )
            embeddings.extend(resp['embedding'])
        return embeddings

# Chroma utilities
DB_PATH = Path("./db")

def get_or_create_collection(name: str) -> chromadb.api.models.Collection:
    client = chromadb.PersistentClient(path=str(DB_PATH))
    return client.get_or_create_collection(
        name=name,
        embedding_function=GeminiEmbeddingFunction()
    )

# Guardrail: ensure answer only uses context

def check_hallucination(answer: str, context: List[str]) -> bool:
    for sent in answer.split('.'):
        for w in [w.strip(' ,') for w in sent.split()]:
            if w.isdigit():
                continue
            if w.isalpha() and all(w not in chunk.lower() for chunk in context):
                return False
    return True

# Main pipeline with language support
def run_pipeline(query , lang: str = 'english'):
    # Hard-coded inputs
    pdf_path = Path("Data/ELM.pdf")
    collection_name = "sme_db"


    if not pdf_path.exists():
        logger.error(f"PDF not found: {pdf_path}")
        return

    # Preprocess
    raw_text = extract_text_from_pdf(pdf_path)
    clean = clean_text(raw_text)
    chunks = split_text(clean)

    # Ingest
    col = get_or_create_collection(collection_name)
    initial = col.count()
    docs, metas, ids = [], [], []
    for i, c in enumerate(chunks):
        docs.append(c['content'])
        metas.append({"source": pdf_path.name, "chunk_start": c['start']})
        ids.append(str(initial + i))
    if initial == 0:
        col.add(documents=docs, ids=ids, metadatas=metas)

    # Query
    results = col.query(query_texts=[query], n_results=5)
    passages = results['documents'][0]

    # Guardrail check
    if not check_hallucination(query, passages):
        logger.error("Potential hallucination detected.")

    # Prompt & generate
    context = "\n\n".join(f"Doc {i+1}: {p}" for i,p in enumerate(passages))
    prompt = (
        f"You are a financial assistant. Respond in {lang.title()} using only the context below.\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\nAnswer:" )

    model = genai.GenerativeModel(model_name="gemini-1.5-flash")
    resp = model.generate_content(prompt)
    logger.info("Answer:\n%s", resp.text)

if __name__ == "__main__":
    question = "Tell me the cash flow statement highlights"
    run_pipeline(question, 'english')
