import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# Parsers
import fitz  # PyMuPDF for PDF
from docx import Document as DocxDocument
from pptx import Presentation

load_dotenv()

DOCS_DIR = "docs"
VECTORSTORE_DIR = "vectorstore"


def parse_pdf(filepath: str) -> str:
    doc = fitz.open(filepath)
    return "\n".join(page.get_text() for page in doc)


def parse_docx(filepath: str) -> str:
    doc = DocxDocument(filepath)
    return "\n".join(para.text for para in doc.paragraphs if para.text.strip())


def parse_pptx(filepath: str) -> tuple[str, int]:
    prs = Presentation(filepath)
    text = []
    for slide in prs.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                text.append(shape.text)
    return "\n".join(text), len(prs.slides)


def load_documents() -> list[Document]:
    docs = []
    for filepath in Path(DOCS_DIR).rglob("*"):
        if not filepath.is_file():
            continue
        ext = filepath.suffix.lower()
        print(f"Loading: {filepath.name}")
        try:
            if ext == ".pdf":
                content = parse_pdf(str(filepath))
                metadata = {"source": filepath.name}
            elif ext == ".docx":
                content = parse_docx(str(filepath))
                metadata = {"source": filepath.name}
            elif ext == ".pptx":
                content, slide_count = parse_pptx(str(filepath))
                metadata = {"source": filepath.name, "slide_count": slide_count}
                # Prepend slide count so LLM can answer questions about it
                content = f"This presentation has {slide_count} slides.\n\n" + content
            else:
                print(f"  Skipping unsupported format: {ext}")
                continue
            if content.strip():
                docs.append(Document(page_content=content, metadata=metadata))
        except Exception as e:
            print(f"  Error loading {filepath.name}: {e}")
    return docs


def build_vectorstore():
    print("Loading documents...")
    documents = load_documents()
    if not documents:
        print("No documents found in docs/ folder. Add some files and try again.")
        return

    print(f"Loaded {len(documents)} document(s). Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks. Building vector store...")

    embeddings = AzureOpenAIEmbeddings(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(VECTORSTORE_DIR)
    print(f"Vector store saved to {VECTORSTORE_DIR}/")
    print("Done! You can now run: streamlit run app.py")


if __name__ == "__main__":
    build_vectorstore()
