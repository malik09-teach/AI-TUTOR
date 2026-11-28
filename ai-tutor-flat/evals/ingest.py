# Placeholder for ingest script - index syllabus files into vector store
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from agent.providers import get_embeddings
from agent.settings import get_settings


def ingest_syllabus(syllabus_dir: str = "./data/syllabus") -> None:
    settings = get_settings()
    src = Path(syllabus_dir)
    src.mkdir(parents=True, exist_ok=True)

    loader = DirectoryLoader(str(src), glob="**/*.md", loader_cls=TextLoader)
    docs = loader.load()
    if not docs:
        print(f"No .md files found in {syllabus_dir}. Add lesson notes and re-run.")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    chunks = splitter.split_documents(docs)

    vector_store = FAISS.from_documents(chunks, get_embeddings())
    out_dir = Path(settings.vector_store_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(out_dir))
    print(f"Indexed {len(chunks)} chunks into {out_dir}")


if __name__ == "__main__":
    ingest_syllabus()