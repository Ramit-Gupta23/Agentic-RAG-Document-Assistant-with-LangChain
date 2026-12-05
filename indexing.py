
import time
from pathlib import Path
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from filereader import read_multiple_pdfs

load_dotenv()

# Embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# Database location
DB_PATH = "chroma_db"
COLLECTION_NAME = "rag_documents"


def get_vector_store():

    db_path = Path(DB_PATH)

    # Load existing database
    if (db_path / "chroma.sqlite3").exists():

        print("Loading existing vector database...")

        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=DB_PATH
        )

        print("Vector database loaded!")
        return vector_store

    # Find all PDFs
    print("Creating new vector database...")

    DOC_PATHS = list(Path("pdfs").rglob("*.pdf"))

    if not DOC_PATHS:
        raise ValueError("No PDF files found in pdfs folder!")

    # Read PDFs
    docs = read_multiple_pdfs(DOC_PATHS)

    print(f"Loaded {len(docs)} documents")

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    all_splits = text_splitter.split_documents(docs)

    print(f"Created {len(all_splits)} chunks")

    if not all_splits:
        raise ValueError("No text extracted from PDFs!")

    # Batch indexing
    batch_size = 5
    vector_store = None

    for i in range(0, len(all_splits), batch_size):

        batch = all_splits[i:i + batch_size]

        # Retry if rate limit occurs
        for attempt in range(5):

            try:
                if vector_store is None:

                    vector_store = Chroma.from_documents(
                        documents=batch,
                        embedding=embeddings,
                        collection_name=COLLECTION_NAME,
                        persist_directory=DB_PATH
                    )

                else:
                    vector_store.add_documents(
                        documents=batch
                    )

                break

            except Exception as e:

                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):

                    print("Gemini quota reached. Waiting 65 seconds...")
                    time.sleep(65)

                else:
                    raise

        else:
            raise RuntimeError("Maximum retries exceeded!")

        print(
            f"Indexed {min(i + batch_size, len(all_splits))}"
            f"/{len(all_splits)} chunks"
        )

        time.sleep(5)

    print("All documents indexed successfully!")

    return vector_store


if __name__ == "__main__":

    vector_store = get_vector_store()

    print("PDF indexing process completed!")
