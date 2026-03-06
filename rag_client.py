import chromadb
from chromadb.config import Settings
from openai import OpenAI
from typing import Dict, List, Optional
from pathlib import Path


def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    import chromadb
    from chromadb.config import Settings
    backends: Dict[str, Dict[str, str]] = {}
    current_dir = Path(".")

    # Find directories that look like Chroma persistent dirs (contain chroma.sqlite3)
    chroma_dirs = []
    for p in current_dir.rglob("*"):
        if p.is_dir() and (p / "chroma.sqlite3").exists():
            chroma_dirs.append(p)

    for chroma_path in chroma_dirs:
        try:
            client = chromadb.PersistentClient(
                path=str(chroma_path),
                settings=chromadb.config.Settings(anonymized_telemetry=False)
            )
            collections = client.list_collections()

            for col in collections:
                key = f"{chroma_path.name}::{col.name}"
                try:
                    count = col.count()
                except Exception:
                    count = "unknown"

                backends[key] = {
                    "chroma_dir": str(chroma_path),
                    "collection_name": col.name,
                    "display_name": f"{chroma_path.name} / {col.name} ({count} chunks)",
                    "count": str(count),
                }

        except Exception as e:
            err = str(e)
            if len(err) > 60:
                err = err[:60] + "..."
            key = f"{chroma_path.name}::(error)"
            backends[key] = {
                "chroma_dir": str(chroma_path),
                "collection_name": "",
                "display_name": f"{chroma_path.name} / ERROR: {err}",
                "count": "0",
            }

    return backends


def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)"""
    try:
        import chromadb
        from chromadb.config import Settings

        client = chromadb.PersistentClient(
            path=chroma_dir,
            settings=Settings(anonymized_telemetry=False)
        )
        collection = client.get_or_create_collection(name=collection_name)
        return collection, True, None
    except Exception as e:
        return None, False, str(e)


def retrieve_documents(
    collection,
    query: str,
    openai_key: str,
    n_results: int = 3,
    mission_filter: Optional[str] = None
) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""

    where_filter = None
    if mission_filter and mission_filter.lower() not in ["all", "any", "none"]:
        where_filter = {"mission": mission_filter}

    client = OpenAI(api_key=openai_key)

    emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    ).data[0].embedding

    results = collection.query(
        query_embeddings=[emb],
        n_results=n_results,
        where=where_filter
    )
    return results

def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context"""
    if not documents:
        return ""

    context_parts = ["=== Retrieved Context (with Sources) ==="]

    for i, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        mission = meta.get("mission", "unknown")
        mission_clean = str(mission).replace("_", " ").title()

        source = meta.get("source", meta.get("filepath", "unknown"))
        category = meta.get("category", meta.get("document_category", "unknown"))
        category_clean = str(category).replace("_", " ").title()

        header = f"\n[Source {i}] Mission: {mission_clean} | Category: {category_clean} | File: {source}"
        context_parts.append(header)

        text = doc.strip()
        if len(text) > 1200:
            text = text[:1200] + " ...[truncated]"
        context_parts.append(text)

    return "\n".join(context_parts)