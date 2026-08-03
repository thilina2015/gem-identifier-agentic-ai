import os
import json
from typing import List, Dict, Any

class GemRAGEngine:
    def __init__(self, corpus_dir: str = None):
        if corpus_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            corpus_dir = os.path.join(base_dir, "data", "gem_corpus")
        self.corpus_dir = corpus_dir
        self.documents = []
        self.chroma_collection = None
        self.is_chroma_ready = False
        self._load_corpus_documents()
        self._initialize_chromadb()

    def _load_corpus_documents(self):
        """Loads text and JSON corpus files into memory chunks."""
        self.documents = []
        if not os.path.exists(self.corpus_dir):
            return

        for fname in os.listdir(self.corpus_dir):
            fpath = os.path.join(self.corpus_dir, fname)
            if not os.path.isfile(fpath):
                continue

            if fname.endswith(".json"):
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        if isinstance(data, list):
                            for idx, item in enumerate(data):
                                content = json.dumps(item, indent=2)
                                gem_name = item.get("gemstone", f"Gem Item {idx}")
                                self.documents.append({
                                    "id": f"{fname}_{idx}",
                                    "source": f"{fname} (NGJA & Market Data: {gem_name})",
                                    "content": content
                                })
                except Exception as e:
                    print(f"Error loading JSON corpus file {fname}: {e}")

            elif fname.endswith(".txt"):
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        text = f.read()
                        # Chunk text by paragraphs
                        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
                        for idx, p in enumerate(paragraphs):
                            self.documents.append({
                                "id": f"{fname}_{idx}",
                                "source": f"{fname} (Ref: Section {idx+1})",
                                "content": p
                            })
                except Exception as e:
                    print(f"Error loading TXT corpus file {fname}: {e}")

    def _initialize_chromadb(self):
        """Attempts to initialize ChromaDB collection if chromadb is installed."""
        try:
            import chromadb
            client = chromadb.Client()
            collection_name = "gemagent_rag"
            
            # Reset or create collection
            try:
                client.delete_collection(name=collection_name)
            except Exception:
                pass

            collection = client.create_collection(name=collection_name)
            
            if self.documents:
                ids = [doc["id"] for doc in self.documents]
                contents = [doc["content"] for doc in self.documents]
                metadatas = [{"source": doc["source"]} for doc in self.documents]
                collection.add(
                    ids=ids,
                    documents=contents,
                    metadatas=metadatas
                )
            self.chroma_collection = collection
            self.is_chroma_ready = True
        except Exception as e:
            print(f"ChromaDB initialization info (using fallback vector search): {e}")
            self.is_chroma_ready = False

    def query_gem_rag(self, query_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Queries the vector database (or intelligent text matcher fallback) for relevant context."""
        results = []
        if self.is_chroma_ready and self.chroma_collection:
            try:
                res = self.chroma_collection.query(
                    query_texts=[query_text],
                    n_results=min(top_k, len(self.documents))
                )
                if res and res.get("documents") and len(res["documents"]) > 0:
                    docs = res["documents"][0]
                    metas = res["metadatas"][0] if res.get("metadatas") else []
                    for i in range(len(docs)):
                        src = metas[i]["source"] if i < len(metas) else "Vector Corpus"
                        results.append({
                            "source": src,
                            "content": docs[i]
                        })
                    return results
            except Exception as e:
                print(f"Chroma query fallback triggered: {e}")

        # Lightweight Fallback Search Strategy
        query_words = set(query_text.lower().split())
        scored_docs = []
        for doc in self.documents:
            content_lower = doc["content"].lower()
            score = sum(2 if word in content_lower else 0 for word in query_words)
            if score > 0:
                scored_docs.append((score, doc))

        scored_docs.sort(key=lambda x: x[0], reverse=True)
        top_docs = scored_docs[:top_k]

        if top_docs:
            for score, doc in top_docs:
                results.append({
                    "source": doc["source"],
                    "content": doc["content"]
                })
        else:
            # If no keyword match, return top general documents
            for doc in self.documents[:top_k]:
                results.append({
                    "source": doc["source"],
                    "content": doc["content"]
                })

        return results

# Singleton instance
rag_engine = GemRAGEngine()

def query_gem_rag(query_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
    return rag_engine.query_gem_rag(query_text, top_k)
