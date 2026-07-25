import os
import re
import uuid
from typing import Any, Dict, List

import chromadb
from sentence_transformers import SentenceTransformer

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


class DocumentKnowledgeBase:
    def __init__(self, persist_directory: str = ".chroma", model_name: str = "all-MiniLM-L6-v2"):
        self.persist_directory = persist_directory
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name="enterprise_docs")
        self.embedder = SentenceTransformer(model_name)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def _rerank_results(
        self,
        query: str,
        documents: List[str],
        metadatas: List[Dict[str, Any]],
        distances: List[float],
    ) -> List[Dict[str, Any]]:
        query_terms = set(self._tokenize(query))
        scored_items = []

        for doc, metadata, distance in zip(documents, metadatas, distances):
            chunk_terms = set(self._tokenize(doc))
            overlap = len(query_terms & chunk_terms)
            overlap_score = overlap / max(len(query_terms), 1)

            if distance is None:
                distance_score = 0.0
            else:
                distance_score = 1.0 / (1.0 + float(distance))

            combined_score = (0.6 * overlap_score) + (0.4 * distance_score)

            scored_items.append(
                {
                    "score": combined_score,
                    "text": doc,
                    "source": metadata.get("source", "unknown"),
                }
            )

        scored_items.sort(key=lambda item: item["score"], reverse=True)
        return scored_items

    def add_documents(self, documents: List[str], metadata: List[Dict[str, Any]]):
     if not documents:
        return

     try:
        existing_result = self.collection.get(include=["documents"])
        existing_docs = set(existing_result.get("documents", []))
     except Exception:
        existing_docs = set()

     unique_documents = []
     unique_metadata = []

     for doc, meta in zip(documents, metadata):
        if doc not in existing_docs:
            unique_documents.append(doc)
            unique_metadata.append(meta)
            existing_docs.add(doc)

     if not unique_documents:
        return

     embeddings = self.embedder.encode(unique_documents, convert_to_numpy=True).tolist()
     ids = [str(uuid.uuid4()) for _ in unique_documents]

     self.collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=unique_documents,
        metadatas=unique_metadata,
     )
    def search(self, query: str, top_k: int = 8) -> List[Dict[str, Any]]:
     if not query.strip():
        return []

     query_embedding = self.embedder.encode([query], convert_to_numpy=True)[0].tolist()
     results = self.collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k * 3, 12),
        include=["documents", "metadatas", "distances"],
     )

     documents = results.get("documents", [[]])[0]
     metadatas = results.get("metadatas", [[]])[0]
     distances = results.get("distances", [[]])[0]

     reranked = self._rerank_results(query, documents, metadatas, distances)

     seen_texts = set()
     unique_results = []

     for item in reranked:
        if item["text"] in seen_texts:
            continue
        seen_texts.add(item["text"])
        unique_results.append(item)
        if len(unique_results) >= top_k:
            break

     return unique_results

    def generate_answer(self, query: str, context: List[Dict[str, Any]]) -> str:
        if not context:
            return "No relevant information was found in the uploaded documents."

        context_text = "\n\n".join(
            f"[Source: {item['source']}] {item['text']}"
            for item in context
        )

        prompt = (
              "You are a grounded enterprise knowledge assistant. "
              "Answer the user's question thoroughly and clearly using the provided context. "
              "Provide a detailed explanation in 3-5 sentences, then include 3 bullet points of evidence from the context. "
              "Use only the provided context and avoid inventing facts. "
              "If the evidence is limited, say so and summarize what is available.\n\n"
              f"Question: {query}\n\n"
              f"Context:\n{context_text}"
                 )

        api_key = os.getenv("OPENAI_API_KEY")
        if api_key and OpenAI is not None:
            try:
                client = OpenAI(api_key=api_key)
                response = client.chat.completions.create(
                    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                )
                answer = response.choices[0].message.content.strip()
                if answer:
                    return answer
            except Exception:
                pass

        # Fallback: build one short paragraph from the retrieved chunks
        fallback_parts = []
        for item in context[:3]:
           cleaned = " ".join(item["text"].split())
           if cleaned:
               fallback_parts.append(cleaned)

        if fallback_parts:
           summary = " ".join(fallback_parts[:5])
           summary = " ".join(summary.split())
           if len(summary) > 500:
             summary = summary[:497].rsplit(" ", 1)[0] + "..."
           return "Based on the retrieved context, " + summary

        return "No relevant information was found in the uploaded documents."