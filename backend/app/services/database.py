"""ChromaDB database operations for the LAQ RAG system."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings
from chromadb.api.models.Collection import Collection

from app.services.config import Config


class DatabaseError(Exception):
    """Raised when database operations fail."""

    pass


class LAQDatabase:
    """Manages ChromaDB operations for LAQ storage and retrieval."""

    def __init__(self, config: Config):
        """Initialize the database connection.

        Args:
            config: Application configuration

        Raises:
            DatabaseError: If database initialization fails
        """
        self.config = config
        try:
            self.client = chromadb.PersistentClient(
                path=str(config.db_path),
                settings=Settings(anonymized_telemetry=False),
            )
            self.collection = self.client.get_or_create_collection(
                name=config.collection_name, metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            raise DatabaseError(f"Failed to initialize database: {e}") from e

    def store_qa_pairs(
        self,
        laq_data: Dict,
        pdf_name: str,
        embeddings_list: List[List[float]],
    ) -> int:
        """Store Q&A pairs in ChromaDB with batch insertion.

        Args:
            laq_data: Structured LAQ data dictionary
            pdf_name: Name of the source PDF file
            embeddings_list: Pre-generated embeddings for each Q&A pair

        Returns:
            Number of successfully stored Q&A pairs

        Raises:
            DatabaseError: If storage operation fails
        """
        qa_pairs = laq_data.get("qa_pairs", [])
        if not qa_pairs:
            return 0

        if len(embeddings_list) != len(qa_pairs):
            raise ValueError(
                f"Mismatch: {len(embeddings_list)} embeddings for {len(qa_pairs)} Q&A pairs"
            )

        # Prepare batch data
        ids, embeddings, metadatas, documents = [], [], [], []

        for idx, (qa, embedding) in enumerate(zip(qa_pairs, embeddings_list), 1):
            try:
                laq_num = laq_data.get("laq_number", "unknown")
                doc_id = f"{Path(pdf_name).stem}_{laq_num}_qa{idx}"

                # Check for duplicate IDs
                if self._id_exists(doc_id):
                    print(f"⚠️ Skipping duplicate ID: {doc_id}")
                    continue

                question = qa.get("question", "")
                answer = qa.get("answer", "")
                text = f"Q: {question}\nA: {answer}"

                # Detect annexure references in the answer text
                referenced_annexures = self._extract_annexure_labels(answer)

                metadata = {
                    "pdf": pdf_name,
                    "pdf_title": laq_data.get("pdf_title", "N/A"),
                    "laq_num": str(laq_num),
                    "qa_pair_num": str(idx),
                    "type": laq_data.get("laq_type", "N/A"),
                    "question": question[: self.config.metadata_max_length],
                    "answer": answer[: self.config.metadata_max_length],
                    "minister": laq_data.get("minister", "N/A"),
                    "date": laq_data.get("date", "N/A"),
                    "attachments": json.dumps(laq_data.get("attachments", [])),
                    "tabled_by": laq_data.get("tabled_by", "N/A"),
                    "referenced_annexures": json.dumps(referenced_annexures),
                }

                ids.append(doc_id)
                embeddings.append(embedding)
                metadatas.append(metadata)
                documents.append(text)

            except Exception as e:
                print(f"⚠️ Error preparing Q&A pair {idx}: {e}")
                continue

        # Batch insert
        if ids:
            try:
                self.collection.add(
                    ids=ids,
                    embeddings=embeddings,
                    metadatas=metadatas,
                    documents=documents,
                )
                return len(ids)
            except Exception as e:
                raise DatabaseError(f"Batch insert failed: {e}") from e

        return 0

    def store_annexure(
        self,
        laq_num: str,
        annexure_label: str,
        content_text: str,
        embedding: List[float],
        pdf_name: Optional[str] = None,
        extra_meta: Optional[Dict] = None,
    ) -> str:
        """Store annexure content as a separate document in the collection.

        Returns the stored document ID.

        Raises DatabaseError if insertion fails.
        """
        try:
            # Generate ID from laq_num and annexure_label (pdf_name is no longer required)
            base_id = f"{laq_num}_annex_{annexure_label.replace(' ', '_')}"
            doc_id = base_id
            # Ensure uniqueness
            i = 1
            while self._id_exists(doc_id):
                i += 1
                doc_id = f"{base_id}_{i}"

            metadata = {
                "laq_num": str(laq_num),
                "type": "annexure",
                "annexure_label": annexure_label,
            }
            if extra_meta:
                metadata.update(extra_meta)

            self.collection.add(
                ids=[doc_id],
                embeddings=[embedding],
                metadatas=[metadata],
                documents=[content_text],
            )
            return doc_id
        except Exception as e:
            raise DatabaseError(f"Failed to store annexure: {e}") from e

    def get_annexures_for_laq(self, laq_num: str) -> Dict:
        """Retrieve annexure documents for the given LAQ number."""
        try:
            where_clause = {"$and": [{"laq_num": str(laq_num)}, {"type": "annexure"}]}
            return self.collection.get(
                where=where_clause,
                include=["metadatas", "documents"],
            )
        except Exception as e:
            raise DatabaseError(f"Failed to fetch annexures: {e}") from e

    def annexure_already_uploaded(self, laq_num: str, annexure_label: str) -> bool:
        """Check if an annexure with the given LAQ number and label already exists.
        
        Args:
            laq_num: LAQ number
            annexure_label: Annexure label to check
            
        Returns:
            True if annexure already exists, False otherwise
        """
        try:
            where_clause = {
                "$and": [
                    {"laq_num": str(laq_num)},
                    {"type": "annexure"},
                    {"annexure_label": annexure_label}
                ]
            }
            results = self.collection.get(where=where_clause, include=[])
            return len(results.get("ids", [])) > 0
        except Exception as e:
            raise DatabaseError(f"Failed to check annexure existence: {e}") from e    
    def _extract_annexure_labels(self, text: str) -> List[str]:
        """Heuristically extract annexure labels from text.

        Examples: "Annexure - I", "Annexure-I", "Annexure II"
        """
        import re

        if not text:
            return []
        # More specific pattern: "Annexure" (exactly, not "annexures") followed by optional separator and label
        # Use word boundaries to avoid matching plurals
        pattern = re.compile(r"\bAnnexure\b\s*[-–]?\s*([A-Za-z0-9]+)", re.IGNORECASE)
        labels = pattern.findall(text)
        # Normalize: strip spaces
        return [lbl.strip() for lbl in labels]

    def search(
        self,
        query_embedding: List[float],
        n_results: Optional[int] = None,
        where: Optional[Dict] = None,
    ) -> Dict:
        """Search for similar Q&A pairs.

        Args:
            query_embedding: Embedding vector for the query
            n_results: Number of results to return (uses config default if None)

        Returns:
            Dictionary with search results including IDs, distances, and metadata

        Raises:
            DatabaseError: If search operation fails
        """
        if n_results is None:
            n_results = self.config.search_top_k

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where,
                include=["distances", "metadatas", "documents"],
            )
            return results
        except Exception as e:
            raise DatabaseError(f"Search failed: {e}") from e

    def filter_by_relevance(
        self, results: Dict, threshold: Optional[float] = None
    ) -> Tuple[List, List, List, List]:
        """Filter search results by similarity threshold.

        Args:
            results: Raw search results from ChromaDB
            threshold: Similarity threshold (0-1), uses config default if None

        Returns:
            Tuple of (filtered_ids, filtered_distances, filtered_metadatas, filtered_documents)
        """
        if threshold is None:
            threshold = self.config.similarity_threshold

        if not results["ids"] or not results["ids"][0]:
            return [], [], [], []

        filtered_ids = []
        filtered_distances = []
        filtered_metadatas = []
        filtered_documents = []

        for i, (doc_id, dist) in enumerate(
            zip(results["ids"][0], results["distances"][0])
        ):
            # Convert distance to similarity score (0-1)
            similarity = 1 - dist

            if similarity >= threshold:
                filtered_ids.append(doc_id)
                filtered_distances.append(dist)
                filtered_metadatas.append(results["metadatas"][0][i])
                if "documents" in results and results["documents"]:
                    filtered_documents.append(results["documents"][0][i])

        return (
            filtered_ids,
            filtered_distances,
            filtered_metadatas,
            filtered_documents,
        )

    def clear(self) -> None:
        """Clear all data from the database.

        Raises:
            DatabaseError: If clear operation fails
        """
        try:
            self.client.delete_collection(self.config.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.config.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as e:
            raise DatabaseError(f"Failed to clear database: {e}") from e

    def get_count(self) -> int:
        """Get the total number of documents in the collection.

        Returns:
            Number of documents
        """
        try:
            return self.collection.count()
        except Exception as e:
            print(f"⚠️ Failed to get count: {e}")
            return 0

    def _id_exists(self, doc_id: str) -> bool:
        """Check if a document ID already exists in the collection.

        Args:
            doc_id: Document ID to check

        Returns:
            True if ID exists, False otherwise
        """
        try:
            result = self.collection.get(ids=[doc_id])
            return len(result["ids"]) > 0
        except:
            return False

    def pdf_already_processed(self, pdf_name: str, laq_number: str = None) -> bool:
        """Check if a PDF has already been processed and stored.

        Args:
            pdf_name: Name of the PDF file
            laq_number: Optional LAQ number for more specific check

        Returns:
            True if PDF already processed, False otherwise
        """
        try:
            if laq_number:
                # Check for specific LAQ number
                doc_id_prefix = f"{Path(pdf_name).stem}_{laq_number}_qa"
                result = self.collection.get(
                    where={"pdf": pdf_name, "laq_num": str(laq_number)}
                )
            else:
                # Check for any documents from this PDF
                result = self.collection.get(where={"pdf": pdf_name})

            return len(result["ids"]) > 0
        except Exception as e:
            print(f"⚠️ Error checking if PDF processed: {e}")
            return False

    def get_pdf_qa_count(self, pdf_name: str) -> int:
        """Get the number of Q&A pairs stored for a specific PDF.

        Args:
            pdf_name: Name of the PDF file

        Returns:
            Number of Q&A pairs from this PDF
        """
        try:
            result = self.collection.get(where={"pdf": pdf_name})
            return len(result["ids"])
        except Exception as e:
            print(f"⚠️ Error getting PDF Q&A count: {e}")
            return 0


class AnnexureDatabase:
    """Manages a dedicated ChromaDB collection for annexure row chunks."""

    def __init__(self, config: Config):
        self.config = config
        try:
            self.client = chromadb.PersistentClient(
                path=str(config.db_path),
                settings=Settings(anonymized_telemetry=False),
            )
            self.collection: Collection = self.client.get_or_create_collection(
                name=config.annexure_collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as e:
            raise DatabaseError(f"Failed to initialize annexure database: {e}") from e

    def store_row_chunks(
        self,
        annexure_id: str,
        chunk_texts: List[str],
        metadatas: List[Dict],
        embeddings: List[List[float]],
    ) -> List[str]:
        """Store annexure rows as individual vector entries.

        Returns list of stored document IDs.
        """
        if not (len(chunk_texts) == len(metadatas) == len(embeddings)):
            raise ValueError("chunk_texts, metadatas, embeddings must align")

        ids: List[str] = []
        for idx, _ in enumerate(chunk_texts, 1):
            base_id = f"{annexure_id}_{idx}"
            doc_id = base_id
            suffix = 1
            while self._id_exists(doc_id):
                suffix += 1
                doc_id = f"{base_id}_{suffix}"
            ids.append(doc_id)

        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=chunk_texts,
            )
        except Exception as e:
            raise DatabaseError(f"Failed to store annexure rows: {e}") from e

        return ids

    def search(
        self,
        query_embedding: List[float],
        n_results: Optional[int] = None,
        where: Optional[Dict] = None,
    ) -> Dict:
        """Semantic search within annexure rows."""
        if n_results is None:
            n_results = self.config.annexure_search_top_k

        try:
            return self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where,
                include=["distances", "metadatas", "documents"],
            )
        except Exception as e:
            raise DatabaseError(f"Annexure search failed: {e}") from e

    def filter_by_relevance(
        self, results: Dict, threshold: Optional[float] = None
    ) -> Tuple[List, List, List, List]:
        """Filter annexure search results by similarity threshold."""
        if threshold is None:
            threshold = self.config.annexure_similarity_threshold

        if not results.get("ids") or not results["ids"][0]:
            return [], [], [], []

        filtered_ids: List[str] = []
        filtered_distances: List[float] = []
        filtered_metadatas: List[Dict] = []
        filtered_documents: List[str] = []

        for i, (doc_id, dist) in enumerate(
            zip(results["ids"][0], results["distances"][0])
        ):
            similarity = 1 - dist
            if similarity >= threshold:
                filtered_ids.append(doc_id)
                filtered_distances.append(dist)
                filtered_metadatas.append(results["metadatas"][0][i])
                if results.get("documents"):
                    filtered_documents.append(results["documents"][0][i])

        return filtered_ids, filtered_distances, filtered_metadatas, filtered_documents

    def get_by_laq_num(self, laq_num: str) -> Dict:
        """Fetch annexure rows tied to a LAQ number."""
        try:
            return self.collection.get(
                where={"laq_num": str(laq_num)}, include=["metadatas", "documents"]
            )
        except Exception as e:
            raise DatabaseError(f"Failed to fetch annexures for LAQ {laq_num}: {e}")

    def annexure_exists(self, laq_num: str, annexure_label: str) -> bool:
        """Check if an annexure (by label) is already stored for a LAQ."""
        try:
            result = self.collection.get(
                where={
                    "$and": [
                        {"laq_num": str(laq_num)},
                        {"annexure_label": annexure_label},
                    ]
                }
            )
            return bool(result.get("ids"))
        except Exception as e:
            raise DatabaseError(f"Failed to check annexure existence: {e}") from e

    def _id_exists(self, doc_id: str) -> bool:
        try:
            result = self.collection.get(ids=[doc_id])
            return len(result.get("ids", [])) > 0
        except Exception:
            return False

    def delete_annexures_for_laq(self, laq_num: str) -> int:
        """Delete ALL annexures for a specific LAQ.
        
        Args:
            laq_num: LAQ number whose annexures to delete
            
        Returns:
            Number of annexure rows deleted
            
        Raises:
            DatabaseError: If deletion fails
        """
        try:
            # Get all annexure IDs for this LAQ
            results = self.collection.get(
                where={"laq_num": str(laq_num)},
                include=[]
            )
            
            ids_to_delete = results.get("ids", [])
            if not ids_to_delete:
                return 0
            
            # Delete all matching documents
            self.collection.delete(ids=ids_to_delete)
            return len(ids_to_delete)
            
        except Exception as e:
            raise DatabaseError(f"Failed to delete annexures for LAQ {laq_num}: {e}") from e

    def delete_annexure_by_label(self, laq_num: str, annexure_label: str) -> int:
        """Delete a specific annexure by label for a LAQ.
        
        Args:
            laq_num: LAQ number
            annexure_label: Label of the annexure to delete
            
        Returns:
            Number of rows deleted
            
        Raises:
            DatabaseError: If deletion fails
        """
        try:
            # Get all annexure rows matching this label and LAQ
            results = self.collection.get(
                where={
                    "$and": [
                        {"laq_num": str(laq_num)},
                        {"annexure_label": annexure_label},
                    ]
                },
                include=[]
            )
            
            ids_to_delete = results.get("ids", [])
            if not ids_to_delete:
                return 0
            
            # Delete all matching documents
            self.collection.delete(ids=ids_to_delete)
            return len(ids_to_delete)
            
        except Exception as e:
            raise DatabaseError(
                f"Failed to delete annexure '{annexure_label}' for LAQ {laq_num}: {e}"
            ) from e