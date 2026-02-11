"""
Search API endpoint for semantic LAQ search.
"""

import json

from fastapi import APIRouter, HTTPException

from app.models.schemas import SearchQuery, SearchResponse, SearchResult
from app.services.annexure_rag import AnnexureRAGError, AnnexureRAGService
from app.services.config import Config
from app.services.database import AnnexureDatabase, DatabaseError, LAQDatabase
from app.services.embeddings import EmbeddingService
from app.services.rag import RAGError, RAGService

router = APIRouter()


@router.post("/", response_model=SearchResponse)
async def search_laqs(query: SearchQuery) -> SearchResponse:
    """
    Perform semantic search on LAQ database.

    - Generates query embedding
    - Retrieves relevant LAQs
    - Returns ranked results with similarity scores
    - Includes associated annexures if referenced in the answer
    """

    try:
        # Initialize services
        config = Config()
        database = LAQDatabase(config)
        embedding_service = EmbeddingService(config)
        annexure_db = AnnexureDatabase(config)
        annexure_rag = AnnexureRAGService(config, annexure_db, embedding_service)
        rag_service = RAGService(
            config, database, embedding_service, annexure_database=annexure_db
        )

        # Perform search
        results = rag_service.search(
            query=query.query, top_k=query.top_k, apply_threshold=True
        )

        # Get top global annexure matches - fetch COMPLETE tables from top LAQs
        top_annexures = []
        try:
            # First, get top LAQs to understand context (year, question)
            laq_results = rag_service.search(
                query=query.query, top_k=3, apply_threshold=True
            )
            
            # Collect all annexures from these relevant LAQs
            annexed_by_laq = {}
            for laq_result in laq_results:
                laq_num = laq_result["metadata"].get("laq_num")
                if laq_num:
                    try:
                        referenced_raw = laq_result["metadata"].get("referenced_annexures", "[]")
                        try:
                            referenced_labels = json.loads(referenced_raw) if isinstance(referenced_raw, str) else referenced_raw
                        except (json.JSONDecodeError, TypeError):
                            referenced_labels = []
                        
                        # Get ALL annexures for this LAQ
                        annexures = annexure_rag.get_all_annexures_for_laq(
                            laq_number=laq_num,
                            max_rows_per_table=1000,  # Get all rows for complete context
                            prioritize_referenced=True,
                            referenced_labels=referenced_labels,
                        )
                        if annexures:
                            annexed_by_laq[laq_num] = {
                                "annexures": annexures,
                                "similarity": laq_result["similarity"],
                                "question": laq_result["metadata"].get("question", ""),
                            }
                    except (AnnexureRAGError, DatabaseError):
                        pass
            
            # Aggregate unique tables (by annexure_label + sheet_name + financial_year)
            unique_tables = {}
            for laq_num, data in annexed_by_laq.items():
                for annexure in data["annexures"]:
                    # Create a unique key for this table
                    key = (
                        annexure.get("annexure_label"),
                        annexure.get("sheet_name"),
                        annexure.get("financial_year"),
                    )
                    if key not in unique_tables:
                        unique_tables[key] = annexure
            
            # Sort by financial_year (most recent first) and limit
            top_annexures = sorted(
                unique_tables.values(),
                key=lambda x: x.get("financial_year", ""),
                reverse=True,
            )[:5]  # Show top 5 unique tables
            
            # Add URLs
            for block in top_annexures:
                block["laq_url"] = f"/laq/{block.get('laq_num', '')}"
                block["annexure_url"] = f"/annexures/{block.get('annexure_id', '')}"
        except (AnnexureRAGError, DatabaseError, RAGError):
            top_annexures = []

        # Convert to response model and fetch per-LAQ annexures using direct link
        search_results = []
        for result in results:
            metadata = result["metadata"]
            laq_num = metadata.get("laq_num")

            # Get all annexures directly linked to this LAQ via laq_num
            table_blocks = []
            if laq_num:
                try:
                    # Extract referenced annexures from metadata
                    referenced_raw = metadata.get("referenced_annexures", "[]")
                    try:
                        referenced_labels = json.loads(referenced_raw) if isinstance(referenced_raw, str) else referenced_raw
                    except (json.JSONDecodeError, TypeError):
                        referenced_labels = []

                    # Prefer relevant rows from linked annexures using the search query
                    table_blocks = annexure_rag.search_linked_annexures_from_excel(
                        query=query.query,
                        laq_number=laq_num,
                        max_rows_per_table=300,
                        min_term_hits=1,
                        context_window=15,
                    )

                    # If no relevant rows found, fall back to full tables
                    if not table_blocks:
                        table_blocks = annexure_rag.get_all_annexures_for_laq(
                            laq_number=laq_num,
                            max_rows_per_table=200,
                            prioritize_referenced=True,
                            referenced_labels=referenced_labels,
                        )

                    # Add flags and URLs to table blocks
                    for block in table_blocks:
                        block["is_referenced"] = block.get("annexure_label") in (referenced_labels or [])
                        block["laq_url"] = f"/laq/{block.get('laq_num', '')}"
                        block["annexure_url"] = f"/annexures/{block.get('annexure_id', '')}"
                except (AnnexureRAGError, DatabaseError):
                    table_blocks = []

            search_results.append(
                SearchResult(
                    question=metadata.get("question", "N/A"),
                    answer=metadata.get("answer", "N/A"),
                    metadata=metadata,
                    similarity_score=result["similarity"],
                    annexures=table_blocks,
                )
            )

        return SearchResponse(
            query=query.query, 
            results=search_results, 
            total_results=len(search_results),
            top_annexures=top_annexures
        )

    except RAGError as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")
