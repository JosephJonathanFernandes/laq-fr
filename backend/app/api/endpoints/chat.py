"""
Chat API endpoint for conversational LAQ queries.
"""

import json

from fastapi import APIRouter, HTTPException

from app.models.schemas import ChatQuery, ChatResponse, SearchResult
from app.services.annexure_rag import AnnexureRAGError, AnnexureRAGService
from app.services.config import Config
from app.services.database import AnnexureDatabase, DatabaseError, LAQDatabase
from app.services.embeddings import EmbeddingService
from app.services.rag import RAGError, RAGService

router = APIRouter()


@router.post("/", response_model=ChatResponse)
async def chat_with_laqs(query: ChatQuery) -> ChatResponse:
    """
    Chat with LAQ knowledge base.

    - Retrieves relevant LAQs
    - Generates contextual answer using LLM
    - Returns answer with source citations
    - Includes associated annexures for each source LAQ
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

        # Perform chat
        answer, source_results = rag_service.chat(
            query=query.question, top_k=query.top_k
        )

        # Get top global annexure matches - fetch COMPLETE tables from top LAQs
        top_annexures = []
        try:
            # Use the source_results already retrieved to understand context
            # Collect all annexures from these relevant LAQs
            annexed_by_laq = {}
            for laq_result in source_results[:3]:  # Top 3 LAQs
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
        except (AnnexureRAGError, DatabaseError):
            top_annexures = []

        # Convert sources to response model and fetch annexures
        sources = []
        
        # Only process the top/most relevant source (the one being asked about)
        if source_results:
            source = source_results[0]  # Get only the most relevant LAQ

            # Get all annexures directly linked to this LAQ via laq_num
            table_blocks = []
            metadata = source["metadata"]
            laq_num = metadata.get("laq_num")

            if laq_num:
                try:
                    # Extract referenced annexures from metadata
                    referenced_raw = metadata.get("referenced_annexures", "[]")
                    try:
                        referenced_labels = json.loads(referenced_raw) if isinstance(referenced_raw, str) else referenced_raw
                    except (json.JSONDecodeError, TypeError):
                        referenced_labels = []

                    # Prefer relevant rows from linked annexures using the user's question
                    table_blocks = annexure_rag.search_linked_annexures_from_excel(
                        query=query.question,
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

            sources.append(
                SearchResult(
                    question=metadata.get("question"),
                    answer=metadata.get("answer"),
                    metadata=metadata,
                    similarity_score=source["similarity"],
                    annexures=table_blocks,
                )
            )

        return ChatResponse(
            question=query.question, 
            answer=answer, 
            sources=sources,
            top_annexures=top_annexures
        )

    except RAGError as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")
