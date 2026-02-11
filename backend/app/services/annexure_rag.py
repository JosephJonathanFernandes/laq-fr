"""RAG helpers dedicated to annexure ingestion and retrieval."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from app.services.config import Config
from app.services.database import AnnexureDatabase
from app.services.embeddings import EmbeddingService
from app.services.excel_processor import ExcelProcessor, ExcelProcessingError


class AnnexureRAGError(Exception):
    """Raised when annexure RAG operations fail."""

    pass


class AnnexureRAGService:
    """Handles annexure ingestion and semantic retrieval."""

    def __init__(
        self,
        config: Config,
        annexure_db: AnnexureDatabase,
        embedding_service: EmbeddingService,
    ) -> None:
        self.config = config
        self.annexure_db = annexure_db
        self.embeddings = embedding_service
        self._excel = ExcelProcessor()
        self._annexure_cache_dir = Path("./cache/annexure_rows")
        self._annexure_cache_dir.mkdir(parents=True, exist_ok=True)

    def ingest_excel_rows(
        self,
        annexure_id: str,
        file_path: str,
        laq_number: Optional[str] = None,
        annexure_label: Optional[str] = None,
        extra_meta: Optional[Dict] = None,
        source: str = "excel_upload",
    ) -> Dict:
        """Parse Excel -> row chunks -> embeddings -> store in annexure collection."""
        try:
            row_chunks = self._excel.process_excel_rows(file_path)
        except ExcelProcessingError:
            raise
        except Exception as e:  # pragma: no cover - safety net
            raise AnnexureRAGError(f"Unexpected error parsing Excel: {e}") from e

        if not row_chunks:
            raise AnnexureRAGError("Excel file is empty after cleaning rows")

        chunk_texts = [chunk["text"] for chunk in row_chunks]
        metadatas: List[Dict] = []
        base_meta = {"annexure_id": annexure_id, "source": source}
        if laq_number:
            base_meta["laq_num"] = str(laq_number)
        if annexure_label:
            base_meta["annexure_label"] = annexure_label
        if extra_meta:
            for key, value in extra_meta.items():
                if value is None:
                    continue
                base_meta[key] = value

        for chunk in row_chunks:
            meta = {
                **base_meta,
                "sheet_name": chunk.get("sheet_name"),
                "row_index": chunk.get("row_index"),
                "row_number": chunk.get("row_number"),
                "column_count": chunk.get("column_count"),
                "non_empty_values": chunk.get("non_empty_values"),
                "financial_year": chunk.get("financial_year", ""),
                "department": chunk.get("department", ""),
                "row_data": json.dumps(chunk.get("row_data", {})),
            }
            metadatas.append(meta)

        embeddings = self.embeddings.embed_batch(chunk_texts)
        stored_ids = self.annexure_db.store_row_chunks(
            annexure_id=annexure_id,
            chunk_texts=chunk_texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        return {
            "stored_ids": stored_ids,
            "chunk_count": len(stored_ids),
            "metadatas": metadatas,
            "documents": chunk_texts,
        }

    def search(
        self,
        query: str,
        laq_number: Optional[str] = None,
        filters: Optional[Dict] = None,
        top_k: Optional[int] = None,
        extract_filters_from_query: bool = True,
    ) -> List[Dict]:
        """Semantic search on annexure rows with optional auto-filter extraction."""
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        where = filters.copy() if filters else {}
        
        # Auto-extract filters from query if enabled
        if extract_filters_from_query:
            fy = self._extract_financial_year_from_query(query)
            dept = self._extract_department_from_query(query)
            
            if fy and "financial_year" not in where:
                where["financial_year"] = fy
            if dept and "department" not in where:
                where["department"] = dept
        
        if laq_number:
            where["laq_num"] = str(laq_number)

        query_embedding = self.embeddings.embed_text(query)
        raw = self.annexure_db.search(
            query_embedding=query_embedding,
            n_results=top_k,
            where=where if where else None,
        )

        ids, distances, metadatas, documents = self.annexure_db.filter_by_relevance(raw)
        formatted: List[Dict] = []
        for idx, doc_id in enumerate(ids):
            distance = distances[idx]
            cosine_similarity = 1 - (distance / 2)
            similarity = max(0, min(100, cosine_similarity * 100))
            formatted.append(
                {
                    "id": doc_id,
                    "similarity": round(similarity, 2),
                    "metadata": metadatas[idx],
                    "document": documents[idx] if idx < len(documents) else "",
                }
            )
        return formatted

    def get_all_annexures_for_laq(
        self,
        laq_number: str,
        max_rows_per_table: int = 100,
        prioritize_referenced: bool = True,
        referenced_labels: Optional[List[str]] = None,
    ) -> List[Dict]:
        """Fetch ALL annexures for a LAQ using the direct laq_num link.
        
        Args:
            laq_number: LAQ number to fetch annexures for
            max_rows_per_table: Maximum rows to show per table
            prioritize_referenced: Whether to show referenced annexures first
            referenced_labels: List of annexure labels mentioned in LAQ text
            
        Returns:
            List of table blocks grouped by annexure label
        """
        try:
            # Fetch all annexure rows for this LAQ
            raw_results = self.annexure_db.get_by_laq_num(laq_number)
            
            if not raw_results or not raw_results.get("metadatas"):
                return []
            
            # Group by annexure label and sheet
            groups: Dict[tuple, List[Dict]] = {}
            for idx, meta in enumerate(raw_results["metadatas"]):
                annexure_id = meta.get("annexure_id")
                annexure_label = meta.get("annexure_label", "")
                sheet_name = meta.get("sheet_name", "")
                financial_year = meta.get("financial_year", "")
                
                key = (annexure_id, annexure_label, sheet_name, financial_year)
                if key not in groups:
                    groups[key] = []
                
                row_data_str = meta.get("row_data", "{}")
                try:
                    row_data = json.loads(row_data_str)
                    groups[key].append({
                        "row_number": meta.get("row_number"),
                        "row_index": meta.get("row_index"),
                        "data": row_data,
                        "metadata": meta,
                    })
                except json.JSONDecodeError:
                    continue
            
            # Build table blocks
            table_blocks = []
            for (annexure_id, annexure_label, sheet_name, financial_year), rows in groups.items():
                if not rows:
                    continue
                
                # Sort by row_index
                rows.sort(key=lambda r: r["row_index"])
                
                # Collect all columns
                columns_set = set()
                for row in rows:
                    columns_set.update(row["data"].keys())
                columns = sorted(list(columns_set))
                
                # Limit rows if needed
                display_rows = rows[:max_rows_per_table]
                total_rows = len(rows)
                
                # Format rows for UI
                formatted_rows = [
                    {
                        "row_number": r["row_number"],
                        **r["data"]
                    }
                    for r in display_rows
                ]
                
                # Get additional metadata from first row
                first_meta = rows[0]["metadata"]
                
                table_blocks.append({
                    "annexure_id": annexure_id,
                    "annexure_file": first_meta.get("annexure_file", ""),
                    "annexure_label": annexure_label,
                    "sheet_name": sheet_name,
                    "financial_year": financial_year,
                    "department": first_meta.get("department", ""),
                    "laq_num": laq_number,
                    "columns": columns,
                    "rows": formatted_rows,
                    "total_rows": total_rows,
                    "has_more": total_rows > max_rows_per_table,
                    "row_range": (
                        rows[0]["row_number"],
                        rows[-1]["row_number"]
                    ) if rows else (0, 0),
                    "is_referenced": annexure_label in (referenced_labels or []),
                })
            
            # Sort: referenced first, then by label
            if prioritize_referenced and referenced_labels:
                table_blocks.sort(
                    key=lambda b: (
                        not b["is_referenced"],  # False (referenced) comes first
                        b["annexure_label"],
                    )
                )
            else:
                table_blocks.sort(key=lambda b: b["annexure_label"])
            
            return table_blocks
            
        except Exception as e:
            raise AnnexureRAGError(f"Failed to fetch annexures for LAQ {laq_number}: {e}")

    def build_query_from_laq(self, user_query: str, laq_metadata: Optional[Dict]) -> str:
        """Create an annexure query using LAQ question/answer context."""
        parts: List[str] = [user_query]
        if not laq_metadata:
            return " | ".join(parts)

        for key in ["question", "answer", "minister", "tabled_by", "type"]:
            value = laq_metadata.get(key)
            if value:
                parts.append(str(value))

        laq_num = laq_metadata.get("laq_num")
        if laq_num:
            parts.append(f"LAQ {laq_num}")

        # Pull referenced annexures to bias search
        ref_raw = laq_metadata.get("referenced_annexures")
        refs = self._safe_list(ref_raw)
        if refs:
            parts.extend(refs)

        # Extract simple entities (district/department/budget/minister) heuristically
        entities = self._extract_entities(
            " ".join(filter(None, [laq_metadata.get("question", ""), laq_metadata.get("answer", "")]))
        )
        parts.extend(entities)

        return " | ".join([p for p in parts if p])

    def _extract_entities(self, text: str) -> List[str]:
        if not text:
            return []
        patterns = [
            r"district\s*[:\-]?\s*([A-Za-z ]+)",
            r"department\s*[:\-]?\s*([A-Za-z ]+)",
            r"minister\s*[:\-]?\s*([A-Za-z ]+)",
            r"budget\s*[:\-]?\s*([0-9\.]+\s*(?:CR|CRORE|LAKH|LAKHS|MILLION)?)",
        ]
        entities: List[str] = []
        for pattern in patterns:
            for match in re.findall(pattern, text, flags=re.IGNORECASE):
                clean = match.strip()
                if clean:
                    entities.append(clean)
        return entities

    def _extract_financial_year_from_query(self, query: str) -> str:
        """Extract financial year from query string."""
        if not query:
            return ""
        # Patterns: 2019-20, 2019-2020, FY 2019-20, FY2019-20
        fy_pattern = re.compile(r"(?:fy)?\s*(\d{4})[-–](\d{2,4})", re.IGNORECASE)
        match = fy_pattern.search(query)
        if match:
            year1 = match.group(1)
            year2 = match.group(2)
            if len(year2) == 4:
                year2 = year2[2:]
            return f"{year1}-{year2}"
        return ""

    def _extract_department_from_query(self, query: str) -> str:
        """Extract department from query string."""
        if not query:
            return ""
        # Common department keywords
        dept_keywords = [
            "education", "health", "finance", "home", "agriculture",
            "tourism", "transport", "revenue", "forest", "industries",
            "water resources", "urban development", "rural development"
        ]
        query_lower = query.lower()
        for dept in dept_keywords:
            if dept in query_lower:
                return dept.title()
        return ""

    def search_with_grouping(
        self,
        query: str,
        laq_number: Optional[str] = None,
        filters: Optional[Dict] = None,
        top_k: Optional[int] = None,
        max_rows_per_table: int = 50,
        expand_context: bool = True,
    ) -> List[Dict]:
        """Search and group continuous rows into table blocks.
        
        Returns structured table blocks suitable for UI rendering.
        Each block contains:
        - annexure_id
        - annexure_file
        - sheet_name
        - financial_year
        - department
        - columns (list of column names)
        - rows (list of row dicts, limited to max_rows_per_table)
        - total_rows (actual count)
        - has_more (bool)
        - row_range (tuple of start, end row numbers)
        """
        # Get individual row hits - fetch many more for better context
        hits = self.search(
            query=query,
            laq_number=laq_number,
            filters=filters,
            top_k=top_k or 100,  # Fetch more to allow comprehensive grouping
            extract_filters_from_query=True,
        )
        
        if not hits:
            return []
        
        # Group by (annexure_id, sheet_name, financial_year)
        groups: Dict[tuple, List[Dict]] = {}
        for hit in hits:
            meta = hit.get("metadata", {})
            key = (
                meta.get("annexure_id"),
                meta.get("sheet_name"),
                meta.get("financial_year", ""),
            )
            if key not in groups:
                groups[key] = []
            groups[key].append(hit)
        
        # Build table blocks
        table_blocks = []
        for (annexure_id, sheet_name, financial_year), group_hits in groups.items():
            # Sort by row_index
            group_hits.sort(key=lambda h: h.get("metadata", {}).get("row_index", 0))
            
            # Extract row_data from each hit
            all_rows = []
            columns_set = set()
            
            for hit in group_hits:
                meta = hit.get("metadata", {})
                row_data_str = meta.get("row_data", "{}")
                try:
                    row_data = json.loads(row_data_str)
                    all_rows.append({
                        "row_number": meta.get("row_number"),
                        "row_index": meta.get("row_index"),
                        "data": row_data,
                        "similarity": hit.get("similarity"),
                    })
                    # Collect all columns
                    columns_set.update(row_data.keys())
                except json.JSONDecodeError:
                    continue
            
            if not all_rows:
                continue
            
            # Get first hit metadata for block info
            first_meta = group_hits[0].get("metadata", {})
            # Pull more rows for the same table/year to show richer context
            if expand_context:
                full_rows = self._fetch_rows_for_table(
                    annexure_id=annexure_id,
                    sheet_name=sheet_name,
                    financial_year=financial_year,
                )
                if full_rows and len(full_rows) > len(all_rows):
                    all_rows = full_rows
                    columns_set = set()
                    for row in all_rows:
                        columns_set.update(row["data"].keys())

            columns = sorted(list(columns_set))
            
            # Identify continuous row ranges
            row_ranges = self._identify_continuous_ranges(
                [r["row_index"] for r in all_rows]
            )
            
            # If LAQ-specific search, try to fetch complete table sections
            if laq_number and expand_context:
                row_ranges = self._expand_row_ranges(row_ranges, annexure_id, sheet_name)
            
            # Create table blocks for each continuous range
            for start_idx, end_idx in row_ranges:
                # Filter rows in this range
                range_rows = [
                    r for r in all_rows 
                    if start_idx <= r["row_index"] <= end_idx
                ]
                
                # If we have a small continuous range, try to fetch missing rows
                if expand_context and laq_number and len(range_rows) < max_rows_per_table:
                    range_rows = self._fill_missing_rows(
                        annexure_id, sheet_name, start_idx, end_idx, range_rows
                    )
                
                # Determine adaptive limit based on range size
                adaptive_limit = max_rows_per_table
                if len(range_rows) <= max_rows_per_table * 1.5:
                    # If close to limit, show all
                    adaptive_limit = len(range_rows)
                
                # Limit display rows
                display_rows = range_rows[:adaptive_limit]
                total_rows = len(range_rows)
                
                # Format rows for UI
                formatted_rows = [
                    {
                        "row_number": r["row_number"],
                        **r["data"]
                    }
                    for r in display_rows
                ]
                
                table_blocks.append({
                    "annexure_id": annexure_id,
                    "annexure_file": first_meta.get("annexure_file", ""),
                    "annexure_label": first_meta.get("annexure_label", ""),
                    "sheet_name": sheet_name,
                    "financial_year": financial_year,
                    "department": first_meta.get("department", ""),
                    "laq_num": first_meta.get("laq_num", ""),
                    "columns": columns,
                    "rows": formatted_rows,
                    "total_rows": total_rows,
                    "has_more": total_rows > max_rows_per_table,
                    "row_range": (
                        range_rows[0]["row_number"],
                        range_rows[-1]["row_number"]
                    ),
                })
        
        return table_blocks

    def search_linked_annexures_from_excel(
        self,
        query: str,
        laq_number: str,
        max_rows_per_table: int = 100,
        min_term_hits: int = 1,
        context_window: int = 10,
    ) -> List[Dict]:
        """Search linked annexure Excel files on disk and return matching rows.

        This loads rows from stored Excel files (stored_annexures) and filters
        rows by simple term matching against the query. Results are grouped into
        table blocks by annexure_id + sheet_name + financial_year.
        """
        if not query or not query.strip():
            return []

        # Fetch all annexure rows for this LAQ to discover linked annexure IDs
        raw_results = self.annexure_db.get_by_laq_num(laq_number)
        if not raw_results or not raw_results.get("metadatas"):
            return []

        linked_meta = raw_results.get("metadatas", [])
        linked_ids = {}
        for meta in linked_meta:
            annexure_id = meta.get("annexure_id")
            if annexure_id and annexure_id not in linked_ids:
                linked_ids[annexure_id] = meta

        query_terms = self._tokenize_query(query)
        if not query_terms:
            return []

        table_groups: Dict[tuple, List[Dict]] = {}
        for annexure_id, meta in linked_ids.items():
            rows = self._load_annexure_rows_from_cache_or_file(annexure_id)
            if not rows:
                continue

            # Group rows by sheet + year for better context expansion
            grouped_rows: Dict[tuple, List[Dict]] = {}
            for row in rows:
                key = (row.get("sheet_name", ""), row.get("financial_year", ""))
                grouped_rows.setdefault(key, []).append(row)

            for (sheet_name, financial_year), group_rows in grouped_rows.items():
                group_rows.sort(key=lambda r: r.get("row_index", 0))
                index_to_row = {r.get("row_index"): r for r in group_rows}
                include_indices = set()

                for row in group_rows:
                    row_text = row.get("text", "")
                    if not row_text:
                        continue

                    term_hits = self._count_term_hits(row_text, query_terms)
                    if term_hits < min_term_hits:
                        continue

                    row_index = row.get("row_index")
                    if row_index is None:
                        continue

                    start = max(0, row_index - context_window)
                    end = row_index + context_window
                    for idx in range(start, end + 1):
                        if idx in index_to_row:
                            include_indices.add(idx)

                if not include_indices:
                    continue

                key = (
                    annexure_id,
                    meta.get("annexure_label", ""),
                    sheet_name,
                    financial_year,
                )
                if key not in table_groups:
                    table_groups[key] = []

                for idx in sorted(include_indices):
                    row = index_to_row.get(idx)
                    if not row:
                        continue
                    table_groups[key].append(
                        {
                            "row_number": row.get("row_number"),
                            "row_index": row.get("row_index"),
                            "data": row.get("row_data", {}),
                            "metadata": meta,
                        }
                    )

        if not table_groups:
            return []

        table_blocks = []
        for (annexure_id, annexure_label, sheet_name, financial_year), rows in table_groups.items():
            if not rows:
                continue

            rows.sort(key=lambda r: r.get("row_index", 0))

            columns_set = set()
            for row in rows:
                columns_set.update(row.get("data", {}).keys())
            columns = sorted(list(columns_set))

            display_rows = rows[:max_rows_per_table]
            total_rows = len(rows)

            formatted_rows = [
                {
                    "row_number": r.get("row_number"),
                    **r.get("data", {}),
                }
                for r in display_rows
            ]

            first_meta = rows[0].get("metadata", {})
            table_blocks.append(
                {
                    "annexure_id": annexure_id,
                    "annexure_file": first_meta.get("annexure_file", ""),
                    "annexure_label": annexure_label,
                    "sheet_name": sheet_name,
                    "financial_year": financial_year,
                    "department": first_meta.get("department", ""),
                    "laq_num": laq_number,
                    "columns": columns,
                    "rows": formatted_rows,
                    "total_rows": total_rows,
                    "has_more": total_rows > max_rows_per_table,
                    "row_range": (
                        rows[0].get("row_number", 0),
                        rows[-1].get("row_number", 0),
                    ),
                }
            )

        return table_blocks

    def _identify_continuous_ranges(self, indices: List[int]) -> List[tuple]:
        """Identify continuous ranges from a list of row indices.
        
        Example: [1, 2, 3, 5, 6, 10] -> [(1, 3), (5, 6), (10, 10)]
        """
        if not indices:
            return []
        
        sorted_indices = sorted(set(indices))
        ranges = []
        start = sorted_indices[0]
        end = sorted_indices[0]
        
        for i in range(1, len(sorted_indices)):
            if sorted_indices[i] == end + 1:
                # Continue range
                end = sorted_indices[i]
            else:
                # Break in sequence, save current range
                ranges.append((start, end))
                start = sorted_indices[i]
                end = sorted_indices[i]
        
        # Add final range
        ranges.append((start, end))
        return ranges

    def _expand_row_ranges(
        self, 
        ranges: List[tuple], 
        annexure_id: str, 
        sheet_name: str, 
        max_gap: int = 5
    ) -> List[tuple]:
        """Expand row ranges to include nearby rows for better context.
        Merge ranges that are close together.
        """
        if not ranges:
            return []
        
        expanded = []
        current_start, current_end = ranges[0]
        
        for i in range(1, len(ranges)):
            next_start, next_end = ranges[i]
            # If gap is small, merge ranges
            if next_start - current_end <= max_gap:
                current_end = next_end
            else:
                expanded.append((current_start, current_end))
                current_start, current_end = next_start, next_end
        
        expanded.append((current_start, current_end))
        return expanded
    
    def _fill_missing_rows(
        self,
        annexure_id: str,
        sheet_name: str,
        start_idx: int,
        end_idx: int,
        existing_rows: List[Dict],
    ) -> List[Dict]:
        """Fill in missing rows between start and end indices by fetching from DB."""
        # Get all row indices we already have
        existing_indices = {r["row_index"] for r in existing_rows}
        
        # Try to fetch missing rows from database
        try:
            where = {
                "annexure_id": annexure_id,
                "sheet_name": sheet_name,
            }
            
            # Fetch all rows in this range
            all_range_rows = self.annexure_db.collection.get(
                where=where,
                limit=1000,  # Reasonable limit
            )
            
            if not all_range_rows or not all_range_rows.get("metadatas"):
                return existing_rows
            
            # Extract rows in our range
            filled_rows = list(existing_rows)
            for idx, meta in enumerate(all_range_rows["metadatas"]):
                row_idx = meta.get("row_index")
                if row_idx and start_idx <= row_idx <= end_idx and row_idx not in existing_indices:
                    row_data_str = meta.get("row_data", "{}")
                    try:
                        row_data = json.loads(row_data_str)
                        filled_rows.append({
                            "row_number": meta.get("row_number"),
                            "row_index": row_idx,
                            "data": row_data,
                            "similarity": 0,  # Not from search, so no similarity
                        })
                        existing_indices.add(row_idx)
                    except json.JSONDecodeError:
                        continue
            
            # Sort by row_index
            filled_rows.sort(key=lambda r: r["row_index"])
            return filled_rows
            
        except Exception:
            # If fetching fails, return what we have
            return existing_rows

    def _fetch_rows_for_table(
        self,
        annexure_id: str,
        sheet_name: str,
        financial_year: str,
        limit: int = 5000,
    ) -> List[Dict]:
        """Fetch all rows for a table, optionally constrained by financial year."""
        try:
            where = {
                "annexure_id": annexure_id,
                "sheet_name": sheet_name,
            }
            if financial_year:
                where["financial_year"] = financial_year

            results = self.annexure_db.collection.get(where=where, limit=limit)
            if not results or not results.get("metadatas"):
                return []

            rows: List[Dict] = []
            for meta in results.get("metadatas", []):
                row_data_str = meta.get("row_data", "{}")
                try:
                    row_data = json.loads(row_data_str)
                except json.JSONDecodeError:
                    continue
                rows.append(
                    {
                        "row_number": meta.get("row_number"),
                        "row_index": meta.get("row_index"),
                        "data": row_data,
                        "similarity": 0,
                    }
                )

            rows.sort(key=lambda r: r["row_index"])
            return rows
        except Exception:
            return []

    def _annexure_file_path(self, annexure_id: str) -> Path:
        return Path("./stored_annexures") / f"{annexure_id}.xlsx"

    def _cache_path(self, annexure_id: str) -> Path:
        return self._annexure_cache_dir / f"{annexure_id}.json"

    def _load_annexure_rows_from_cache_or_file(self, annexure_id: str) -> List[Dict]:
        source_path = self._annexure_file_path(annexure_id)
        cache_path = self._cache_path(annexure_id)

        if cache_path.exists() and source_path.exists():
            try:
                if cache_path.stat().st_mtime >= source_path.stat().st_mtime:
                    with cache_path.open("r", encoding="utf-8") as handle:
                        cached = json.load(handle)
                    if isinstance(cached, list):
                        return cached
            except Exception:
                pass

        if not source_path.exists():
            return []

        try:
            rows = self._excel.process_excel_rows(str(source_path))
        except Exception:
            return []

        try:
            with cache_path.open("w", encoding="utf-8") as handle:
                json.dump(rows, handle)
        except Exception:
            pass

        return rows

    def _tokenize_query(self, query: str) -> List[str]:
        clean = re.sub(r"[^A-Za-z0-9\s]", " ", query.lower())
        terms = [t for t in clean.split() if len(t) > 2]
        # Deduplicate while preserving order
        seen = set()
        deduped = []
        for term in terms:
            if term not in seen:
                deduped.append(term)
                seen.add(term)
        return deduped

    def _count_term_hits(self, text: str, terms: List[str]) -> int:
        if not text or not terms:
            return 0
        text_lower = text.lower()
        return sum(1 for term in terms if term in text_lower)
    
    def _safe_list(self, value: Optional[object]) -> List[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                return []
        return []
