"""Annexure upload API endpoint for Excel files."""

import shutil
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.models.schemas import AnnexureUploadResponse
from app.services.annexure_rag import AnnexureRAGError, AnnexureRAGService
from app.services.config import Config
from app.services.database import AnnexureDatabase, DatabaseError
from app.services.embeddings import EmbeddingError, EmbeddingService
from app.services.excel_processor import ExcelProcessingError
from app.services.validation import ValidationError, ValidationService

router = APIRouter()


@router.post("/upload", response_model=AnnexureUploadResponse)
async def upload_annexure(
    file: UploadFile = File(...),
    laq_number: str = Form(None),
    department: str = Form(None),
    year: str = Form(None),
    district: str = Form(None),
    topic: str = Form(None),
    source: str = Form("excel_upload"),
) -> AnnexureUploadResponse:
    """
    Upload and process an annexure Excel file (.xls/.xlsx) and ingest row-level chunks.

    Steps:
    - Parse Excel rows into semantic chunks
    - Generate embeddings and store them in the annexure vector collection
    - Optionally link rows to a LAQ and store rich metadata (department/year/district/topic)

    Args:
        file: Excel file (.xls/.xlsx) to upload
        laq_number: LAQ number (optional, will try to extract from filename if not provided)
        department: Optional department metadata for filtering
        year: Optional year metadata for filtering
        district: Optional district metadata for filtering
        topic: Optional topic metadata for semantic linking
        source: Optional source tag (defaults to "excel_upload")
    """

    # Validate file type by extension first
    if not (file.filename.endswith(".xls") or file.filename.endswith(".xlsx")):
        raise HTTPException(status_code=400, detail="Only .xls/.xlsx files are allowed")

    # Extract LAQ number from filename if not provided
    # Patterns: "123_annexure.xlsx", "laq123_data.xlsx", "123.xlsx"
    import re

    extracted_laq = None
    if not laq_number:
        # Try patterns: number at start, after "laq", or standalone
        filename_stem = Path(file.filename).stem
        patterns = [
            r"^(\d+)",  # Number at start
            r"laq[_-]?(\d+)",  # "laq123" or "laq_123"
            r"(\d+)[_-]",  # "123_" pattern
        ]
        for pattern in patterns:
            match = re.search(pattern, filename_stem, re.IGNORECASE)
            if match:
                extracted_laq = match.group(1)
                break

        if not extracted_laq:
            raise HTTPException(
                status_code=400,
                detail=f"Could not extract LAQ number from filename '{file.filename}'. "
                "Please name file as '123_annexure.xlsx' or provide laq_number parameter.",
            )
        laq_number = extracted_laq

    upload_dir = Path("./uploads/annexures")
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / file.filename
    
    # Also store permanent copy for download
    stored_dir = Path("./stored_annexures")
    stored_dir.mkdir(parents=True, exist_ok=True)

    try:
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save annexure: {str(e)}"
        )

    try:
        config = Config()
        embeddings = EmbeddingService(config)
        annexure_db = AnnexureDatabase(config)
        annexure_rag = AnnexureRAGService(config, annexure_db, embeddings)
        validator = ValidationService(config)

        # Derive annexure label from filename - extract just the annexure identifier
        filename_stem = Path(file.filename).stem
        
        # Try to extract annexure label (Roman numeral or letter) from filename
        # Patterns: "I_data" → "I", "annexure_ii" → "II", "ii_summary" → "II"
        import re
        annexure_label = filename_stem
        
        # Try to extract annexure identifier from filename
        # Match patterns like: "I", "II", "III", "IV" (Roman numerals) or "A", "B", "C" (letters)
        patterns = [
            r'^([IVivXLCDM]+)',  # Roman numerals at start
            r'([IVivXLCDM]+)[\s_-]',  # Roman numerals followed by separator
            r'^([A-Za-z])[\s_-]',  # Single letter at start
            r'annexure[\s_-]*([IVivXLCDM]+)',  # After "annexure"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, filename_stem, re.IGNORECASE)
            if match:
                annexure_label = match.group(1).upper()
                break
        
        # Normalize the label to uppercase for consistency
        annexure_label = annexure_label.upper()

        # Check if this annexure was already uploaded for this LAQ
        if laq_number and annexure_db.annexure_exists(laq_number, annexure_label):
            raise HTTPException(
                status_code=409,
                detail=f"Annexure '{annexure_label}' for LAQ {laq_number} already exists in annexure collection.",
            )

        # Validate that this annexure is referenced in the LAQ PDF
        if laq_number:
            try:
                is_referenced, referenced_docs = validator.check_annexure_referenced_in_laq(
                    laq_number, annexure_label
                )

                if not is_referenced:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Annexure '{annexure_label}' is not referenced in LAQ {laq_number}. "
                        f"The answer of LAQ {laq_number} does not mention this annexure. "
                        f"Please verify the LAQ number and annexure label."
                    )
            except ValidationError as e:
                raise HTTPException(status_code=400, detail=f"Validation error: {str(e)}")

        # Generate stable annexure ID and ingest row chunks into annexure collection
        annexure_id = f"ANNX_{datetime.utcnow().year}_{uuid4().hex[:6].upper()}"
        
        # Store permanent copy with annexure_id as filename
        stored_file_path = stored_dir / f"{annexure_id}.xlsx"
        import shutil as shutil_copy
        shutil_copy.copy2(str(file_path), str(stored_file_path))
        
        extra_meta = {
            "department": department,
            "year": year,
            "district": district,
            "topic": topic,
            "annexure_file": file.filename,
            "annexure_label": annexure_label,
        }

        source_tag = source or "excel_upload"

        ingest_result = annexure_rag.ingest_excel_rows(
            annexure_id=annexure_id,
            file_path=str(file_path),
            laq_number=laq_number,
            annexure_label=annexure_label,
            extra_meta=extra_meta,
            source=source_tag,
        )

        stored_id = annexure_id

        return AnnexureUploadResponse(
            success=True,
            message=(
                f"Annexure ingested with {ingest_result['chunk_count']} row chunks (ID {stored_id})"
            ),
            laq_number=laq_number,
            annexure_label=annexure_label,
            stored_id=stored_id,
        )

    except (ExcelProcessingError, EmbeddingError, DatabaseError, AnnexureRAGError) as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        try:
            if file_path.exists():
                file_path.unlink()
        except PermissionError:
            # Windows file lock – safe to ignore or log
            pass

@router.delete("/{laq_number}")
async def delete_annexures(laq_number: str, annexure_label: str = None) -> dict:
    """
    Delete annexures for a specific LAQ.
    
    - If annexure_label is provided, deletes only that specific annexure
    - If annexure_label is not provided, deletes ALL annexures for the LAQ
    
    Args:
        laq_number: LAQ number whose annexures to delete
        annexure_label: (Optional) Specific annexure label to delete
        
    Returns:
        Dictionary with deletion status and count
    """
    try:
        config = Config()
        annexure_db = AnnexureDatabase(config)
        
        if annexure_label:
            # Delete specific annexure by label
            deleted_count = annexure_db.delete_annexure_by_label(
                laq_num=laq_number,
                annexure_label=annexure_label
            )
            
            if deleted_count == 0:
                raise HTTPException(
                    status_code=404,
                    detail=f"No annexure '{annexure_label}' found for LAQ {laq_number}"
                )
            
            return {
                "success": True,
                "message": f"Successfully deleted annexure '{annexure_label}' for LAQ {laq_number}",
                "laq_number": laq_number,
                "annexure_label": annexure_label,
                "rows_deleted": deleted_count
            }
        else:
            # Delete ALL annexures for this LAQ
            deleted_count = annexure_db.delete_annexures_for_laq(laq_num=laq_number)
            
            if deleted_count == 0:
                raise HTTPException(
                    status_code=404,
                    detail=f"No annexures found for LAQ {laq_number}"
                )
            
            return {
                "success": True,
                "message": f"Successfully deleted all annexures for LAQ {laq_number}",
                "laq_number": laq_number,
                "total_rows_deleted": deleted_count
            }
    
    except DatabaseError as e:
        raise HTTPException(
            status_code=500,
            detail=f"Database error: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting annexures: {str(e)}"
        )

@router.get("/download/{annexure_id}")
async def download_annexure(annexure_id: str):
    """Download the original Excel file for a given annexure ID.
    
    Args:
        annexure_id: The annexure ID (e.g., ANNX_2026_A1B2C3)
        
    Returns:
        FileResponse with the Excel file
    """
    stored_dir = Path("./stored_annexures")
    file_path = stored_dir / f"{annexure_id}.xlsx"
    
    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Annexure file not found for ID: {annexure_id}"
        )
    
    return FileResponse(
        path=str(file_path),
        filename=f"{annexure_id}.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

@router.get("/{laq_number}")
async def list_annexures_for_laq(laq_number: str) -> dict:
    """List annexures for a specific LAQ, grouped into table blocks.

    Returns structured blocks with `annexure_label`, `sheet_name`, `columns`, `rows`,
    and flags indicating whether an annexure was referenced in the LAQ text.
    """
    try:
        config = Config()
        annexure_db = AnnexureDatabase(config)
        embeddings = EmbeddingService(config)
        annexure_rag = AnnexureRAGService(config, annexure_db, embeddings)

        # Collect referenced annexure labels from LAQ metadata across all Q&A pairs
        referenced_labels = []
        try:
            laq_db = LAQDatabase(config)
            laq_docs = laq_db.collection.get(
                where={"$and": [{"laq_num": str(laq_number)}, {"type": {"$ne": "annexure"}}]},
                include=["metadatas"],
            )
            metas = laq_docs.get("metadatas", [])
            labels_set = set()
            for meta in metas:
                raw = meta.get("referenced_annexures", "[]")
                try:
                    parsed = json.loads(raw) if isinstance(raw, str) else raw
                    if isinstance(parsed, list):
                        for lbl in parsed:
                            if isinstance(lbl, str) and lbl.strip():
                                labels_set.add(lbl.strip().upper())
                except Exception:
                    continue
            referenced_labels = sorted(list(labels_set))
        except Exception:
            referenced_labels = []

        # Fetch all annexures for this LAQ, prioritizing referenced ones
        table_blocks = annexure_rag.get_all_annexures_for_laq(
            laq_number=laq_number,
            max_rows_per_table=200,
            prioritize_referenced=True,
            referenced_labels=referenced_labels,
        )

        # Add URLs for convenience
        for block in table_blocks:
            block["laq_url"] = f"/laq/{block.get('laq_num', '')}"
            block["annexure_url"] = f"/annexures/{block.get('annexure_id', '')}"

        return {
            "success": True,
            "laq_number": laq_number,
            "referenced_labels": referenced_labels,
            "annexures": table_blocks,
            "count": len(table_blocks),
        }
    except DatabaseError as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")
    except AnnexureRAGError as e:
        raise HTTPException(status_code=500, detail=f"Annexure retrieval error: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing annexures: {str(e)}")
