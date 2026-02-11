"""Excel annexure processing for LAQ RAG system."""

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


class ExcelProcessingError(Exception):
    """Raised when Excel processing fails."""

    pass


class AnnexureData:
    """Container for parsed annexure content."""

    def __init__(self, file_name: str, sheets: List[Dict[str, Any]]):
        self.file_name = file_name
        self.sheets = sheets

    def to_text(self, max_chars: int | None = 4000) -> str:
        """Render annexure content to a readable text block.

        If max_chars is None, return the full content.
        """
        parts: List[str] = []
        parts.append(f"Annexure File: {self.file_name}")
        for sheet in self.sheets:
            parts.append(f"\nSheet: {sheet['name']}")
            parts.append(sheet["markdown"])
        text = "\n\n".join(parts)
        if max_chars is None:
            return text
        return text[:max_chars]


class ExcelProcessor:
    """Parses .xls/.xlsx annexure files into structured text."""

    def __init__(self) -> None:
        pass

    def validate_excel_file(self, file_path: str) -> Path:
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise ExcelProcessingError(f"File not found: {file_path}")
        if path.suffix.lower() not in (".xls", ".xlsx"):
            raise ExcelProcessingError(
                f"Unsupported file type: {path.suffix} (expected .xls or .xlsx)"
            )
        return path

    def _sheet_to_markdown(
        self, df: pd.DataFrame, max_rows: int = 50, max_cols: int = 50
    ) -> str:
        # Trim oversized sheets
        df = df.iloc[:max_rows, :max_cols]
        # Replace NaNs for readability
        df = df.fillna("")
        # Build a simple Markdown table
        headers = " | ".join(map(str, df.columns.tolist()))
        separator = " | ".join(["---"] * len(df.columns))
        rows = [" | ".join(map(lambda x: str(x), row)) for row in df.values.tolist()]
        md = [headers, separator, *rows]
        return "\n".join(md)

    def _normalize_column_name(self, col: str) -> str:
        """Normalize column names for consistency."""
        if not col:
            return "column"
        # Convert to string, lowercase, strip, replace spaces/special chars
        normalized = str(col).lower().strip()
        normalized = normalized.replace(" ", "_").replace("-", "_")
        # Remove special characters except underscore
        normalized = "".join(c for c in normalized if c.isalnum() or c == "_")
        return normalized or "column"

    def _extract_financial_year(self, row_data: Dict[str, Any]) -> str:
        """Extract financial year from row data if present."""
        import re
        # Common patterns: 2019-20, 2019-2020, FY 2019-20, FY2019-20
        fy_pattern = re.compile(r"(?:fy)?\s*(\d{4})[-–](\d{2,4})", re.IGNORECASE)
        
        # Check all values in the row
        for key, value in row_data.items():
            if value and isinstance(value, str):
                match = fy_pattern.search(value)
                if match:
                    year1 = match.group(1)
                    year2 = match.group(2)
                    # Normalize to YYYY-YY format
                    if len(year2) == 4:
                        year2 = year2[2:]
                    return f"{year1}-{year2}"
            # Check column names too
            if key and isinstance(key, str):
                match = fy_pattern.search(key)
                if match:
                    year1 = match.group(1)
                    year2 = match.group(2)
                    if len(year2) == 4:
                        year2 = year2[2:]
                    return f"{year1}-{year2}"
        return ""

    def _extract_department(self, row_data: Dict[str, Any]) -> str:
        """Extract department from row data if present."""
        # Common department column names
        dept_keys = [
            "department", "dept", "ministry", "ministry_department",
            "department_name", "dept_name", "ministry_name"
        ]
        
        for key, value in row_data.items():
            if key and isinstance(key, str):
                normalized_key = key.lower().strip()
                if any(dept_key in normalized_key for dept_key in dept_keys):
                    if value and isinstance(value, str):
                        return value.strip()
        return ""

    def process_excel_rows(self, file_path: str) -> List[Dict[str, Any]]:
        """Convert each Excel row to a semantic chunk for embeddings.

        Each chunk includes:
        - text: semantic representation for embeddings
        - row_data: full row as dict for table reconstruction
        - financial_year: extracted if present
        - department: extracted if present
        """
        path = self.validate_excel_file(file_path)

        try:
            chunks: List[Dict[str, Any]] = []
            with pd.ExcelFile(path) as xls:
                for sheet_name in xls.sheet_names:
                    df = xls.parse(sheet_name)
                    
                    # Normalize column names
                    df.columns = [self._normalize_column_name(col) for col in df.columns]
                    
                    # Fill NaN with empty strings
                    df = df.fillna("")

                    for row_number, (_, row) in enumerate(df.iterrows(), start=1):
                        # Build row_data dict (for table reconstruction)
                        row_data = {col: str(row[col]).strip() for col in df.columns}
                        
                        # Count non-empty values
                        non_empty = sum(1 for v in row_data.values() if v)
                        
                        if non_empty == 0:
                            # Skip empty rows
                            continue

                        # Build semantic text for embedding
                        values = [f"{col}: {val}" for col, val in row_data.items() if val]
                        row_text = " | ".join(values).strip()

                        # Extract metadata
                        financial_year = self._extract_financial_year(row_data)
                        department = self._extract_department(row_data)

                        chunks.append(
                            {
                                "text": row_text,
                                "row_data": row_data,
                                "sheet_name": sheet_name,
                                "row_index": row_number - 1,
                                "row_number": row_number,
                                "column_count": len(df.columns),
                                "non_empty_values": non_empty,
                                "financial_year": financial_year,
                                "department": department,
                            }
                        )

            return chunks
        except Exception as e:
            raise ExcelProcessingError(f"Failed to parse Excel rows: {e}") from e

    def process_excel(self, file_path: str) -> AnnexureData:
        """Read Excel and convert sheets to markdown-like tables."""
        path = self.validate_excel_file(file_path)

        try:
            sheets: List[Dict[str, Any]] = []

            # IMPORTANT: context manager closes file handle on Windows
            with pd.ExcelFile(path) as xls:
                for sheet_name in xls.sheet_names:
                    df = xls.parse(sheet_name)
                    markdown = self._sheet_to_markdown(df)
                    sheets.append({"name": sheet_name, "markdown": markdown})

            return AnnexureData(file_name=path.name, sheets=sheets)

        except Exception as e:
            raise ExcelProcessingError(f"Failed to parse Excel: {e}") from e
