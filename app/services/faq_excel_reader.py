from __future__ import annotations

from pathlib import Path
from typing import Any

from openpyxl import load_workbook


class FAQExcelError(Exception):
    pass


class FAQExcelReader:
    def read_faq_rows(self, *, file_path: str | Path) -> list[dict[str, Any]]:
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"FAQ Excel file not found: {file_path}")

        if file_path.suffix.lower() not in {".xlsx", ".xlsm"}:
            raise FAQExcelError("Only .xlsx/.xlsm files are supported for FAQ import")

        wb = load_workbook(filename=str(file_path), read_only=True, data_only=True)
        ws = wb.active

        rows: list[dict[str, Any]] = []

        for row_number, row in enumerate(ws.iter_rows(values_only=True), start=1):
            question_raw = row[0] if len(row) >= 1 else None
            answer_raw = row[1] if len(row) >= 2 else None

            question = str(question_raw).strip() if question_raw is not None else ""
            answer = str(answer_raw).strip() if answer_raw is not None else ""

            if not question and not answer:
                continue

            # Skip common header row.
            if row_number == 1:
                q_norm = question.strip().lower()
                a_norm = answer.strip().lower()

                header_question_words = {"question", "questions", "سوال", "پرسش"}
                header_answer_words = {"answer", "answers", "جواب", "پاسخ"}

                if q_norm in header_question_words and a_norm in header_answer_words:
                    continue

            if not question or not answer:
                raise FAQExcelError(
                    f"Invalid FAQ row {row_number}: both column A(question) and column B(answer) are required"
                )

            rows.append(
                {
                    "row_number": row_number,
                    "question": question,
                    "answer": answer,
                }
            )

        if not rows:
            raise FAQExcelError("No valid FAQ rows found in Excel file")

        return rows
