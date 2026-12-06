import pdfplumber
class TableExtractor:

    def process_pages(self, file_path: str, page_numbers: list[int]) -> list[dict]:
        if not page_numbers:
            return []

        with pdfplumber.open(file_path) as pdf:
            return [
                self.process_single_page(pdf.pages[page_num - 1])
                for page_num in page_numbers
            ]

    def process_single_page(self, page: pdfplumber.page.Page) -> dict:
        raw_tables = page.extract_tables() or []

        tables = [
            table
            for table in raw_tables
            if self.is_valid_table(table)
        ]        
        return {
            "page_number": page.page_number,
            "table_count": len(tables),
            "tables": tables,
        }

    def is_valid_table(self, table: list[list[str | None]]) -> bool:
        if len(table) < 2:
            return False

        # Check column count (using max row length in case rows are jagged)
        num_cols = max((len(row) for row in table), default=0)
        if num_cols < 2:
            return False

        total_cells = 0
        non_empty_cells = 0
        rows_with_multiple_non_empty = 0

        for row in table:
            row_non_empty = sum(1 for cell in row if cell is not None and cell.strip() != "")
            
            total_cells += len(row)
            non_empty_cells += row_non_empty

            if row_non_empty >= 2:
                rows_with_multiple_non_empty += 1

        if rows_with_multiple_non_empty < 2:
            return False

        if total_cells == 0 or (non_empty_cells / total_cells) < 0.65:
            return False

        return True
