"""
pdf_converter.py — Phase 1 Ingestion

Converts a single PDF file into a structured Markdown document.
Handles: plain text, tables (pdfplumber → GFM + LLM description),
and images/charts (GPT-4o vision → short description).

Output: one .md file per PDF in data/markdown/
"""

import base64
import logging
from io import BytesIO
from pathlib import Path

import pdfplumber
from openai import OpenAI
from PIL import Image

logger = logging.getLogger(__name__)

MIN_IMAGE_SIZE = 50  # pixels — skip decorative images smaller than this


class PDFConverter:
    def __init__(self, openai_client: OpenAI, output_dir: Path):
        """
        Args:
            openai_client: Initialized OpenAI client instance.
            output_dir: Path to data/markdown/ directory.
        """
        self.client = openai_client
        self.output_dir = output_dir

    def convert(self, pdf_path: Path) -> Path:
        """
        Top-level method. Orchestrates extraction per page, assembles
        the full Markdown string, writes the .md file.

        Returns the path of the written .md file.
        """
        stem = pdf_path.stem
        output_path = self.output_dir / f"{stem}.md"

        logger.info(f"Converting {pdf_path.name} → {output_path.name}")

        sections = [f"# {stem}\n"]

        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    try:
                        page_md = self._extract_page(page, page_num)
                        sections.append(page_md)
                    except Exception as e:
                        logger.warning(f"Skipping page {page_num} of {pdf_path.name}: {e}")
                        sections.append(f"\n## Page {page_num}\n\n[Page extraction failed]\n")
        except Exception as e:
            logger.error(f"Failed to open {pdf_path}: {e}")
            raise

        full_markdown = "\n".join(sections)
        output_path.write_text(full_markdown, encoding="utf-8")
        logger.info(f"Wrote {len(full_markdown)} chars to {output_path}")
        return output_path

    def _extract_page(self, page: pdfplumber.page.Page, page_num: int) -> str:
        """
        Processes a single pdfplumber Page object.
        Returns a Markdown string for that page, including:
          - A page-level heading: '## Page {page_num}'
          - Text paragraphs
          - Rendered Markdown tables with LLM descriptions
          - Image descriptions from GPT-4o vision
        """
        parts = [f"\n## Page {page_num}\n"]

        # Find all tables and their bounding boxes
        tables = page.find_tables()
        table_bboxes = [t.bbox for t in tables]

        # Extract text excluding table regions
        text = self._extract_text_excluding_tables(page, table_bboxes)

        # Get images
        images = self._extract_images_from_page(page)

        # Build ordered content by vertical position
        content_blocks = []

        # Add text block (top of page)
        if text and text.strip():
            content_blocks.append({"y": 0, "type": "text", "content": text.strip()})

        # Add tables with their vertical positions
        for table_finder in tables:
            table_data = table_finder.extract()
            if not table_data:
                continue
            y_pos = table_finder.bbox[1]
            md_table = self._render_table_as_markdown(table_data)
            if md_table:
                # Get surrounding context from page text for grounding
                context = text[:300] if text else ""
                description = self._describe_table_with_llm(md_table, context)
                content_blocks.append({
                    "y": y_pos,
                    "type": "table",
                    "content": md_table + "\n" + description
                })

        # Add image descriptions
        for i, img_bytes in enumerate(images):
            description = self._describe_image_with_vision(img_bytes, page_num)
            if description:
                content_blocks.append({
                    "y": 9999 + i,  # images go after tables/text
                    "type": "image",
                    "content": description
                })

        # Sort by vertical position and assemble
        content_blocks.sort(key=lambda b: b["y"])
        for block in content_blocks:
            parts.append(block["content"])
            parts.append("")

        return "\n".join(parts)

    def _extract_text_excluding_tables(
        self, page: pdfplumber.page.Page, table_bboxes: list
    ) -> str:
        """
        Extracts text from page regions that fall outside all table bounding boxes.
        This prevents table cell text from being duplicated in the text output.
        """
        if not table_bboxes:
            return page.extract_text(x_tolerance=3, y_tolerance=3) or ""

        page_width = page.width
        page_height = page.height

        # Build list of non-table vertical bands
        table_y_ranges = [(bbox[1], bbox[3]) for bbox in table_bboxes]
        table_y_ranges.sort(key=lambda r: r[0])

        text_parts = []
        prev_y = 0

        for y_top, y_bottom in table_y_ranges:
            if prev_y < y_top:
                crop_bbox = (0, prev_y, page_width, y_top)
                try:
                    cropped = page.crop(crop_bbox)
                    t = cropped.extract_text(x_tolerance=3, y_tolerance=3)
                    if t and t.strip():
                        text_parts.append(t.strip())
                except Exception:
                    pass
            prev_y = y_bottom

        # Text after last table
        if prev_y < page_height:
            crop_bbox = (0, prev_y, page_width, page_height)
            try:
                cropped = page.crop(crop_bbox)
                t = cropped.extract_text(x_tolerance=3, y_tolerance=3)
                if t and t.strip():
                    text_parts.append(t.strip())
            except Exception:
                pass

        return "\n\n".join(text_parts)

    def _render_table_as_markdown(self, table: list) -> str:
        """
        Converts a pdfplumber table (list of lists) to a GitHub-Flavored
        Markdown table string. First row is treated as the header row.
        Cells with None are replaced with empty string.
        """
        if not table or not table[0]:
            return ""

        def clean_cell(cell) -> str:
            if cell is None:
                return ""
            return str(cell).replace("\n", " ").replace("|", "\\|").strip()

        rows = [[clean_cell(cell) for cell in row] for row in table]

        # Ensure consistent column count
        max_cols = max(len(row) for row in rows)
        rows = [row + [""] * (max_cols - len(row)) for row in rows]

        header = rows[0]
        separator = ["---"] * max_cols
        body = rows[1:]

        lines = []
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(separator) + " |")
        for row in body:
            lines.append("| " + " | ".join(row) + " |")

        return "\n".join(lines)

    def _describe_table_with_llm(self, markdown_table: str, context: str) -> str:
        """
        Calls GPT-4o to produce a 1-2 sentence plain-English description
        of the table's content and significance.

        Returns a blockquote string: '> Table Summary: {description}'
        """
        prompt = (
            "You are analyzing a financial document table. "
            "In 1-2 sentences, describe what this table shows and its key financial significance. "
            "Be specific about metrics, time periods, and entities if visible.\n\n"
            f"Context before table:\n{context}\n\n"
            f"Table:\n{markdown_table[:1500]}"
        )

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=120,
            )
            description = response.choices[0].message.content.strip()
            return f"> Table Summary: {description}"
        except Exception as e:
            logger.warning(f"Table description failed: {e}")
            return "> Table Summary: [Description unavailable]"

    def _extract_images_from_page(self, page: pdfplumber.page.Page) -> list:
        """
        Extracts raster images embedded in the PDF page.
        Skips images smaller than MIN_IMAGE_SIZE × MIN_IMAGE_SIZE pixels.
        Returns a list of raw image bytes (PNG format).
        """
        image_bytes_list = []

        for img in page.images:
            try:
                # pdfplumber image dicts have 'stream' with raw data
                raw = img.get("stream")
                if raw is None:
                    continue

                # Get raw bytes
                if hasattr(raw, "get_data"):
                    data = raw.get_data()
                elif hasattr(raw, "read"):
                    data = raw.read()
                else:
                    data = bytes(raw)

                pil_img = Image.open(BytesIO(data))
                w, h = pil_img.size
                if w < MIN_IMAGE_SIZE or h < MIN_IMAGE_SIZE:
                    continue

                buf = BytesIO()
                pil_img.convert("RGB").save(buf, format="PNG")
                image_bytes_list.append(buf.getvalue())

            except Exception as e:
                logger.debug(f"Skipping image on page: {e}")
                continue

        return image_bytes_list

    def _describe_image_with_vision(self, image_bytes: bytes, page_num: int) -> str:
        """
        Encodes image as base64, sends to GPT-4o vision API.
        Returns a Markdown block: '> [Chart/Image p.N]: {description}'
        """
        b64 = base64.b64encode(image_bytes).decode("utf-8")

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Describe this financial chart, graph, or image in 1-2 sentences. "
                                    "Focus on what data it shows, the trend or key insight, "
                                    "and any labels or values visible. "
                                    "If it is not a financial chart, briefly describe what it is."
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{b64}",
                                    "detail": "low",
                                },
                            },
                        ],
                    }
                ],
                max_tokens=200,
            )
            description = response.choices[0].message.content.strip()
            return f"> [Chart/Image p.{page_num}]: {description}"
        except Exception as e:
            logger.warning(f"Image description failed for page {page_num}: {e}")
            return ""
