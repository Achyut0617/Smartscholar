"""Split document text into token-sized chunks with metadata for the vector store."""

import hashlib
import json
from typing import Optional
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

ENCODING_NAME = "cl100k_base"


class Chunker:

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be non-negative and smaller than chunk_size"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Token-aware splitting using tiktoken
        self.text_splitter = (
            RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                encoding_name=ENCODING_NAME,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
        )
        # RecursiveCharacterTextSplitter keeps no tokenizer of its own,
        # so hold the same encoding here for token counts.
        self._encoding = tiktoken.get_encoding(ENCODING_NAME)

    def _generate_metadata(
        self,
        chunk: str,
        document_id: str,
        chunk_order: int,
        source: Optional[str] = None,
        page_number: Optional[int] = None
    ) -> dict:

        chunk_hash = hashlib.sha256(
            chunk.encode("utf-8")
        ).hexdigest()

        return {
            "document_id": document_id,
            "chunk_id": f"{document_id}_{chunk_order}",
            "chunk_order": chunk_order,
            "text": chunk,
            "token_count": len(
                self._encoding.encode(chunk)
            ),
            "character_count": len(chunk),
            "chunk_hash": chunk_hash,
            "source": source,
            "page_number": page_number
        }

    def chunk_text(
        self,
        text: str,
        document_id: str,
        source: Optional[str] = None
    ) -> list:

        if not text or not text.strip():
            return []

        chunks = self.text_splitter.split_text(text)

        return [
            self._generate_metadata(
                chunk=chunk,
                document_id=document_id,
                chunk_order=i,
                source=source
            )
            for i, chunk in enumerate(chunks)
        ]

    def save_to_json(
        self,
        chunked_data: list,
        filename: str = "chunked_output.json"
    ):

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(
                chunked_data,
                f,
                indent=4,
                ensure_ascii=False
            )
