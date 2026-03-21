"""
Modelos de dados (Pydantic) para tipagem forte e validação.

Define estruturas imutáveis que representam:
- Informações de documento
- Blocos de texto por página
- Chunks de texto
- Resultados de embedding
"""

from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime
from pydantic import BaseModel, Field


@dataclass(frozen=True)
class DocumentInfo:
    """
    Informação imutável sobre um documento processado.
    
    Attributes:
        path: Caminho completo do arquivo
        filename: Nome do arquivo
        content_hash: Hash MD5 do conteúdo (para detectar mudanças)
        size_bytes: Tamanho do arquivo em bytes
        last_modified: Timestamp da última modificação
    """
    path: str
    filename: str
    content_hash: str
    size_bytes: int
    last_modified: datetime


@dataclass(frozen=True)
class PageBlock:
    """
    Texto extraído de uma página específica de um documento.
    
    Attributes:
        page_number: Número da página (começa em 1)
        text: Conteúdo de texto da página
        document_id: ID de referência do documento original
    """
    page_number: int
    text: str
    document_id: str


@dataclass
class DocumentChunk:
    """
    Chunk (trecho) de texto pronto para embedding.
    
    Attributes:
        text: Conteúdo do chunk (~ 500 palavras)
        page_number: Página de origem
        chunk_index: Índice do chunk dentro da página
        total_chunks_in_page: Quantos chunks essa página gerou
        document_filename: Nome do arquivo original
        metadata: Dicionário com metadados adicionais
    """
    text: str
    page_number: int
    chunk_index: int
    total_chunks_in_page: int
    document_filename: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Converte para dicionário (útil para persistência)."""
        return {
            "text": self.text,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "total_chunks_in_page": self.total_chunks_in_page,
            "document_filename": self.document_filename,
            "metadata": self.metadata,
        }


class EmbeddingResult(BaseModel):
    """
    Resultado de embedding: chunk + vetor de embedding.
    
    Attributes:
        chunk_id: ID único do chunk (gerado com UUID)
        chunk: DocumentChunk original
        embedding_vector: Lista de floats (dimensão = 1024 para mxbai-embed-large)
        model_name: Nome do modelo usado (ex: "mxbai-embed-large")
        embedding_timestamp: Quando o embedding foi gerado
    """
    chunk_id: str
    chunk: DocumentChunk
    embedding_vector: list[float]
    model_name: str
    embedding_timestamp: datetime

    class Config:
        """Permite serialização de dataclasses."""
        arbitrary_types_allowed = True


class RegistryEntry(BaseModel):
    """
    Entrada no registro (registry) de documentos processados.
    
    Attributes:
        document_path: Caminho do documento
        content_hash: Hash MD5 do conteúdo (para detectar mudanças)
        last_processed: Quando foi processado pela última vez
        chunk_count: Quantos chunks foram gerados
    """
    document_path: str
    content_hash: str
    last_processed: datetime
    chunk_count: int = Field(default=0)
