"""
Exceções customizadas para o projeto RAG.

Permite tratamento fino de erros específicos do domínio
(documentos, extração, embedding, etc).
"""


class RAGException(Exception):
    """Exceção base para todas as exceções do projeto RAG."""
    pass


class DocumentNotFoundError(RAGException):
    """Levantada quando um documento não é encontrado."""
    pass


class DocumentExtractionError(RAGException):
    """Levantada quando há erro na extração de texto com Docling."""
    pass


class ChunkingError(RAGException):
    """Levantada quando há erro na criação de chunks."""
    pass


class EmbeddingError(RAGException):
    """Levantada quando há erro ao gerar embedding via Ollama."""
    pass


class DatabaseError(RAGException):
    """Levantada quando há erro ao conectar/operar com Qdrant."""
    pass


class RegistryError(RAGException):
    """Levantada quando há erro ao ler/escrever o registro de documentos."""
    pass


class ConfigurationError(RAGException):
    """Levantada quando há erro de configuração (arquivo .env, constantes, etc)."""
    pass
