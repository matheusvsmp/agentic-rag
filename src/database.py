"""
Gerenciamento profissional do banco vetorial Qdrant.

Responsabilidades:
- Conexão e inicialização do Qdrant
- Criação e gerenciamento de collections
- Persistência de embeddings
- Busca semântica
- Cleanup de dados obsoletos
"""

import logging
from typing import Optional, List
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

from .config import settings
from .models import EmbeddingResult
from .exceptions import DatabaseError

# Configurar logger
logger = logging.getLogger(__name__)


class QdrantDatabase:
    """
    Gerenciador do banco vetorial Qdrant.
    
    Encapsula todas as operações com o Qdrant:
    - Conexão e healthcheck
    - Criação de collections
    - Upsert (inserção/atualização) de embeddings
    - Busca semântica
    - Limpeza de dados
    """

    def __init__(
        self,
        host: str = None,
        port: int = None,
        collection_name: str = None,
        vector_size: int = None,
    ):
        """
        Initialize Qdrant client.
        
        Args:
            host: Host do Qdrant (padrão: localhost)
            port: Porta do Qdrant (padrão: 6333)
            collection_name: Nome da collection (padrão: rag_documents)
            vector_size: Dimensão dos vetores (padrão: 1024)
        """
        self.host = host or settings.QDRANT_HOST
        self.port = port or settings.QDRANT_PORT
        self.collection_name = collection_name or settings.QDRANT_COLLECTION
        self.vector_size = vector_size or settings.EMBEDDING_DIMENSION

        try:
            self.client = QdrantClient(
                host=self.host,
                port=self.port,
                timeout=30,
            )
            logger.info(f"QdrantDatabase inicializado: {self.host}:{self.port}")
        except Exception as e:
            logger.error(f"Erro ao conectar ao Qdrant: {e}")
            raise DatabaseError(f"Falha ao conectar ao Qdrant: {e}")

    def healthcheck(self) -> bool:
        """
        Verifica se o Qdrant está respondendo.
        
        Returns:
            True se saudável, False caso contrário
        """
        try:
            info = self.client.get_collections()
            logger.debug("✓ Qdrant healthcheck OK")
            return True
        except Exception as e:
            logger.error(f"Healthcheck falhou: {e}")
            return False

    def create_collection_if_not_exists(self) -> bool:
        """
        Cria a collection se não existir.
        
        Returns:
            True se foi criada, False se já existia
        """
        try:
            existing = [c.name for c in self.client.get_collections().collections]

            if self.collection_name in existing:
                logger.info(f"✓ Collection existe: {self.collection_name}")
                return False

            # Criar nova collection
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(f"✅ Collection criada: {self.collection_name}")
            return True

        except Exception as e:
            logger.error(f"Erro ao criar collection: {e}")
            raise DatabaseError(f"Falha ao criar collection: {e}")

    def delete_chunks_by_document(self, document_filename: str):
        """
        Deleta todos os chunks de um documento específico.
        Útil ao reprocessar um documento que foi modificado.
        
        Args:
            document_filename: Nome do arquivo a limpar
        """
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="document_filename",
                            match=MatchValue(value=document_filename),
                        )
                    ]
                ),
            )
            logger.info(f"🗑️  Chunks deletados: {document_filename}")
        except Exception as e:
            logger.warning(f"Erro ao deletar chunks de {document_filename}: {e}")

    def upsert_embeddings(
        self,
        embedding_results: List[EmbeddingResult],
    ) -> int:
        """
        Persiste lista de embeddings no Qdrant.
        
        Args:
            embedding_results: Lista de EmbeddingResult (chunk + vetor)
            
        Returns:
            Número de points inseridos/atualizados
        """
        if not embedding_results:
            logger.warning("Nenhum embedding para persistir")
            return 0

        try:
            points = []

            for embedding_result in embedding_results:
                chunk = embedding_result.chunk
                vector = embedding_result.embedding_vector

                point = PointStruct(
                    id=embedding_result.chunk_id,
                    vector=vector,
                    payload={
                        "document_filename": chunk.document_filename,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                        "total_chunks_in_page": chunk.total_chunks_in_page,
                        "text": chunk.text,
                        "metadata": chunk.metadata,
                        "embedding_model": embedding_result.model_name,
                        "embedding_timestamp": embedding_result.embedding_timestamp.isoformat(),
                    },
                )
                points.append(point)

            # Upsert em lote (muito mais eficiente)
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )

            logger.info(f"✅ {len(points)} embeddings persistidos no Qdrant")
            return len(points)

        except Exception as e:
            logger.error(f"Erro ao fazer upsert de embeddings: {e}")
            raise DatabaseError(f"Falha ao persistir embeddings: {e}")

    def search_similar(
        self,
        query_vector: List[float],
        limit: int = 5,
        score_threshold: float = 0.5,
    ) -> List[dict]:
        """
        Busca semântica no banco vetorial.
        
        Args:
            query_vector: Vetor de embedding da query
            limit: Número máximo de resultados
            score_threshold: Score mínimo de similaridade (0-2 para cosine)
            
        Returns:
            Lista de dicts com payload dos chunks mais similares
        """
        try:
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=limit,
                score_threshold=score_threshold,
            )

            hits = []
            for hit in results:
                hits.append({
                    "id": hit.id,
                    "score": hit.score,
                    "payload": hit.payload,
                })

            logger.debug(f"Busca retornou {len(hits)} resultados")
            return hits

        except Exception as e:
            logger.error(f"Erro na busca semântica: {e}")
            raise DatabaseError(f"Falha na busca: {e}")

    def get_collection_info(self) -> dict:
        """
        Obtém informações sobre a collection.
        
        Returns:
            Dicts com estatísticas (count, etc)
        """
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "name": self.collection_name,
                "points_count": info.points_count,
                "status": str(info.status),
            }
        except Exception as e:
            logger.error(f"Erro ao obter info da collection: {e}")
            return {}

    def delete_collection(self) -> bool:
        """
        Deleta a collection inteira (CUIDADO: irreversível!).
        
        Returns:
            True se deletado com sucesso
        """
        try:
            self.client.delete_collection(self.collection_name)
            logger.warning(f"⚠️  Collection deletada: {self.collection_name}")
            return True
        except Exception as e:
            logger.error(f"Erro ao deletar collection: {e}")
            return False


# Criar instância singleton global
_database_instance: Optional[QdrantDatabase] = None


def get_database() -> QdrantDatabase:
    """
    Obtém (ou cria) a instância global do QdrantDatabase.
    
    Returns:
        Instância singleton de QdrantDatabase
    """
    global _database_instance
    if _database_instance is None:
        _database_instance = QdrantDatabase()
    return _database_instance


# Funções de compatibilidade com API antiga (deprecated)
def criar_colecao_se_nao_existe():
    """Função legada para manter compatibilidade."""
    db = get_database()
    db.create_collection_if_not_exists()


def deletar_chunks_do_arquivo(nome_arquivo: str):
    """Função legada para manter compatibilidade."""
    db = get_database()
    db.delete_chunks_by_document(nome_arquivo)


def salvar_chunks_no_qdrant(chunks: list[dict], nome_arquivo: str):
    """
    Função legada (DEPRECATED).
    Use: upsert_embeddings() com EmbeddingResult ao invés disso.
    """
    logger.warning("⚠️  salvar_chunks_no_qdrant() está deprecated. Use EmbeddingResult + upsert_embeddings()")
