"""
Retriever para busca semântica em Qdrant.

Encapsula QdrantDatabase com lógica de busca específica para agentes:
- Busca iterativa por sub-perguntas
- Merge e deduplicação de resultados
- Top-K dinâmico baseado em complexidade
"""

import logging
from typing import Optional
import ollama
from ..config import settings
from ..database import QdrantDatabase, get_database
from ..models import DocumentChunk
from .llm_wrapper import OllamaClient
from .prompts import PROMPT_INTENT_ANALYZER
from .exceptions import RetrievalError

logger = logging.getLogger(__name__)


class VectorRetriever:
    """
    Retriever com busca iterativa e smart ranking.
    
    Responsabilidades:
    - Buscar chunks similares a queries
    - Executar múltiplas buscas para sub-perguntas
    - Merge + deduplicate resultados
    - Logging de scores para auditoria
    """
    
    def __init__(
        self,
        db: Optional[QdrantDatabase] = None,
        top_k_by_complexity: dict = None,
        score_threshold: float = 0.5,
    ):
        """
        Inicializa retriever.
        
        Args:
            db: QdrantDatabase instance (default: get_database())
            top_k_by_complexity: {1: 3, 2: 5, 3: 8} chunks por complexidade
            score_threshold: Score mínimo de similaridade
        """
        self.db = db or get_database()
        self.top_k_by_complexity = top_k_by_complexity or {1: 3, 2: 5, 3: 8}
        self.score_threshold = score_threshold
        self.embedding_model = settings.EMBEDDING_MODEL

        logger.info(
            f"VectorRetriever inicializado: "
            f"top_k={self.top_k_by_complexity}, "
            f"threshold={score_threshold}"
        )
    
    def search(
        self,
        query_text: str,
        complexidade: int = 1,
    ) -> list[dict]:
        """
        Busca chunks similares a uma query.
        
        Args:
            query_text: Texto da query
            complexidade: Nível (1=simples, 2=média, 3=complexa)
            
        Returns:
            Lista de chunks ordenados por score
        """
        try:
            # Determinar top-k dinâmico
            top_k = self.top_k_by_complexity.get(complexidade, 5)
            
            logger.debug(
                f"Buscando (complexidade={complexidade}, top_k={top_k}): {query_text[:50]}..."
            )
            
            # Gerar embedding da query usando Ollama
            embedding = self._embed_text(query_text)
            
            # Buscar no Qdrant
            results = self.db.search_similar(
                query_vector=embedding,
                limit=top_k,
                score_threshold=self.score_threshold,
            )
            
            # Converter hits para chunks com metadata
            chunks = []
            for hit in results:
                payload = hit.get("payload", {})
                chunk = {
                    "id": hit.get("id"),
                    "text": payload.get("text", ""),
                    "document_filename": payload.get("document_filename", ""),
                    "page_number": payload.get("page_number", 0),
                    "chunk_index": payload.get("chunk_index", 0),
                    "score": hit.get("score", 0.0),
                }
                chunks.append(chunk)
            
            logger.info(f"✓ Encontrados {len(chunks)} chunks para: {query_text[:50]}...")
            for i, chunk in enumerate(chunks, 1):
                logger.debug(
                    f"  [{i}] {chunk['document_filename']} (p.{chunk['page_number']}) "
                    f"score={chunk['score']:.3f}"
                )
            
            return chunks
            
        except Exception as e:
            logger.error(f"Erro ao buscar: {e}")
            raise RetrievalError(f"Falha na busca semântica: {e}")
    
    def search_with_sub_questions(
        self,
        sub_perguntas: list[str],
        complexidade: int = 1,
    ) -> list[dict]:
        """
        Busca iterativa com múltiplas sub-perguntas e merge de resultados.
        
        Args:
            sub_perguntas: Lista de sub-perguntas
            complexidade: Nível para determinar top-k
            
        Returns:
            Lista de chunks merged e deduplicated
        """
        logger.info(f"Buscando com {len(sub_perguntas)} sub-perguntas...")
        
        all_chunks = {}  # {id: chunk} para deduplicação
        
        for i, sub_pergunta in enumerate(sub_perguntas, 1):
            logger.debug(f"  [{i}/{len(sub_perguntas)}] {sub_pergunta}")
            
            chunks = self.search(
                query_text=sub_pergunta,
                complexidade=complexidade,
            )
            
            # Agregar por ID (deduplicar, mantendo score mais alto)
            for chunk in chunks:
                chunk_id = chunk["id"]
                if chunk_id not in all_chunks:
                    all_chunks[chunk_id] = chunk
                else:
                    # Manter score mais alto se encontrou novamente
                    if chunk["score"] > all_chunks[chunk_id]["score"]:
                        all_chunks[chunk_id] = chunk
        
        # Retornar ordenado por score
        result = sorted(
            all_chunks.values(),
            key=lambda x: x["score"],
            reverse=True
        )
        
        logger.info(f"✓ Total de chunks únicos após merge: {len(result)}")
        return result
    
    def _embed_text(self, text: str) -> list[float]:
        """
        Gera embedding de texto usando Ollama.
        
        Args:
            text: Texto para embeddar
            
        Returns:
            Vector embeding (1024 dimensões)
        """
        try:
            # ollama-py >= 0.4: ollama.embed() retorna objeto com .embeddings
            client = ollama.Client(host=settings.OLLAMA_BASE_URL)
            response = client.embed(
                model=self.embedding_model,
                input=text,
            )
            # resposta é EmbedResponse com .embeddings (list de listas)
            if hasattr(response, "embeddings"):
                embedding = response.embeddings[0]
            else:
                embedding = response.get("embeddings", [[]])[0]

            if not embedding:
                raise ValueError("Embedding vazio retornado")

            logger.debug(f"✓ Embedding gerado: {len(embedding)} dims")
            return embedding

        except Exception as e:
            logger.error(f"Erro ao gerar embedding: {e}")
            raise RetrievalError(f"Falha ao embeddar texto: {e}")


