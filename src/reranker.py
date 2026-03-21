"""
Reranker usando Cohere Rerank API.

Encapsula Cohere Rerank para reordenar chunks por relevância.
Obrigatório para garantir qualidade consistente.
"""

import logging
from typing import Optional
import cohere

from .config import settings
from .agents.exceptions import RerankerError

logger = logging.getLogger(__name__)


class CoheReranker:
    """
    Reranker profissional usando Cohere Rerank API.
    
    Responsabilidades:
    - Reordenar chunks por relevância usando Cohere
    - Tratamento de erro + logging
    - Cache opcional de scores
    """
    
    def __init__(
        self,
        api_key: str = None,
        model_name: str = "rerank-english-v2.0",
    ):
        """
        Inicializa Cohere Reranker.
        
        Args:
            api_key: Chave da API Cohere (default: COHERE_API_KEY do .env)
            model_name: Modelo Cohere to use (default: rerank-english-v2.0)
        """
        api_key = api_key or settings.COHERE_API_KEY
        
        if not api_key:
            raise RerankerError(
                "COHERE_API_KEY não definida em .env. "
                "Cohere Rerank é obrigatório para este projeto."
            )
        
        self.client = cohere.ClientV2(api_key=api_key)
        self.model_name = model_name
        
        logger.info(f"CoheReranker inicializado: model={model_name}")
    
    def rerank(
        self,
        query: str,
        chunks: list[dict],
        top_n: int = 5,
    ) -> list[dict]:
        """
        Reranqueia chunks por relevância.
        
        Args:
            query: Query em texto
            chunks: Lista de chunks com campo 'text'
            top_n: Número de chunks a retornar
            
        Returns:
            Chunks reranqueados e filtrados para top_n
        """
        if not chunks:
            logger.warning("Nenhum chunk para reranquear")
            return []
        
        try:
            # Preparar documentos para Cohere
            documents = [
                {
                    "id": str(i),
                    "text": chunk.get("text", "")[:8000],  # Limitar tamanho
                }
                for i, chunk in enumerate(chunks)
            ]
            
            logger.debug(
                f"Reranqueando {len(documents)} chunks com Cohere..."
            )
            
            # Chamar Cohere Rerank
            response = self.client.rerank(
                model=self.model_name,
                query=query,
                documents=documents,
                top_n=min(top_n, len(chunks)),
            )
            
            # Mapear resultados de volta para chunks com scores
            reranked = []
            for result in response.results:
                idx = int(result.index)
                chunk = chunks[idx].copy()
                chunk["score_cohere"] = result.relevance_score
                reranked.append(chunk)
            
            logger.info(
                f"✓ Reranqueamento Cohere concluído: "
                f"{len(chunks)} → {len(reranked)} chunks"
            )
            
            # Log dos top 3
            for i, chunk in enumerate(reranked[:3], 1):
                logger.debug(
                    f"  [{i}] {chunk.get('document_filename', '?')} "
                    f"score={chunk.get('score_cohere', 0):.3f}"
                )
            
            return reranked
            
        except Exception as e:
            logger.error(f"Erro ao reranquear com Cohere: {e}")
            raise RerankerError(f"Falha no reranking Cohere: {e}")
