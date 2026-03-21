"""
Nó Reranker: Reordenação com Cohere.

Responsabilidades:
- Reranquear chunks com Cohere
- Selecionar top-N baseado em complexidade
- Filtrar por score mínimo
"""

import logging
from ..state import EstadoRAG
from ...reranker import CoheReranker
from ..exceptions import RerankerError
from ...config import settings

logger = logging.getLogger(__name__)


def reranker_node(state: EstadoRAG) -> dict:
    """
    Nó reranker: reordena chunks com Cohere.
    
    Input: intencao, chunks_coletados, complexidade
    Output: chunks_top
    
    Args:
        state: EstadoRAG
        
    Returns:
        Dict com chunks_top reranqueados
    """
    chunks = state.get("chunks_coletados", [])
    intencao = state.get("intencao", "")
    complexidade = state.get("complexidade", 1)
    
    if not chunks:
        logger.warning("⚠️  Nenhum chunk para reranquear")
        return {"chunks_top": []}
    
    logger.info(f"🔄 Reranker processando {len(chunks)} chunks com Cohere...")
    
    try:
        # Determinar top-N dinâmico
        top_k_map = {1: 3, 2: 5, 3: 8}
        top_n = top_k_map.get(complexidade, 5)
        
        # Inicializar Cohere Reranker
        reranker = CoheReranker()
        
        # Reranquear
        chunks_reranked = reranker.rerank(
            query=intencao,
            chunks=chunks,
            top_n=top_n,
        )
        
        logger.info(f"  ✓ Chunks após rerank: {len(chunks_reranked)}")
        
        # Retornar top chunks
        return {
            "chunks_top": chunks_reranked[:top_n],
        }
        
    except Exception as e:
        logger.error(f"❌ Erro no reranker: {e}")
        raise RerankerError(f"Falha no reranking: {e}")
