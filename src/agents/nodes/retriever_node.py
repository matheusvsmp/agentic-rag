"""
Nó Retriever: Busca semântica de chunks.

Responsabilidades:
- Buscar chunks similares a sub-perguntas
- Executar buscas iterativas
- Acumular e deduplicate resultados
"""

import logging
from ..state import EstadoRAG
from ..retriever import VectorRetriever
from ..exceptions import RetrievalError

logger = logging.getLogger(__name__)


def retriever_node(state: EstadoRAG) -> dict:
    """
    Nó retriever: busca chunks relevantes.
    
    Input: intencao, sub_perguntas, complexidade
    Output: chunks_coletados (acumula via operator.add)
    
    Args:
        state: EstadoRAG
        
    Returns:
        Dict com chunks_coletados (lista para acumular)
    """
    intencao = state.get("intencao", state["pergunta_original"])
    sub_perguntas = state.get("sub_perguntas", [intencao])
    complexidade = state.get("complexidade", 1)
    
    logger.info(f"🔍 Retriever buscando {len(sub_perguntas)} sub-pergunta(s)...")
    
    try:
        # Inicializar retriever
        retriever = VectorRetriever()
        
        # Buscar com sub-perguntas
        chunks = retriever.search_with_sub_questions(
            sub_perguntas=sub_perguntas,
            complexidade=complexidade,
        )
        
        if not chunks:
            logger.warning("⚠️  Nenhum chunk encontrado! Retornando lista vazia.")
        
        logger.info(f"  ✓ Total de chunks: {len(chunks)}")
        
        # Retornar chunks como lista para accumulator field (operator.add)
        return {
            "chunks_coletados": chunks,
        }
        
    except Exception as e:
        logger.error(f"❌ Erro no retriever: {e}")
        raise RetrievalError(f"Falha na busca: {e}")
