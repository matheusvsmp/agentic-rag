"""
Nó Verifier: Validação de qualidade de resposta.

Responsabilidades:
- Verificar se resposta é fiel aos documentos
- Detectar alucinações
- Avaliar completude
- Coletar fontes citadas
"""

import logging
from ..state import EstadoRAG
from ..llm_wrapper import OllamaClient
from ..prompts import PROMPT_VERIFIER, format_chunks_for_prompt
from ..exceptions import VerificationError
from ...config import settings

logger = logging.getLogger(__name__)


def verifier_node(state: EstadoRAG) -> dict:
    """
    Nó verifier: valida qualidade da resposta.
    
    Input: pergunta_original, chunks_top, resposta_gerada
    Output: verificacao (dict), fontes (list)
    
    Args:
        state: EstadoRAG
        
    Returns:
        Dict com verificacao e fontes
    """
    pergunta = state["pergunta_original"]
    chunks = state.get("chunks_top", [])
    resposta = state.get("resposta_gerada", "")
    
    logger.info(f"✅ Verifier validando resposta...")
    
    try:
        # Formatar chunks como contexto
        contexto = format_chunks_for_prompt(chunks)
        
        # Criar cliente LLM
        verifier_llm = OllamaClient(
            model_name=settings.VERIFIER_MODEL,
            temperature=settings.VERIFIER_TEMPERATURE,
        )
        
        # Preparar prompt
        prompt = PROMPT_VERIFIER.format(
            pergunta_original=pergunta,
            contexto_chunks=contexto,
            resposta_gerada=resposta,
        )
        
        # Verificar
        verificacao = verifier_llm.invoke_json(
            prompt=prompt,
            max_tokens=300,
            error_type=VerificationError,
        )
        
        # Validar campos
        aprovada = verificacao.get("aprovada", False)
        razao = verificacao.get("razao", "")
        confianca = verificacao.get("confianca", 0.0)
        problemas = verificacao.get("problemas", [])
        
        logger.info(f"  ✓ Verificação concluída")
        logger.info(f"    • Aprovada: {aprovada}")
        logger.info(f"    • Confiança: {confianca:.2%}")
        if problemas:
            logger.warning(f"    • Problemas: {', '.join(problemas)}")
        
        # Coletar fontes
        fontes = []
        for chunk in chunks:
            fonte = {
                "documento": chunk.get("document_filename", "desconhecido"),
                "pagina": chunk.get("page_number", 0),
                "score_combinado": chunk.get("score_cohere", chunk.get("score", 0.0)),
            }
            fontes.append(fonte)
        
        # Retornar verificação + fontes
        return {
            "verificacao": {
                "aprovada": aprovada,
                "razao": razao,
                "confianca": confianca,
                "problemas": problemas,
            },
            "fontes": fontes,
        }
        
    except Exception as e:
        logger.error(f"❌ Erro no verifier: {e}")
        raise VerificationError(f"Falha na verificação: {e}")
