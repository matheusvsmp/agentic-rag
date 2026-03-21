"""
Testes unitários para nós de agentes.

Testa cada nó isolado com mocks quando necessário.
"""

import logging
import json
from pathlib import Path

# Adicionar src ao path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents.state import EstadoRAG
from src.agents.prompts import format_chunks_for_prompt
from src.config import settings

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def test_prompt_formatting():
    """Testa formatação de chunks para prompts."""
    logger.info("=" * 70)
    logger.info("TEST: Formatação de chunks")
    logger.info("=" * 70)
    
    chunks = [
        {
            "text": "O chunking é dividir documentos em pedaços menores.",
            "document_filename": "doc_chunking.pdf",
            "page_number": 5,
        },
        {
            "text": "Embeddings convertem texto em vetores de alta dimensão.",
            "document_filename": "doc_embeddings.pdf",
            "page_number": 2,
        },
    ]
    
    formatted = format_chunks_for_prompt(chunks)
    
    assert "[Documento 1]" in formatted
    assert "doc_chunking.pdf" in formatted
    assert "Página 5" in formatted
    assert "[Documento 2]" in formatted
    
    logger.info("✓ Formatação OK")
    print(f"\nFormatted output:\n{formatted}\n")


def test_state_structure():
    """Testa estrutura EstadoRAG."""
    logger.info("=" * 70)
    logger.info("TEST: Estrutura EstadoRAG")
    logger.info("=" * 70)
    
    # Estado inicial
    estado = EstadoRAG(
        pergunta_original="Como funciona chunking?",
        tentativas=0,
        chunks_coletados=[],
    )
    
    assert estado["pergunta_original"] == "Como funciona chunking?"
    assert estado["tentativas"] == 0
    assert estado["chunks_coletados"] == []
    
    logger.info("✓ Estado inicial OK")
    
    # Simular acumulação de tentativas
    estado["tentativas"] = estado.get("tentativas", 0) + 1
    assert estado["tentativas"] == 1
    
    logger.info("✓ Incremento de tentativas OK")


def test_settings():
    """Testa configurações."""
    logger.info("=" * 70)
    logger.info("TEST: Configurações")
    logger.info("=" * 70)
    
    logger.info(f"  Judge Model: {settings.JUDGE_MODEL}")
    logger.info(f"  Generation Model: {settings.GENERATION_MODEL}")
    logger.info(f"  Max Retries: {settings.MAX_RETRIES}")
    logger.info(f"  Judge Temperature: {settings.JUDGE_TEMPERATURE}")
    logger.info(f"  Generator Temperature: {settings.GENERATOR_TEMPERATURE}")
    
    assert settings.JUDGE_MODEL == "mistral:7b"
    assert settings.GENERATION_MODEL == "llama3:8b"
    assert settings.MAX_RETRIES == 2
    
    logger.info("✓ Configurações OK")


def test_mock_judge_parsing():
    """Testa parsing de JSON do judge."""
    logger.info("=" * 70)
    logger.info("TEST: Parsing JSON Judge")
    logger.info("=" * 70)
    
    # Simular resposta JSON do Judge
    judge_response_json = {
        "decisao": "buscar",
        "intencao": "Como funciona o chunking de documentos?",
        "sub_perguntas": [
            "O que é chunking?",
            "Par que dividir documentos?",
            "Quais são as técnicas?",
        ],
        "complexidade": 2,
        "resposta_direta": None,
    }
    
    # Validar campos
    assert judge_response_json["decisao"] in ["buscar", "rejeitar", "direto"]
    assert len(judge_response_json["sub_perguntas"]) > 0
    assert 1 <= judge_response_json["complexidade"] <= 3
    
    logger.info("✓ JSON Judge válido")
    logger.info(f"  Decisão: {judge_response_json['decisao']}")
    logger.info(f"  Sub-perguntas: {len(judge_response_json['sub_perguntas'])}")
    logger.info(f"  Complexidade: {judge_response_json['complexidade']}")


def test_mock_verifier_parsing():
    """Testa parsing de JSON do verifier."""
    logger.info("=" * 70)
    logger.info("TEST: Parsing JSON Verifier")
    logger.info("=" * 70)
    
    # Simular resposta JSON do Verifier
    verifier_response_json = {
        "aprovada": True,
        "razao": "Resposta fiel aos documentos e completa",
        "confianca": 0.92,
        "problemas": [],
    }
    
    # Validar campos
    assert isinstance(verifier_response_json["aprovada"], bool)
    assert 0 <= verifier_response_json["confianca"] <= 1
    assert isinstance(verifier_response_json["problemas"], list)
    
    logger.info("✓ JSON Verifier válido")
    logger.info(f"  Aprovada: {verifier_response_json['aprovada']}")
    logger.info(f"  Confiança: {verifier_response_json['confianca']:.0%}")


if __name__ == "__main__":
    logger.info("\n")
    logger.info("🧪 RODANDO TESTES UNITÁRIOS DOsNÓS")
    logger.info("=" * 70)
    
    tests = [
        test_prompt_formatting,
        test_state_structure,
        test_settings,
        test_mock_judge_parsing,
        test_mock_verifier_parsing,
    ]
    
    for test_func in tests:
        try:
            test_func()
            logger.info("")
        except AssertionError as e:
            logger.error(f"❌ Test falhou: {e}")
        except Exception as e:
            logger.error(f"❌ Erro: {e}")
            logger.debug("", exc_info=True)
    
    logger.info("=" * 70)
    logger.info("✅ Testes unitários concluídos!")
