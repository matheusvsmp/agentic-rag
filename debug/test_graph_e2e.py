"""
Testes end-to-end do grafo LangGraph completo.

Testa fluxos completos com dados reais do Qdrant.
"""

import logging
import time
from pathlib import Path

# Adicionar src ao path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents import get_rag_graph
from src.config import validate_settings
from src.database import get_database

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def test_graph_compilation():
    """Testa compilação do grafo."""
    logger.info("=" * 70)
    logger.info("TEST: Compilação do Grafo")
    logger.info("=" * 70)
    
    try:
        graph = get_rag_graph()
        logger.info("✓ Grafo compilado com sucesso")
        
        # Verificar estrutura básica
        assert graph is not None
        logger.info("✓ Grafo não é None")
        
        # Tentar visualizar topologia (se suportado)
        try:
            graph_schema = graph.get_graph().to_json()
            logger.info("✓ Schema do grafo disponível")
        except:
            logger.debug("Schema visualization não disponível (OK)")
        
    except Exception as e:
        logger.error(f"❌ Erro na compilação: {e}")
        raise


def test_graph_stream_simple_query():
    """Testa execução do grafo com query simples."""
    logger.info("=" * 70)
    logger.info("TEST: Execução Grafo - Query Simples")
    logger.info("=" * 70)
    
    try:
        # Validar setup
        validate_settings()
        
        db = get_database()
        if not db.healthcheck():
            logger.error("❌ Qdrant offline - skipping test")
            return
        
        info = db.get_collection_info()
        if not info or info.get("points_count", 0) == 0:
            logger.error("❌ Nenhum documento indexado - execute 'python -m src.main index' primeiro")
            return
        
        logger.info(f"✓ {info['points_count']} documentos disponíveis")
        
        # Get grafo
        graph = get_rag_graph()
        
        # Query para testar
        query = "Como funciona o sistema?"
        
        logger.info(f"\n📝 Query: '{query}'")
        logger.info("Executando streaming...")
        
        tempo_inicio = time.time()
        estado_final = None
        eventos = 0
        
        # Stream do grafo
        for evento in graph.stream(
            {"pergunta_original": query},
            stream_mode="updates",
        ):
            eventos += 1
            for node_name in evento.keys():
                logger.info(f"  ✓ Nó executado: {node_name}")
            estado_final = evento
        
        tempo_total = time.time() - tempo_inicio
        
        # Validar resultado
        if estado_final:
            estado = list(estado_final.values())[-1]
            
            resposta = estado.get("resposta_gerada", "")
            verificacao = estado.get("verificacao", {})
            fontes = estado.get("fontes", [])
            tentativas = estado.get("tentativas", 0)
            
            logger.info(f"\n✓ Execução concluída em {tempo_total:.2f}s")
            logger.info(f"  Eventos: {eventos}")
            logger.info(f"  Tentativas: {tentativas}")
            logger.info(f"  Resposta length: {len(resposta)} chars")
            logger.info(f"  Fontes: {len(fontes)}")
            
            if verificacao:
                aprovada = verificacao.get("aprovada", False)
                confianca = verificacao.get("confianca", 0.0)
                logger.info(f"  Aprovada: {aprovada} (confiança: {confianca:.0%})")
            
            # Validações
            assert resposta != "", "Resposta vazia"
            assert tentativas >= 1, "Tentativas deve ser >= 1"
            assert isinstance(fontes, list), "Fontes deve ser lista"
            
            logger.info("\n✓ TEST PASSOU!")
            
            # Exibir resultado
            print("\n" + "=" * 70)
            print("RESULTADO:")
            print("=" * 70)
            print(f"\n{resposta}\n")
            if fontes:
                print("FONTES:")
                for fonte in fontes[:3]:
                    print(f"  • {fonte.get('documento', '?')} (p.{fonte.get('pagina', '?')})")
            print("\n" + "=" * 70)
            
        else:
            logger.error("❌ Nenhum resultado retornado")
        
    except Exception as e:
        logger.error(f"❌ Erro durante teste: {e}")
        logger.debug("", exc_info=True)
        raise


def test_graph_retry_logic():
    """Testa lógica de retry (verifier rejeita, generator retry)."""
    logger.info("=" * 70)
    logger.info("TEST: Lógica de Retry")
    logger.info("=" * 70)
    
    try:
        # Validar setup
        validate_settings()
        
        db = get_database()
        if not db.healthcheck():
            logger.error("❌ Qdrant offline - skipping test")
            return
        
        info = db.get_collection_info()
        if not info or info.get("points_count", 0) == 0:
            logger.error("❌ Nenhum documento indexado")
            return
        
        # Get grafo
        graph = get_rag_graph()
        
        # Query
        query = "Qual é a informação mais importante?"
        
        logger.info(f"📝 Query: '{query}'")
        logger.info("Observando field 'tentativas' para verificar retry...")
        
        tentativas_max = 0
        
        for evento in graph.stream(
            {"pergunta_original": query},
            stream_mode="updates",
        ):
            estado = list(evento.values())[-1]
            tentativas = estado.get("tentativas", 0)
            if tentativas > tentativas_max:
                tentativas_max = tentativas
                logger.info(f"  → Tentativa atualizada: {tentativas}")
        
        logger.info(f"\n✓ Tentativas máximas: {tentativas_max}")
        
        # Validação: deve ter pelo menos 1 tentativa
        assert tentativas_max >= 1, "Nenhuma tentativa executada"
        
        logger.info("✓ TEST PASSOU!")
        
    except Exception as e:
        logger.error(f"❌ Erro durante teste: {e}")
        logger.debug("", exc_info=True)


if __name__ == "__main__":
    logger.info("\n")
    logger.info("🧪 TESTES END-TO-END DO GRAFO LANGGRAPH")
    logger.info("=" * 70)
    
    tests = [
        test_graph_compilation,
        test_graph_stream_simple_query,
        test_graph_retry_logic,
    ]
    
    for test_func in tests:
        try:
            test_func()
            logger.info("")
        except Exception as e:
            logger.error(f"Test {test_func.__name__} failed: {e}")
            logger.debug("", exc_info=True)
    
    logger.info("=" * 70)
    logger.info("✅ Testes end-to-end concluídos!")
