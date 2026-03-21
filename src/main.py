"""
CLI principal para processamento de documentos e chat RAG.

Orquestra:
1. EmbedderPipeline: processa documentos e gera embeddings
2. QdrantDatabase: persiste embeddings no banco vetorial
3. LangGraph agents: retrieve → rerank → generate → judge
"""

import logging
import sys
from pathlib import Path
from datetime import datetime

from .config import settings, validate_settings
from .embedder_pipeline import EmbedderPipeline
from .database import get_database
from .agents import get_rag_graph


def _setup_logging() -> None:
    """
    Configura logging com dois handlers:
    - FileHandler: DEBUG completo → logs/<timestamp>.log
    - StreamHandler: INFO+ para nossos módulos, WARNING+ para libs externas
    """
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"rag_{timestamp}.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)

    # File handler — tudo vai para o arquivo (DEBUG+)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    ))
    root_logger.addHandler(fh)

    # Stream handler — INFO+ no terminal
    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.INFO)
    sh.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    root_logger.addHandler(sh)

    # Silenciar libs externas barulhentas no terminal
    for noisy in ("httpx", "httpcore", "urllib3", "qdrant_client",
                  "cohere", "langchain", "langchain_core", "langgraph",
                  "sentence_transformers", "huggingface_hub", "ollama",
                  "transformers", "filelock", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


_setup_logging()
logger = logging.getLogger(__name__)


def command_index_documents():
    """Comando: processar documentos, gerar embeddings e persistir no Qdrant."""
    logger.info("=" * 70)
    logger.info("🚀 Iniciando pipeline completo: extract → embed → index")
    logger.info("=" * 70)
    
    try:
        # 1. Validar configurações
        validate_settings()
        
        # 2. Conectar ao Qdrant e criar collection
        logger.info("\n📊 Inicializando banco vetorial Qdrant...")
        db = get_database()
        
        if not db.healthcheck():
            logger.error("❌ Qdrant não está respondendo!")
            logger.error("   Inicie com: docker compose up -d")
            return 1
        
        logger.info("   ✓ Qdrant conectado")
        db.create_collection_if_not_exists()
        
        # 3. Processar documentos
        logger.info("\n📄 Iniciando processamento de documentos...")
        pipeline = EmbedderPipeline(
            documents_dir=settings.DOCUMENTS_DIR,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            registry_path=settings.REGISTRY_FILE,
        )
        
        # 4. Processar e coletar embeddings
        all_embeddings = []
        for embedding_result in pipeline.get_embeddings_generator(skip_unchanged=True):
            all_embeddings.append(embedding_result)
        
        if not all_embeddings:
            logger.info("ℹ️  Nenhum documento novo ou modificado para processar.")
            return 0
        
        # 5. Persistir no Qdrant
        logger.info(f"\n💾 Persistindo {len(all_embeddings)} embeddings no Qdrant...")
        db.upsert_embeddings(all_embeddings)
        
        # 6. Mostrar estatísticas
        logger.info("\n" + "=" * 70)
        logger.info("📊 RESUMO DA INDEXAÇÃO")
        logger.info("=" * 70)
        logger.info(f"  📦 Chunks processados: {len(all_embeddings)}")
        
        info = db.get_collection_info()
        if info:
            logger.info(f"  📚 Total de points no Qdrant: {info['points_count']}")
            logger.info(f"  🔢 Tamanho da dimensão: {settings.EMBEDDING_DIMENSION}")
        
        logger.info("=" * 70)
        logger.info("✅ Pipeline completo finalizado com sucesso!")
        logger.info(f"\n🌐 Acesse o dashboard Qdrant: http://localhost:6334")
        
        return 0
        
    except Exception as e:
        logger.error(f"❌ Erro fatal: {e}", exc_info=True)
        return 1


def command_status():
    """Comando: exibir status do banco Qdrant."""
    logger.info("=" * 70)
    logger.info("📊 Status do Banco Vetorial Qdrant")
    logger.info("=" * 70)
    
    try:
        db = get_database()
        
        # Healthcheck
        if db.healthcheck():
            logger.info("✓ Qdrant está rodando")
        else:
            logger.error("✗ Qdrant NÃO está respondendo")
            logger.error("  Inicie com: docker compose up -d")
            return 1
        
        # Informações da collection
        info = db.get_collection_info()
        if info:
            logger.info(f"\n📚 Collection: {info['name']}")
            logger.info(f"   Points: {info['points_count']}")
            logger.info(f"   Dimensão: {settings.EMBEDDING_DIMENSION}")
            logger.info(f"   Status: {info['status']}")
        else:
            logger.warning("⚠️  Collection não foi inicializada ainda")
        
        logger.info("\n🌐 Dashboard: http://localhost:6334")
        logger.info("=" * 70)
        return 0
        
    except Exception as e:
        logger.error(f"Erro ao verificar status: {e}")
        return 1


def command_docker_up():
    """Comando: inicia o Qdrant via Docker Compose."""
    logger.info("🐳 Iniciando Qdrant com Docker Compose...")
    import subprocess
    
    try:
        result = subprocess.run(
            ["docker", "compose", "up", "-d"],
            cwd=Path(__file__).parent.parent,
            capture_output=True,
            text=True,
        )
        
        if result.returncode == 0:
            logger.info("✅ Qdrant iniciado com sucesso!")
            logger.info("   Aguarde 10 segundos para se estabilizar...")
            logger.info("🌐 Dashboard: http://localhost:6334")
            return 0
        else:
            logger.error(f"Erro: {result.stderr}")
            return 1
            
    except FileNotFoundError:
        logger.error("❌ Docker não está instalado ou não está no PATH")
        return 1


def command_docker_down():
    """Comando: para o Qdrant."""
    logger.info("🛑 Parando Qdrant...")
    import subprocess
    
    try:
        result = subprocess.run(
            ["docker", "compose", "down"],
            cwd=Path(__file__).parent.parent,
            capture_output=True,
            text=True,
        )
        
        if result.returncode == 0:
            logger.info("✓ Qdrant parado")
            return 0
        else:
            logger.error(f"Erro: {result.stderr}")
            return 1
            
    except FileNotFoundError:
        logger.error("❌ Docker não está instalado")
        return 1


def command_chat():
    """Comando: chat interativo com RAG agent."""
    print("=" * 70)
    print("🤖 Agentic RAG - Chat Interativo")
    print("=" * 70)

    try:
        # 1. Validar configurações
        validate_settings()

        # 2. Verificar Qdrant
        print("\n📊 Verificando configuração...")
        db = get_database()

        if not db.healthcheck():
            print("❌ Qdrant não está respondendo!")
            print("   Inicie com: python -m src.main docker-up")
            return 1

        print("   ✓ Qdrant conectado")
        logger.info("Qdrant conectado com sucesso")

        # Verificar se há documentos indexados
        info = db.get_collection_info()
        if not info or info.get("points_count", 0) == 0:
            print("⚠️  Nenhum documento indexado!")
            print("   Execute: python -m src.main index")
            return 1

        print(f"   ✓ {info['points_count']} documentos indexados")

        # 3. Compilar grafo
        print("\n🧠 Compilando grafo LangGraph...")
        rag_graph = get_rag_graph()
        print("   ✓ Grafo compilado")
        logger.info("Grafo LangGraph compilado")

        # 4. Loop de chat
        print("\n" + "=" * 70)
        print("Bem-vindo ao Agentic RAG! Digite suas perguntas:")
        print("(Digite 'sair' para encerrar)")
        print("=" * 70 + "\n")

        while True:
            try:
                query = input("📝 Você: ").strip()

                if query.lower() in ["sair", "exit", "quit"]:
                    print("\n👋 Até logo!")
                    logger.info("Sessão encerrada pelo usuário")
                    return 0

                if not query:
                    continue

                print("\n⏳ Processando...")
                logger.info(f"Query recebida: {query}")

                # Executar grafo
                resultado_final = None

                for evento in rag_graph.stream(
                    {"pergunta_original": query},
                    stream_mode="updates",
                ):
                    for node_name, node_state in evento.items():
                        logger.debug(f"Nó concluído: {node_name} | state keys: {list(node_state.keys())}")
                    resultado_final = evento

                # Extrair resultado final
                if resultado_final:
                    estado_final = list(resultado_final.values())[-1] if resultado_final else {}

                    resposta = estado_final.get("resposta_gerada", "")
                    verificacao = estado_final.get("verificacao", {})
                    fontes = estado_final.get("fontes", [])
                    tentativas = estado_final.get("tentativas", 0)

                    logger.info(f"Resposta gerada | tentativas={tentativas} | aprovada={verificacao.get('aprovada')}")

                    # Exibir resposta
                    print("\n" + "=" * 70)
                    print("\n🤖 Resposta:\n")
                    print(resposta)

                    # Verificação
                    if verificacao:
                        aprovada = verificacao.get("aprovada", False)
                        status = "✅ Aprovada" if aprovada else "⚠️  Rejeitada"
                        confianca = verificacao.get("confianca", 0.0)
                        print(f"\n{status} | Confiança: {confianca:.0%}")

                    # Fontes
                    if fontes:
                        print(f"\n📚 Fontes ({len(fontes)}):")
                        for fonte in fontes[:3]:
                            doc = fonte.get("documento", "?")
                            pag = fonte.get("pagina", "?")
                            score = fonte.get("score_combinado", 0.0)
                            print(f"   • {doc} (p.{pag}) - score: {score:.2f}")

                    if tentativas > 1:
                        print(f"\n🔄 Tentativas de geração: {tentativas}")

                print("\n" + "=" * 70 + "\n")

            except KeyboardInterrupt:
                print("\n\n👋 Chat interrompido pelo usuário")
                logger.info("Sessão interrompida por KeyboardInterrupt")
                return 0
            except Exception as e:
                print(f"\n❌ Erro durante processamento: {e}")
                logger.error(f"Erro no loop de chat: {e}", exc_info=True)
                print("\n" + "=" * 70 + "\n")

    except Exception as e:
        print(f"❌ Erro fatal: {e}")
        logger.error(f"Erro fatal no command_chat: {e}", exc_info=True)
        return 1


def command_help():
    """Exibe ajuda de comandos."""
    print("\n" + "=" * 70)
    print("📖 RAG Agent - Ajuda")
    print("=" * 70)
    print("\nCOMANDOS PRINCIPAIS:")
    print("  index       Processar docs → gerar embeddings → indexar no Qdrant")
    print("  status      Exibir status do banco Qdrant")
    print("  chat        Iniciar chat interativo com RAG agent ✨")
    print("\nCOMANDOS DOCKER:")
    print("  docker-up   Iniciar Qdrant com Docker Compose")
    print("  docker-down Parar Qdrant")
    print("\nOUTROS:")
    print("  help        Exibir esta mensagem")
    print("\n" + "=" * 70 + "\n")


def main():
    """Entrada principal da CLI."""
    if len(sys.argv) < 2:
        command_help()
        return 0
    
    command = sys.argv[1].lower()
    
    commands = {
        "index": command_index_documents,
        "status": command_status,
        "docker-up": command_docker_up,
        "docker-down": command_docker_down,
        "chat": command_chat,
        "help": command_help,
        "--help": command_help,
        "-h": command_help,
    }
    
    if command in commands:
        return commands[command]()
    else:
        print(f"❌ Comando desconhecido: {command}")
        command_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())