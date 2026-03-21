"""
Pipeline de processamento completo de documentos.

Orquestra o fluxo inteiro:
1. Detecta arquivos novos/modificados (DocumentRegistry)
2. Extrai texto mantendo página (DocumentExtractor)
3. Divide em chunks com overlap (DocumentChunker)
4. Gera embeddings (EmbeddingGenerator)
5. Persiste em Qdrant (integração com database.py)
"""

import logging
from pathlib import Path
from typing import Optional, Generator

from .config import settings
from .embedder import (
    DocumentRegistry,
    DocumentExtractor,
    DocumentChunker,
    EmbeddingGenerator,
)
from .models import DocumentChunk, EmbeddingResult
from .exceptions import RAGException

# Configurar logger
logger = logging.getLogger(__name__)


class EmbedderPipeline:
    """
    Pipeline principal: coordena todo o processamento de documentos.
    
    Responsabilidades:
    - Detectar documentos novos/modificados
    - Extrair texto com Docling
    - Dividir em chunks
    - Gerar embeddings
    - Persistir em Qdrant (callback)
    """

    def __init__(
        self,
        documents_dir: Path = None,
        chunk_size: int = None,
        chunk_overlap: int = None,
        registry_path: Path = None,
    ):
        """
        Initialize pipeline.
        
        Args:
            documents_dir: Diretório com documentos (padrão: .data/documents)
            chunk_size: Tamanho de chunk em palavras (padrão: 500)
            chunk_overlap: Overlap entre chunks (padrão: 50)
            registry_path: Path do arquivo de rastreamento (padrão: .data/registry.json)
        """
        self.documents_dir = documents_dir or settings.DOCUMENTS_DIR
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        
        # Inicializa componentes
        self.registry = DocumentRegistry(registry_path)
        self.extractor = DocumentExtractor()
        self.chunker = DocumentChunker(
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
        )
        self.embedding_generator = EmbeddingGenerator()
        
        logger.info(f"EmbedderPipeline inicializado: {self.documents_dir}")

    def discover_documents(self) -> list[Path]:
        """
        Encontra todos os documentos na pasta configurada.
        
        Suporta: .pdf, .docx, .txt, .html (e outros suportados por Docling).
        
        Returns:
            Lista de Path para documentos descobertos
        """
        if not self.documents_dir.exists():
            logger.warning(f"Diretório não existe: {self.documents_dir}")
            return []
        
        # Padrões de extensão suportada
        patterns = ["**/*.pdf", "**/*.docx", "**/*.txt", "**/*.html"]
        documents = []
        
        for pattern in patterns:
            documents.extend(self.documents_dir.glob(pattern))
        
        # Remove duplicatas mantendo ordem
        unique_docs = list(dict.fromkeys(documents))
        logger.info(f"Encontrados {len(unique_docs)} documentos")
        
        return unique_docs

    def filter_new_or_modified(
        self,
        documents: list[Path],
    ) -> list[Path]:
        """
        Filtra apenas documentos novos ou modificados.
        
        Args:
            documents: Lista de Path
            
        Returns:
            Subconjunto de documentos que precisam reprocessamento
        """
        filtered = []
        
        for doc_path in documents:
            is_new_or_mod, status_msg = self.registry.is_new_or_modified(doc_path)
            
            if is_new_or_mod:
                logger.info(f"  📄 {doc_path.name}: {status_msg}")
                filtered.append(doc_path)
            else:
                logger.debug(f"  ✓ {doc_path.name}: {status_msg}")
        
        return filtered

    def process_document(self, filepath: Path) -> Optional[list[EmbeddingResult]]:
        """
        Processa um documento completo (extract → chunk → embed).
        
        Args:
            filepath: Caminho do documento
            
        Returns:
            Lista de EmbeddingResult ou None se falhar
        """
        try:
            logger.info(f"\n📄 Processando: {filepath.name}")
            
            # 1. Extrai texto por página
            logger.info("  → Extraindo com Docling...")
            page_blocks = self.extractor.extract_pages(
                filepath,
                document_id=filepath.name,
            )
            logger.info(f"    ✓ {len(page_blocks)} páginas extraídas")
            
            # 2. Divide em chunks
            logger.info("  → Dividindo em chunks...")
            chunks = self.chunker.chunk_pages(
                page_blocks,
                document_filename=filepath.name,
            )
            logger.info(f"    ✓ {len(chunks)} chunks criados")
            
            # 3. Gera embeddings
            logger.info("  → Gerando embeddings...")
            embeddings = self.embedding_generator.generate_for_chunks(chunks)
            logger.info(f"    ✓ {len(embeddings)} embeddings gerados")
            
            # 4. Registra documento como processado
            self.registry.mark_as_processed(filepath, chunk_count=len(chunks))
            
            return embeddings
            
        except RAGException as e:
            logger.error(f"Erro ao processar {filepath.name}: {e}")
            return None
        except Exception as e:
            logger.error(f"Erro inesperado em {filepath.name}: {e}")
            return None

    def process_all(
        self,
        skip_unchanged: bool = True,
    ) -> dict:
        """
        Processa todos os documentos da pasta.
        
        Args:
            skip_unchanged: Se True, ignora documentos já processados sem mudanças
            
        Returns:
            Dicionário com estatísticas do processamento:
            {
                "total_documents": 5,
                "processed": 3,
                "failed": 0,
                "total_chunks": 150,
                "total_embeddings": 150,
            }
        """
        # Descobrir documentos
        all_docs = self.discover_documents()
        
        if not all_docs:
            logger.info("Nenhum documento encontrado!")
            return {
                "total_documents": 0,
                "processed": 0,
                "failed": 0,
                "total_chunks": 0,
                "total_embeddings": 0,
            }
        
        # Filtrar se skip_unchanged
        docs_to_process = (
            self.filter_new_or_modified(all_docs)
            if skip_unchanged
            else all_docs
        )
        
        if not docs_to_process:
            logger.info("✅ Nenhum documento novo ou modificado!")
            return {
                "total_documents": len(all_docs),
                "processed": 0,
                "failed": 0,
                "total_chunks": 0,
                "total_embeddings": 0,
            }
        
        # Processar documentos
        stats = {
            "total_documents": len(all_docs),
            "processed": 0,
            "failed": 0,
            "total_chunks": 0,
            "total_embeddings": 0,
        }
        
        for doc_path in docs_to_process:
            result = self.process_document(doc_path)
            
            if result:
                stats["processed"] += 1
                stats["total_embeddings"] += len(result)
                # Contar chunks: cada embedding contém um chunk
                stats["total_chunks"] += len(result)
            else:
                stats["failed"] += 1
        
        logger.info(f"\n🎉 Processamento concluído!")
        logger.info(f"   Total: {stats['processed']} processados, {stats['failed']} falharam")
        logger.info(f"   Total de chunks: {stats['total_chunks']}")
        logger.info(f"   Total de embeddings: {stats['total_embeddings']}")
        
        return stats

    def get_embeddings_generator(
        self,
        skip_unchanged: bool = True,
    ) -> Generator[EmbeddingResult, None, None]:
        """
        Generator que produz embeddings um a um (helpful para batch processing).
        
        Args:
            skip_unchanged: Se True, ignora documentos já processados
            
        Yields:
            EmbeddingResult individual
        """
        all_docs = self.discover_documents()
        docs_to_process = (
            self.filter_new_or_modified(all_docs)
            if skip_unchanged
            else all_docs
        )
        
        for doc_path in docs_to_process:
            result = self.process_document(doc_path)
            
            if result:
                for embedding in result:
                    yield embedding
