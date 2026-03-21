"""
Serviços profissionais para processamento de documentos.

Cada classe tem responsabilidade única (SRP):
- DocumentRegistry: rastreamento de mudanças por hash
- DocumentExtractor: parsing de documentos com Docling
- DocumentChunker: divisão inteligente de texto
- EmbeddingGenerator: wrapper para Ollama embeddings
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional
from datetime import datetime
import uuid

from docling.document_converter import DocumentConverter
import ollama

from .config import settings
from .models import DocumentInfo, PageBlock, DocumentChunk, EmbeddingResult, RegistryEntry
from .exceptions import (
    DocumentNotFoundError,
    DocumentExtractionError,
    ChunkingError,
    EmbeddingError,
    RegistryError,
)

# Configurar logger para este módulo
logger = logging.getLogger(__name__)


class DocumentRegistry:
    """
    Gerencia rastreamento de documentos processados via hash MD5.
    
    Permite detectar:
    - Documentos novos (não estão no registro)
    - Documentos modificados (hash mudou)
    - Documentos inalterados (skip processamento)
    """

    def __init__(self, registry_path: Path = None):
        """
        Initialize registry manager.
        
        Args:
            registry_path: Caminho do arquivo JSON (padrão: .data/registry.json)
        """
        self.registry_path = registry_path or settings.REGISTRY_FILE
        self._ensure_registry_dir()
        self._registry = self._load_registry()
        logger.info(f"DocumentRegistry inicializado: {self.registry_path}")

    def _ensure_registry_dir(self):
        """Cria o diretório se não existir."""
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_registry(self) -> dict:
        """Carrega o registro do disco (ou retorna vazio se não existe)."""
        try:
            if self.registry_path.exists():
                content = self.registry_path.read_text(encoding="utf-8")
                return json.loads(content)
            return {}
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Erro ao carregar registry: {e}. Iniciando vazio.")
            return {}

    def _save_registry(self):
        """Persiste o registro atualizado no disco."""
        try:
            self.registry_path.write_text(
                json.dumps(self._registry, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )
            logger.debug(f"Registry salvo: {self.registry_path}")
        except IOError as e:
            logger.error(f"Erro ao salvar registry: {e}")
            raise RegistryError(f"Falha ao persistir registry: {e}")

    def calculate_hash(self, filepath: Path) -> str:
        """
        Calcula hash MD5 do arquivo lendo em chunks (eficiente para arquivos grandes).
        
        Args:
            filepath: Caminho do arquivo
            
        Returns:
            Hash MD5 em hexadecimal (ex: "a3f5b2c8...")
        """
        hasher = hashlib.md5()
        try:
            with open(filepath, "rb") as f:
                while chunk := f.read(8192):  # lê 8KB por vez
                    hasher.update(chunk)
            return hasher.hexdigest()
        except IOError as e:
            logger.error(f"Erro ao calcular hash de {filepath}: {e}")
            raise RegistryError(f"Falha ao ler arquivo para hash: {e}")

    def is_new_or_modified(self, filepath: Path) -> tuple[bool, str]:
        """
        Verifica se um arquivo é novo ou foi modificado.
        
        Args:
            filepath: Caminho do arquivo
            
        Returns:
            Tupla (is_new_or_modified, status_message)
            - is_new_or_modified: True se precisa reprocessar
            - status_message: descrição ("Novo arquivo", "Arquivo modificado", etc)
        """
        filepath_str = str(filepath)
        current_hash = self.calculate_hash(filepath)
        stored_hash = self._registry.get(filepath_str)

        if stored_hash is None:
            return True, "Novo arquivo encontrado"
        elif current_hash != stored_hash:
            return True, "Arquivo foi modificado"
        else:
            return False, "Sem alterações"

    def get_document_info(self, filepath: Path) -> DocumentInfo:
        """
        Obtém informações estruturadas sobre um documento.
        
        Args:
            filepath: Caminho do arquivo
            
        Returns:
            DocumentInfo com metadados do arquivo
        """
        stat = filepath.stat()
        return DocumentInfo(
            path=str(filepath),
            filename=filepath.name,
            content_hash=self.calculate_hash(filepath),
            size_bytes=stat.st_size,
            last_modified=datetime.fromtimestamp(stat.st_mtime),
        )

    def mark_as_processed(self, filepath: Path, chunk_count: int = 0):
        """
        Marca um documento como processado (registra seu hash).
        
        Args:
            filepath: Caminho do arquivo
            chunk_count: Número de chunks gerados
        """
        filepath_str = str(filepath)
        self._registry[filepath_str] = self.calculate_hash(filepath)
        self._save_registry()
        logger.info(f"Marcado como processado: {filepath.name} ({chunk_count} chunks)")

    def delete_entry(self, filepath: Path):
        """Remove um documento do registro."""
        filepath_str = str(filepath)
        if filepath_str in self._registry:
            del self._registry[filepath_str]
            self._save_registry()
            logger.info(f"Removido do registro: {filepath.name}")


class DocumentExtractor:
    """
    Extrai texto de documentos usando Docling.
    
    Suporta: PDF, DOCX, TXT, HTML, e mais.
    Preserva metadados de página para rastreabilidade.
    """

    def __init__(self):
        """Initialize extrator com Docling."""
        try:
            self.converter = DocumentConverter()
            logger.info("DocumentExtractor inicializado")
        except Exception as e:
            logger.error(f"Erro ao inicializar Docling: {e}")
            raise DocumentExtractionError(f"Falha ao inicializar Docling: {e}")

    def extract_pages(self, filepath: Path, document_id: str) -> list[PageBlock]:
        """
        Extrai texto da documentação mantendo rastreabilidade de página.
        
        Args:
            filepath: Caminho do arquivo
            document_id: ID único do documento (usualmente filename)
            
        Returns:
            Lista de PageBlock (um por página do documento)
            
        Raises:
            DocumentExtractionError: se a extração falhar
        """
        try:
            logger.info(f"Iniciando extração: {filepath.name}")
            result = self.converter.convert(str(filepath))
            
            # Agrupa texto por número de página
            blocks_by_page = {}
            
            for element in result.document.texts:
                # Obtém número da página via provenance
                if hasattr(element, "prov") and element.prov:
                    page_no = element.prov[0].page_no
                    text = element.text
                    
                    if text.strip():  # ignora linhas vazias
                        if page_no not in blocks_by_page:
                            blocks_by_page[page_no] = []
                        blocks_by_page[page_no].append(text)
            
            # Converte para lista de PageBlock
            page_blocks = []
            for page_num in sorted(blocks_by_page.keys()):
                text = " ".join(blocks_by_page[page_num])
                page_blocks.append(
                    PageBlock(
                        page_number=page_num,
                        text=text,
                        document_id=document_id,
                    )
                )
            
            logger.info(f"Extração concluída: {len(page_blocks)} páginas")
            return page_blocks
            
        except Exception as e:
            logger.error(f"Erro na extração de {filepath}: {e}")
            raise DocumentExtractionError(f"Falha ao extrair {filepath.name}: {e}")


class DocumentChunker:
    """
    Divide documentos em chunks de tamanho fixo com overlap.
    
    - Cada chunk ~500 palavras (configurável)
    - Overlap ~50 palavras (evita cortes de ideias na borda)
    - Preserva metadados de origem (página, índice, etc)
    """

    def __init__(
        self,
        chunk_size: int = None,
        overlap: int = None,
    ):
        """
        Initialize chunker com tamanho e overlap configuráveis.
        
        Args:
            chunk_size: Palavras por chunk (padrão: 500)
            overlap: Overlap em palavras (padrão: 50)
        """
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.overlap = overlap or settings.CHUNK_OVERLAP
        logger.info(f"DocumentChunker: size={self.chunk_size}, overlap={self.overlap}")

    def chunk_pages(
        self,
        page_blocks: list[PageBlock],
        document_filename: str,
    ) -> list[DocumentChunk]:
        """
        Divide list de PageBlock em chunks menores.
        
        Args:
            page_blocks: Lista de PageBlock (estratificação por página)
            document_filename: Nome do arquivo original (para metadados)
            
        Returns:
            Lista de DocumentChunk pronto para embedder
            
        Raises:
            ChunkingError: se algo der errado
        """
        try:
            all_chunks = []
            
            for page_block in page_blocks:
                page_num = page_block.page_number
                text = page_block.text
                
                # Divide em palavras
                words = text.split()
                
                if not words:
                    logger.warning(f"Página {page_num} vazia ou só espaços")
                    continue
                
                # Cria chunks com stride = (chunk_size - overlap)
                chunks_in_page = []
                position = 0
                stride = self.chunk_size - self.overlap
                
                while position < len(words):
                    end = position + self.chunk_size
                    chunk_words = words[position:end]
                    chunk_text = " ".join(chunk_words)
                    
                    chunks_in_page.append(chunk_text)
                    position += stride
                
                # Converte para DocumentChunk com metadados completos
                for chunk_index, chunk_text in enumerate(chunks_in_page):
                    doc_chunk = DocumentChunk(
                        text=chunk_text,
                        page_number=page_num,
                        chunk_index=chunk_index,
                        total_chunks_in_page=len(chunks_in_page),
                        document_filename=document_filename,
                        metadata={
                            "extraction_time": datetime.now().isoformat(),
                            "chunk_word_count": len(chunk_text.split()),
                        },
                    )
                    all_chunks.append(doc_chunk)
            
            logger.info(f"Chunking concluído: {len(all_chunks)} chunks criados")
            return all_chunks
            
        except Exception as e:
            logger.error(f"Erro ao fazer chunking: {e}")
            raise ChunkingError(f"Falha ao dividir em chunks: {e}")


class EmbeddingGenerator:
    """
    Gera embeddings via Ollama (modelo mxbai-embed-large).
    
    - 1024 dimensões de saída
    - Otimizado para capturar significado semântico
    - Com tratamento de erro e logging
    """

    def __init__(self, model_name: str = None, base_url: str = None):
        """
        Initialize embedding generator.
        
        Args:
            model_name: Nome do modelo Ollama (padrão: mxbai-embed-large)
            base_url: URL base da API Ollama (padrão: http://localhost:11434)
        """
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.base_url = base_url or settings.OLLAMA_BASE_URL
        logger.info(f"EmbeddingGenerator: model={self.model_name}, url={self.base_url}")

    def generate_embedding(self, text: str) -> list[float]:
        """
        Gera embedding para um trecho de texto.
        
        Args:
            text: Texto a embedder
            
        Returns:
            Lista de floats (1024 dimensões)
            
        Raises:
            EmbeddingError: se Ollama não responder ou falhar
        """
        try:
            response = ollama.embeddings(
                model=self.model_name,
                prompt=text,
            )
            
            embedding = response.get("embedding")
            if not embedding:
                raise EmbeddingError("Resposta vazia do Ollama")
            
            return embedding
            
        except Exception as e:
            logger.error(f"Erro ao gerar embedding: {e}")
            raise EmbeddingError(f"Falha no Ollama: {e}")

    def generate_for_chunks(
        self,
        chunks: list[DocumentChunk],
    ) -> list[EmbeddingResult]:
        """
        Gera embeddings para múltiplos chunks.
        
        Args:
            chunks: Lista de DocumentChunk
            
        Returns:
            Lista de EmbeddingResult (chunk + vetor)
        """
        results = []
        
        for i, chunk in enumerate(chunks, 1):
            logger.debug(f"Embedder chunk {i}/{len(chunks)}: {chunk.document_filename}")
            
            embedding_vector = self.generate_embedding(chunk.text)
            
            result = EmbeddingResult(
                chunk_id=str(uuid.uuid4()),
                chunk=chunk,
                embedding_vector=embedding_vector,
                model_name=self.model_name,
                embedding_timestamp=datetime.now(),
            )
            
            results.append(result)
        
        logger.info(f"Embeddings gerados: {len(results)} chunks")
        return results