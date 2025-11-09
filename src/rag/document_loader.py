"""
Document loader for medical knowledge base using LangChain.
Supports multiple formats: PDF, TXT, MD, HTML with advanced splitting strategies.
"""
import os
from typing import List, Dict, Any, Literal, Optional
from pathlib import Path
import hashlib

# LangChain document loaders
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    UnstructuredHTMLLoader,
    DirectoryLoader
)

# LangChain text splitters
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
    MarkdownHeaderTextSplitter,
    HTMLHeaderTextSplitter
)
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

# For token counting
import tiktoken


class DocumentChunk:
    """Represents a chunk of a document with metadata."""
    
    def __init__(self, text: str, metadata: Dict[str, Any]):
        self.text = text
        self.metadata = metadata
        self.chunk_id = self._generate_id()
    
    def _generate_id(self) -> str:
        """Generate unique ID for this chunk."""
        content = f"{self.text}{str(self.metadata)}"
        return hashlib.md5(content.encode()).hexdigest()


class MedicalDocumentLoader:
    """
    Advanced medical document loader using LangChain.
    Supports token-based and semantic splitting for optimal retrieval.
    """
    
    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        splitting_strategy: Literal["token", "semantic", "hybrid"] = "token",
        preserve_headers: bool = True,
        embeddings: Optional[Any] = None
    ):
        """
        Initialize document loader with LangChain splitters.
        
        Args:
            chunk_size: Target size for each chunk (in tokens) - default 800 for medical docs
            chunk_overlap: Overlap between chunks - default 150 to preserve context
            splitting_strategy: "token" (default, precise), "semantic" (context-aware), or "hybrid" (both)
            preserve_headers: Whether to preserve section headers
            embeddings: Optional OpenAIEmbeddings instance for semantic splitting (if None, falls back to RecursiveCharacterTextSplitter)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitting_strategy = splitting_strategy
        self.preserve_headers = preserve_headers
        self.embeddings = embeddings
        
        # Initialize tokenizer for token counting
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        # Initialize splitters based on strategy
        self._init_splitters()
    
    def _init_splitters(self):
        """Initialize text splitters based on strategy."""
        # Token-based splitter for precise token control
        print("🔧 Initializing TokenTextSplitter for token-based splitting...")
        self.token_splitter = TokenTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            encoding_name="cl100k_base"
        )
        
        # Semantic splitter using embeddings for context-aware chunking
        if self.embeddings is not None:
            try:
                print("🔧 Initializing SemanticChunker with provided embeddings...")
                self.semantic_splitter = SemanticChunker(
                    self.embeddings,
                    breakpoint_threshold_type="percentile"  # Split based on semantic similarity
                )
                print("✅ SemanticChunker initialized successfully")
            except Exception as e:
                print(f"⚠️ SemanticChunker failed, falling back to RecursiveCharacterTextSplitter: {e}")
                self.embeddings = None
        
        if self.embeddings is None:
            print("🔧 Using RecursiveCharacterTextSplitter for semantic splitting...")
            # Fallback: RecursiveCharacterTextSplitter respects document structure
            # Use character count ~4x token count for medical documents
            self.semantic_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size * 4,  # ~3200 characters for 800 tokens
                chunk_overlap=self.chunk_overlap * 3,  # ~450 characters overlap
                separators=[
                    "\n\n## ",  # H2 headers
                    "\n\n### ",  # H3 headers
                    "\n\n",  # Paragraphs
                    "\n",  # Lines
                    ". ",  # Sentences
                    ", ",  # Clauses
                    " ",  # Words
                    ""
                ],
                keep_separator=True,
                length_function=len
            )
    
    def load_directory(self, directory_path: str) -> List[DocumentChunk]:
        """
        Load all supported documents from a directory using LangChain loaders.
        
        Args:
            directory_path: Path to directory containing documents
            
        Returns:
            List of DocumentChunk objects
        """
        chunks = []
        directory = Path(directory_path)
        
        if not directory.exists():
            raise ValueError(f"Directory not found: {directory_path}")
        
        print(f"📂 Loading documents from: {directory_path}")
        
        # Load different file types
        file_count = 0
        for file_path in directory.rglob('*'):
            if file_path.is_file():
                try:
                    file_chunks = self.load_file(str(file_path))
                    chunks.extend(file_chunks)
                    file_count += 1
                    print(f"  ✅ Loaded {file_path.name} → {len(file_chunks)} chunks")
                except Exception as e:
                    print(f"  ⚠️ Error loading {file_path.name}: {e}")
        
        print(f"✅ Total: {file_count} files, {len(chunks)} chunks")
        return chunks
    
    def load_file(self, file_path: str) -> List[DocumentChunk]:
        """
        Load a single file using appropriate LangChain loader.
        
        Args:
            file_path: Path to the file
            
        Returns:
            List of DocumentChunk objects
        """
        path = Path(file_path)
        
        if not path.exists():
            raise ValueError(f"File not found: {file_path}")
        
        extension = path.suffix.lower()
        
        print(f"🔍 Loading file: {file_path}")
        # Select appropriate LangChain loader
        try:
            if extension == '.pdf':
                loader = PyPDFLoader(file_path)
            elif extension == '.txt':
                loader = TextLoader(file_path, encoding='utf-8')
            elif extension == '.md':
                # Use simple text loader for markdown to preserve full context
                # UnstructuredMarkdownLoader with mode="elements" creates too many tiny chunks
                loader = TextLoader(file_path, encoding='utf-8')
            elif extension in {'.html', '.htm'}:
                loader = UnstructuredHTMLLoader(file_path, mode="single")
            else:
                # Try generic text loader for other types
                loader = TextLoader(file_path, encoding='utf-8')
            
            # Load documents
            documents = loader.load()
            
            print(f"  📄 Loaded {len(documents)} raw documents from {file_path}")
            # Apply splitting strategy
            chunks = self._split_documents(documents, file_path)
            
            return chunks
            
        except Exception as e:
            raise ValueError(f"Error loading {file_path}: {e}")
    
    def _extract_metadata(self, file_path: str, text: str) -> Dict[str, Any]:
        """
        Extract metadata from file and content.
        
        Args:
            file_path: Path to the file
            text: Document text
            
        Returns:
            Metadata dictionary
        """
        path = Path(file_path)
        
        metadata = {
            "source": str(path),
            "filename": path.name,
            "file_type": path.suffix[1:],  # Remove dot
            "size": len(text),
            "category": self._infer_category(text),
        }
        
        return metadata
    
    def _infer_category(self, text: str) -> str:
        """Infer medical category from text content."""
        text_lower = text.lower()
        
        # Simple keyword-based categorization
        if any(word in text_lower for word in ['symptom', 'diagnosis', 'condition']):
            return 'symptoms'
        elif any(word in text_lower for word in ['medication', 'drug', 'prescription']):
            return 'prevention'
        else:
            return 'general'
    
    def _split_documents(
        self, 
        documents: List[Any], 
        file_path: str
    ) -> List[DocumentChunk]:
        """
        Split documents using configured strategy (token, semantic, or hybrid).
        
        Args:
            documents: LangChain document objects
            file_path: Original file path for metadata
            
        Returns:
            List of DocumentChunk objects
        """
        chunks = []
        path = Path(file_path)
        
        for doc in documents:
            content = doc.page_content
            base_metadata = self._extract_metadata(file_path, content)
            
            print(f"    ✂️ Splitting document of size {len(content)} characters")
            # Merge with existing metadata from loader
            if hasattr(doc, 'metadata'):
                base_metadata.update(doc.metadata)
            
            # Apply splitting strategy
            if self.splitting_strategy == "token":
                # Pure token-based splitting (precise but may break context)
                split_docs = self.token_splitter.split_text(content)
                
            elif self.splitting_strategy == "semantic":
                # Semantic splitting (preserves context, respects structure)
                split_docs = self.semantic_splitter.split_text(content)
                
            elif self.splitting_strategy == "hybrid":
                # Hybrid: semantic first, then token-based refinement
                # First pass: semantic split
                print("      🔍 Applying semantic splitting...")
                semantic_chunks = self.semantic_splitter.split_text(content)
                
                print("Semantic chunks obtained:", semantic_chunks)
                # Second pass: token-based split only if chunks are too large
                split_docs = []
                for chunk in semantic_chunks:
                    print(f"      🔍 Evaluating chunk {chunk}")
                    token_count = len(self.tokenizer.encode(chunk))
                    if token_count > self.chunk_size * 1.5:
                        # Chunk is too large, apply token splitter
                        sub_chunks = self.token_splitter.split_text(chunk)
                        split_docs.extend(sub_chunks)
                    else:
                        split_docs.append(chunk)
            else:
                raise ValueError(f"Unknown splitting strategy: {self.splitting_strategy}")
            
            # Create DocumentChunk objects with metadata
            for i, text in enumerate(split_docs):
                chunk_metadata = base_metadata.copy()
                chunk_metadata['chunk_num'] = i
                chunk_metadata['total_chunks'] = len(split_docs)
                chunk_metadata['token_count'] = len(self.tokenizer.encode(text))
                chunk_metadata['splitting_strategy'] = self.splitting_strategy
                
                chunk = DocumentChunk(text, chunk_metadata)
                chunks.append(chunk)
        
        return chunks