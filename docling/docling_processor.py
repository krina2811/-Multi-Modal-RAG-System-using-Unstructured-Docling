import os
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import shutil

from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
)
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer, MarkdownParams
from docling_core.types.doc import ImageRefMode, PictureItem, TableItem
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.chunking import HybridChunker
from docling.datamodel.pipeline_options import PdfPipelineOptions
from transformers import AutoTokenizer
from langchain_core.documents import Document

from Config_loader import ConfigLoader

logger = logging.getLogger(__name__)


class DoclingProcessor:
    """Process PDF documents using Docling to extract text, images, and tables."""
    
    def __init__(self, config: ConfigLoader):
        """
        Initialize Docling processor.
        
        Args:
            config: Configuration loader instance
        """
        self.config = config
        self.image_output_dir = Path(config.get('document', 'image_output_dir', default='./extracted_images'))
        self.image_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get PDF pipeline options
        self.pdf_pipeline_options = config.get_pdf_pipeline_options()
        
        # Create document converter
        self.converter = self._create_converter()
        
        # Create chunker
        self.chunker = self._create_chunker()
        
        logger.info("✅ Docling processor initialized")
    
    def _create_converter(self) -> DocumentConverter:
        """
        Create and configure a document converter.
        
        Returns:
            DocumentConverter: Configured document converter
        """
        return DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=self.pdf_pipeline_options
                )
            }
        )
    
    def _create_chunker(self) -> HybridChunker:
        """
        Create and configure a document chunker.
        
        Returns:
            HybridChunker: Configured chunker
        """
        tokenizer_model = self.config.get('model', 'tokenizer', default='sentence-transformers/all-MiniLM-L6-v2')
        max_tokens = self.config.get('document', 'max_tokens', default=512)
        
        tokenizer = HuggingFaceTokenizer(
            tokenizer=AutoTokenizer.from_pretrained(tokenizer_model),
            max_tokens=max_tokens,
        )
        
        class CustomMDSerializerProvider(ChunkingSerializerProvider):
            def get_serializer(self, doc):
                return ChunkingDocSerializer(
                    doc=doc,
                    table_serializer=MarkdownTableSerializer(),
                    params=MarkdownParams(
                        image_mode=ImageRefMode.PLACEHOLDER,
                        image_placeholder="[IMAGE]",
                        mark_annotations=True,
                        include_annotations=True
                    )
                )
        
        return HybridChunker(
            tokenizer=tokenizer,
            serializer_provider=CustomMDSerializerProvider(),
        )
    
    def extract_images_from_document(
        self,
        doc_result,
        source_path: Path,
        output_dir: Path
    ) -> Dict[int, List[str]]:
        """
        Extract images from the converted document.
        
        Args:
            doc_result: Converted document result
            source_path: Source PDF path
            output_dir: Directory to save extracted images
            
        Returns:
            Dict mapping page numbers to list of image paths
        """
        page_images = {}
        
        if not self.config.get('document', 'extract_images', default=True):
            return page_images
        
        try:
            # Create subdirectory for this document
            doc_name = source_path.stem
            doc_image_dir = output_dir / doc_name
            doc_image_dir.mkdir(parents=True, exist_ok=True)
            
            # Extract pictures
            for item, _ in doc_result.document.iterate_items():
                if isinstance(item, PictureItem):
                    print(".....................Image detected................")
                    page_no = item.prov[0].page_no if item.prov else 0
                    
                    # Get the image
                    if item.image:
                        print("....@@@@@$$$$.....", item.self_ref.split("/")[-1])
                        image_filename = f"page_{page_no}_img_{item.self_ref.split("/")[-1]}.png"
                        image_path = f"./{doc_image_dir}/{image_filename}"
                        print("Imageeeeeeee Path..........", image_path)
                        # Save image
                        item.image.pil_image.save(image_path)
                        
                        # Store in page_images
                        if page_no not in page_images:
                            page_images[page_no] = []
                        page_images[page_no].append(str(image_path))
                        
                        logger.info(f"📷 Extracted image: {image_filename}")
            
            logger.info(f"✅ Extracted {sum(len(imgs) for imgs in page_images.values())} images from {doc_name}")
            
        except Exception as e:
            logger.error(f"❌ Error extracting images: {e}")
        
        return page_images
    
    def process_file(
        self,
        file_path: Union[str, Path],
        namespace: str = "default"
    ) -> List[Document]:
        """
        Process a single PDF file and extract text, images, and tables.
        
        Args:
            file_path: Path to the PDF file
            namespace: Namespace for the documents
            
        Returns:
            List[Document]: List of processed document chunks
        """
        file_path = Path(file_path) if isinstance(file_path, str) else file_path
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        logger.info(f"📄 Processing: {file_path.name}")
        
        # Convert document
        doc_result = self.converter.convert(file_path)
        
        # Extract images
        page_images = self.extract_images_from_document(
            doc_result,
            file_path,
            self.image_output_dir
        )
        
        # Chunk the document
        chunks = list(self.chunker.chunk(doc_result.document))
        
        logger.info(f"✂️  Created {len(chunks)} chunks from {file_path.name}")
        
        # Create Document objects
        documents = []
        for idx, chunk in enumerate(chunks):
            # Get page number from chunk
            page_no = 1
            if chunk.meta.doc_items and chunk.meta.doc_items[0].prov:
                page_no = chunk.meta.doc_items[0].prov[0].page_no
            
            # Create metadata
            metadata = {
                "source": str(file_path),
                "page_no": page_no,
                "namespace": namespace,
                "chunk_id": idx,
                "total_chunks": len(chunks)
            }
            
            # Add image paths if available for this page
            if page_no in page_images:
                metadata["image_paths"] = page_images[page_no]
                metadata["has_images"] = True
            else:
                metadata["has_images"] = False
            
            # Check if chunk contains tables
            chunk_text = chunk.text
            metadata["has_tables"] = "|" in chunk_text and "---" in chunk_text
            
            # Create Document
            doc = Document(
                page_content=chunk_text,
                metadata=metadata
            )
            documents.append(doc)
        
        logger.info(f"✅ Processed {file_path.name}: {len(documents)} chunks")
        return documents
    
    def process_directory(
        self,
        directory_path: Union[str, Path],
        namespace: str = "default",
        file_extensions: List[str] = None
    ) -> List[Document]:
        """
        Process all PDF files in a directory.
        
        Args:
            directory_path: Path to directory containing PDFs
            namespace: Namespace for documents
            file_extensions: List of file extensions to process
            
        Returns:
            List[Document]: All processed documents
        """
        directory_path = Path(directory_path) if isinstance(directory_path, str) else directory_path
        
        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        # Get file extensions from config
        file_extensions = file_extensions or self.config.get(
            'document', 
            'supported_file_types', 
            default=['.pdf']
        )
        
        # Find all files
        files = []
        for ext in file_extensions:
            files.extend(directory_path.glob(f"*{ext}"))
        
        # Filter out system files
        files = [f for f in files if f.name != '.DS_Store']
        
        logger.info(f"📁 Found {len(files)} files to process in {directory_path}")
        
        if not files:
            logger.warning(f"⚠️  No files found with extensions {file_extensions}")
            return []
        
        # Process each file
        all_documents = []
        for file_path in files:
            try:
                docs = self.process_file(file_path, namespace)
                all_documents.extend(docs)
            except Exception as e:
                logger.error(f"❌ Error processing {file_path.name}: {e}")
        
        logger.info(f"✅ Total documents created: {len(all_documents)}")
        return all_documents