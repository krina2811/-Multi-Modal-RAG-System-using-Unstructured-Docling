import os
import logging
import base64
from typing import List, Dict, Any, Optional
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from Config_loader import ConfigLoader

logger = logging.getLogger(__name__)


class MultimodalRAGChain:
    """
    RAG chain that handles multimodal content (text, images, tables) 
    from Docling-processed documents.
    """
    
    def __init__(
        self,
        config: ConfigLoader,
        api_key: str = None
    ):
        """
        Initialize the multimodal RAG chain.
        
        Args:
            config: Configuration loader
            api_key: OpenAI API key
        """
        self.config = config
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        
        # Get LLM config
        model_name = config.get('model', 'llm', default='gpt-4o-mini')
        temperature = config.get('model', 'temperature', default=0.0)
        
        # Initialize the multimodal LLM
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=self.api_key
        )
        
        logger.info(f"✅ Multimodal RAG Chain initialized with {model_name}")
    
    def prepare_context(
        self,
        retrieved_docs: List[Document],
        include_metadata: bool = True,
        include_images: bool = True
    ) -> Dict[str, Any]:
        """
        Prepare context from retrieved documents for the LLM.
        Handles text, images, and tables from Docling-processed documents.
        
        Args:
            retrieved_docs: List of retrieved documents
            include_metadata: Whether to include metadata in context
            include_images: Whether to include images
            
        Returns:
            Dict containing structured context with text, images, and metadata
        """
        if not retrieved_docs:
            return {
                "text_context": "",
                "images": [],
                "metadata": [],
                "num_docs": 0,
                "has_tables": False,
                "has_images": False
            }
        
        text_chunks = []
        images = []
        metadata_list = []
        has_tables = False
        has_images = False
        
        for idx, doc in enumerate(retrieved_docs):
            # Extract text content
            text_content = doc.page_content
            text_chunks.append(f"[Document {idx + 1}]\n{text_content}\n")
            
            # Check for tables
            if doc.metadata.get("has_tables", False):
                has_tables = True
            
            # Extract images from metadata
            if include_images and doc.metadata.get("has_images", False):
                image_paths = doc.metadata.get("image_paths", [])
                for img_path in image_paths:
                    if Path(img_path).exists():
                        images.append({
                            "doc_index": idx + 1,
                            "path": img_path,
                            "page_no": doc.metadata.get("page_no", "N/A")
                        })
                        has_images = True
            
            # Extract metadata
            if include_metadata and doc.metadata:
                meta = {
                    "doc_index": idx + 1,
                    "source": doc.metadata.get("source", "Unknown"),
                    "page_no": doc.metadata.get("page_no", "N/A"),
                    "namespace": doc.metadata.get("namespace", "N/A"),
                    "has_tables": doc.metadata.get("has_tables", False),
                    "has_images": doc.metadata.get("has_images", False)
                }
                metadata_list.append(meta)
        
        # Combine all text chunks
        full_text_context = "\n".join(text_chunks)
        
        return {
            "text_context": full_text_context,
            "images": images,
            "metadata": metadata_list,
            "num_docs": len(retrieved_docs),
            "has_tables": has_tables,
            "has_images": has_images
        }
    
    def encode_image(self, image_path: str) -> Optional[str]:
        """
        Encode image to base64 string for multimodal LLM.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Base64 encoded image string or None if error
        """
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            logger.error(f"❌ Error encoding image {image_path}: {e}")
            return None
    
    def create_multimodal_message(
        self,
        query: str,
        context: Dict[str, Any],
        system_prompt: str = None
    ) -> List[Any]:
        """
        Create a multimodal message for the LLM including text and images.
        
        Args:
            query: User's query
            context: Prepared context dictionary
            system_prompt: Optional system prompt
            
        Returns:
            List of messages for the LLM
        """
        if system_prompt is None:
            system_prompt = """You are a helpful AI assistant that answers questions based on the provided context.

The context may include:
- Text content from documents
- Tables in markdown format - interpret them carefully
- References to images that you can see

Guidelines:
- Provide accurate, detailed answers based on the retrieved information
- When referencing information, cite the document number (e.g., "According to Document 1...")
- If you see tables, analyze them and extract relevant information
- If images are provided, use them to enhance your answer
- If the context doesn't contain enough information, say so clearly"""
        
        # Build content parts
        content_parts = []
        
        # Add system prompt and context
        context_text = f"{system_prompt}\n\n"
        context_text += f"Context from {context['num_docs']} documents:\n"
        context_text += f"{context['text_context']}\n\n"
        
        if context['has_tables']:
            context_text += "Note: The context includes tables in markdown format.\n\n"
        
        if context['has_images']:
            context_text += f"Note: {len(context['images'])} images are provided below.\n\n"
        
        context_text += f"Question: {query}\n\nAnswer:"
        
        content_parts.append({
            "type": "text",
            "text": context_text
        })
        
        # Add images if available
        for img_info in context.get("images", []):
            image_path = img_info.get("path")
            if image_path and Path(image_path).exists():
                encoded_image = self.encode_image(image_path)
                if encoded_image:
                    # Determine image type
                    image_type = "image/png"
                    if image_path.lower().endswith(('.jpg', '.jpeg')):
                        image_type = "image/jpeg"
                    
                    content_parts.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{image_type};base64,{encoded_image}",
                            "detail": "high"
                        }
                    })
                    logger.info(f"📷 Added image from Document {img_info['doc_index']}, Page {img_info['page_no']}")
        
        return [HumanMessage(content=content_parts)]
    
    def invoke(
        self,
        query: str,
        retrieved_docs: List[Document],
        system_prompt: str = None,
        include_metadata: bool = True,
        include_images: bool = True
    ) -> Dict[str, Any]:
        """
        Run the RAG chain with multimodal support.
        
        Args:
            query: User's question
            retrieved_docs: Retrieved documents from vector store
            system_prompt: Optional custom system prompt
            include_metadata: Whether to include metadata in response
            include_images: Whether to include images in the prompt
            
        Returns:
            Dictionary containing answer and metadata
        """
        logger.info(f"🔮 Generating answer for query: '{query[:50]}...'")
        
        # Prepare context
        context = self.prepare_context(
            retrieved_docs=retrieved_docs,
            include_metadata=include_metadata,
            include_images=include_images
        )
        
        logger.info(f"📊 Context prepared: {context['num_docs']} docs, "
                   f"{len(context['images'])} images, "
                   f"tables: {context['has_tables']}")
        
        # Create multimodal message
        messages = self.create_multimodal_message(
            query=query,
            context=context,
            system_prompt=system_prompt
        )
        
        # Get response from LLM
        response = self.llm.invoke(messages)
        
        logger.info("✅ Answer generated successfully")
        
        return {
            "answer": response.content,
            "context": context,
            "num_source_docs": context["num_docs"],
            "metadata": context.get("metadata", []),
            "has_tables": context["has_tables"],
            "has_images": context["has_images"],
            "num_images": len(context["images"])
        }
    
    def invoke_simple(
        self,
        query: str,
        retrieved_docs: List[Document],
        system_prompt: str = None
    ) -> str:
        """
        Simplified invocation that returns just the answer text.
        
        Args:
            query: User's question
            retrieved_docs: Retrieved documents
            system_prompt: Optional custom system prompt
            
        Returns:
            Answer string
        """
        result = self.invoke(
            query=query,
            retrieved_docs=retrieved_docs,
            system_prompt=system_prompt
        )
        return result["answer"]


def format_context_for_display(context: Dict[str, Any]) -> str:
    """
    Format the prepared context for display/debugging.
    
    Args:
        context: Context dictionary from prepare_context
        
    Returns:
        Formatted string representation
    """
    output = []
    output.append(f"📊 Number of retrieved documents: {context['num_docs']}")
    output.append(f"📷 Number of images: {len(context['images'])}")
    output.append(f"📋 Contains tables: {context['has_tables']}")
    output.append(f"🖼️  Contains images: {context['has_images']}")
    
    output.append("\n" + "="*80)
    output.append("TEXT CONTEXT:")
    output.append("="*80)
    output.append(context['text_context'][:1000] + "..." if len(context['text_context']) > 1000 else context['text_context'])
    
    if context['images']:
        output.append("\n" + "="*80)
        output.append("IMAGES:")
        output.append("="*80)
        for img in context['images']:
            output.append(f"  📷 Document {img['doc_index']}, Page {img['page_no']}: {img['path']}")
    
    if context['metadata']:
        output.append("\n" + "="*80)
        output.append("METADATA:")
        output.append("="*80)
        for meta in context['metadata']:
            output.append(f"\n  Document {meta['doc_index']}:")
            output.append(f"    Source: {meta['source']}")
            output.append(f"    Page: {meta['page_no']}")
            output.append(f"    Has Tables: {meta['has_tables']}")
            output.append(f"    Has Images: {meta['has_images']}")
    
    return "\n".join(output)