"""
Complete End-to-End Multimodal RAG Pipeline

This script demonstrates the complete workflow:
1. Extract text, images, and tables from PDFs using Docling
2. Store embeddings in ChromaDB
3. Retrieve relevant documents
4. Generate answers using GPT-4o-mini with multimodal support
"""

import os
import logging
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv
from Config_loader import ConfigLoader
from docling_processor import DoclingProcessor
from langchain_chroma import Chroma
from multimodal_rag import MultimodalRAGChain, format_context_for_display
from langchain_openai import OpenAIEmbeddings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

load_dotenv()

class DoclingRAGPipeline:
    """Complete RAG pipeline using Docling, ChromaDB, and GPT-4o-mini."""
    
    def __init__(self, config_path: str = "./config.yaml"):
        """
        Initialize the complete RAG pipeline.
        
        Args:
            config_path: Path to configuration file
        """
        logger.info("🚀 Initializing Docling RAG Pipeline...")
        
        # Load configuration
        self.config = ConfigLoader(config_path)
        logger.info("✅ Configuration loaded")
        
        # Initialize Docling processor
        self.processor = DoclingProcessor(self.config)
        
        # Initialize ChromaDB store
        self.vector_store = Chroma(
            collection_name=self.config.get('database', 'collection_name', default='docling_collection'),
            embedding_function=OpenAIEmbeddings()
        )
        
        # Initialize RAG chain
        self.rag_chain = MultimodalRAGChain(config=self.config)
        
        logger.info("✅ Pipeline initialization complete!")
    
    def index_documents(
        self,
        pdf_directory: str,
        namespace: str = None,
        clear_existing: bool = False
    ) -> int:
        """
        Index all PDFs from a directory.
        
        Args:
            pdf_directory: Directory containing PDF files
            namespace: Namespace for documents (defaults to config)
            clear_existing: Whether to clear existing collection
            
        Returns:
            Number of documents indexed
        """
        logger.info(f"\n{'='*80}")
        logger.info("STEP 1: INDEXING DOCUMENTS")
        logger.info(f"{'='*80}\n")
                
        # Clear existing collection if requested
        if clear_existing:
            logger.info("🗑️  Clearing existing collection...")
            self.vector_store.delete_collection()
            # Reinitialize vector store
            self.vector_store = Chroma(
                collection_name=self.config.get('database', 'collection_name', default='docling_collection'),
                embedding_function= OpenAIEmbeddings()
            )
        
        # Process documents using Docling
        logger.info(f"📁 Processing PDFs from: {pdf_directory}")
        documents = self.processor.process_directory(
            directory_path=pdf_directory,
            namespace=namespace
        )
        
        if not documents:
            logger.warning("⚠️  No documents to index!")
            return 0
        
        # Add to ChromaDB
        logger.info(f"💾 Adding {len(documents)} chunks to ChromaDB...")
        ids = self.vector_store.add_documents(documents)
        
        logger.info(f"✅ Indexed {len(ids)} document chunks")
        # logger.info(f"📊 Collection now contains {self.vector_store.get_collection_count()} total chunks")
        
        return len(ids)
    
    def query(
        self,
        question: str,
        k: int = None,
        namespace: str = None,
        include_images: bool = True,
        show_context: bool = False,
        system_prompt: str = None
    ) -> dict:
        """
        Query the RAG system.
        
        Args:
            question: Question to ask
            k: Number of documents to retrieve (defaults to config)
            namespace: Namespace to search in
            include_images: Whether to include images in response
            show_context: Whether to print the context
            system_prompt: Custom system prompt
            
        Returns:
            Dictionary with answer and metadata
        """
        logger.info(f"\n{'='*80}")
        logger.info("STEP 2: RETRIEVING RELEVANT DOCUMENTS")
        logger.info(f"{'='*80}\n")
        
        k = k or self.config.get('retrieval', 'top_k', default=5)
        namespace = namespace or self.config.get('database', 'namespace', default='default')
        
        logger.info(f"❓ Question: {question}")
        logger.info(f"🔍 Retrieving top {k} documents from namespace '{namespace}'...")
        
        # Retrieve documents
        retrieved_docs = self.vector_store.similarity_search(
            query=question,
            k=k
        )
        
        if not retrieved_docs:
            logger.warning("⚠️  No documents retrieved!")
            return {
                "answer": "I couldn't find any relevant information to answer your question.",
                "num_source_docs": 0,
                "metadata": []
            }
        
        logger.info(f"✅ Retrieved {len(retrieved_docs)} documents")
        
        # Show context if requested
        if show_context:
            context = self.rag_chain.prepare_context(retrieved_docs)
            logger.info(f"\n{'='*80}")
            logger.info("RETRIEVED CONTEXT:")
            logger.info(f"{'='*80}\n")
            print(format_context_for_display(context))
        
        logger.info(f"\n{'='*80}")
        logger.info("STEP 3: GENERATING ANSWER")
        logger.info(f"{'='*80}\n")
        
        # Generate answer
        result = self.rag_chain.invoke(
            query=question,
            retrieved_docs=retrieved_docs,
            system_prompt=system_prompt,
            include_images=include_images
        )
        
        return result
    
    def interactive_mode(self):
        """Run in interactive mode for continuous querying."""
        logger.info("\n" + "="*80)
        logger.info("INTERACTIVE MODE")
        logger.info("="*80)
        logger.info("Ask questions (type 'exit' or 'quit' to stop)")
        logger.info("Type 'stats' to see collection statistics")
        logger.info("="*80 + "\n")
        
        while True:
            try:
                question = input("\n❓ Your question: ").strip()
                
                if question.lower() in ['exit', 'quit', 'q']:
                    logger.info("👋 Goodbye!")
                    break
                
                if question.lower() == 'stats':
                    count = self.vector_store.get_collection_count()
                    logger.info(f"📊 Collection contains {count} document chunks")
                    continue
                
                if not question:
                    continue
                
                # Query
                result = self.query(question)
                
                # Display result
                print("\n" + "="*80)
                print("ANSWER:")
                print("="*80)
                print(result['answer'])
                print("\n" + "-"*80)
                print(f"📚 Sources: {result['num_source_docs']} documents")
                if result['has_images']:
                    print(f"📷 Images: {result['num_images']} included")
                if result['has_tables']:
                    print(f"📋 Tables: Present in context")
                print("-"*80)
                
            except KeyboardInterrupt:
                logger.info("\n👋 Goodbye!")
                break
            except Exception as e:
                logger.error(f"❌ Error: {e}")


def main():
    """Main function demonstrating the complete pipeline."""
    
    # Initialize pipeline
    pipeline = DoclingRAGPipeline(config_path="./config.yaml")
    
    # Example 1: Index documents (run once)
    print("\n" + "#"*80)
    print("# EXAMPLE 1: INDEX DOCUMENTS")
    print("#"*80)
    
    # Uncomment to index documents
    num_indexed = pipeline.index_documents(
        pdf_directory="../data",
        namespace="research_papers",
        clear_existing=True  # Set to False to append to existing collection
    )
    
    # Example 2: Single query
    print("\n" + "#"*80)
    print("# EXAMPLE 2: SINGLE QUERY")
    print("#"*80)
    
    result = pipeline.query(
        question="What is multi-head attention and how does it work?",
        k=3,
        show_context=True  # Show retrieved context
    )
    
    print("\n" + "="*80)
    print("ANSWER:")
    print("="*80)
    print(result['answer'])
    
    print("\n" + "-"*80)
    print("SOURCES:")
    print("-"*80)
    for meta in result['metadata']:
        print(f"  📄 Document {meta['doc_index']}: {Path(meta['source']).name} (Page {meta['page_no']})")
        if meta['has_tables']:
            print(f"      📋 Contains tables")
        if meta['has_images']:
            print(f"      📷 Contains images")
    
    # Example 3: Custom system prompt for technical questions
    print("\n" + "#"*80)
    print("# EXAMPLE 3: TECHNICAL QUERY WITH CUSTOM PROMPT")
    print("#"*80)
    
    technical_prompt = """You are an expert in machine learning and deep learning.
Provide technical, precise answers with mathematical details when relevant.
Explain concepts clearly and cite specific documents and page numbers.
If tables or figures are mentioned, reference them specifically."""
    
    result = pipeline.query(
        question="What are the performance metrics for different model sizes?",
        system_prompt=technical_prompt,
        k=5
    )
    
    print("\n" + "="*80)
    print("ANSWER:")
    print("="*80)
    print(result['answer'])
    
    # Example 4: Interactive mode
    print("\n" + "#"*80)
    print("# EXAMPLE 4: INTERACTIVE MODE")
    print("#"*80)
    
    # Uncomment to run interactive mode
    # pipeline.interactive_mode()


if __name__ == "__main__":
    main()