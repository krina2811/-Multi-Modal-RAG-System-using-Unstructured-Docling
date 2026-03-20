import os
from dotenv import load_dotenv
import uuid
from typing import List, Dict, Any, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_core.stores import InMemoryStore
from langchain_classic.retrievers import MultiVectorRetriever
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from unstructured.documents.elements import Table, Image
from unstructured.partition.pdf import partition_pdf


load_dotenv()

class ModelCreator:
    def summarize_text_table(self, model_name="llama-3.1-8b-instant", temperature=0.7):
        summary_prompt = """You are an asistant tasked with summarizing tables and text.
             Give a concise summary of the table or text.

            Respond only with the summary, no additional commet.
            Table or text chunk: {element}
            """
        prompt = ChatPromptTemplate.from_template(summary_prompt)
        summary_model = ChatGroq(model=model_name, temperature=temperature)
        text_table_summary_chain = prompt | summary_model | StrOutputParser()
        return text_table_summary_chain
    
    def summarize_image(self, model_name="gpt-4o-mini", temperature=0.5 ):
        prompt_template = """Describe the image in deatil. Image is part of research paper. 
                     Be specific about the graphs, such as bar plot."""
        messages = [

            (
                "user",
                [
                    {"type": "text", "text": prompt_template},
                    {
                        "type": "image_url", 
                        "image_url": {"url": "data:image/jpeg;base64,{image}"},
                    },
                ],
            )
        ]

        prompt = ChatPromptTemplate.from_messages(messages)
        image_model = ChatOpenAI(model=model_name, temperature=temperature)
        image_summary_chain = prompt | image_model | StrOutputParser()
        return image_summary_chain

class DocumentProcessor:
    def split_pdf_into_chunks(self, pdf_path):
        partition_chunks = partition_pdf(
                    filename=pdf_path,
                    infer_table_structure=True,            # extract tables
                    strategy="hi_res",                     # mandatory to infer tables
                    extract_image_block_types=["Image"],   # Add 'Table' to list to extract image of tables
                    # image_output_dir_path=output_path,   # if None, images and tables will saved in base64

                    extract_image_block_to_payload=True,   # if true, will extract base64 for API usage

                    chunking_strategy="by_title",          # or 'basic'
                    max_characters=10000,                  # defaults to 500
                    combine_text_under_n_chars=2000,       # defaults to 0
                    new_after_n_chars=6000,

                    # extract_images_in_pdf=True,          # deprecated
                )
        return partition_chunks

    def seperate_text_table_image(self, partition_chunks):
        texts = []
        tables = []
        images = []
        for chunk in partition_chunks:
            # text from chunk
            if "CompositeElement" in str(type(chunk)):
                texts.append(chunk)

            # original elements inside chunk
            if hasattr(chunk.metadata, "orig_elements") and chunk.metadata.orig_elements:

                for el in chunk.metadata.orig_elements:
                    if isinstance(el, Table):
                        tables.append(el)

                    elif isinstance(el, Image):
                        images.append(el.metadata.image_base64)

        return texts, tables, images
        

class MultimodalRAGPipeline:
    """
    Advanced RAG pipeline supporting text, tables, and images
    Uses MultiVectorRetriever for retrieval and GPT-4o-mini for generation
    """
    
    def __init__(
        self,
        collection_name: str = "multi-model-rag",
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.0,
        top_k: int = 5
    ):
        """
        Initialize the multimodal RAG pipeline
        
        Args:
            collection_name: Name for the Chroma collection
            model_name: OpenAI model to use (gpt-4o-mini for multimodal)
            temperature: LLM temperature setting
            top_k: Number of documents to retrieve
        """
        # Initialize vector store
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=OpenAIEmbeddings()
        )
        
        # Initialize document store for raw content
        self.docstore = InMemoryStore()
        self.id_key = "doc_id"
        
        # Initialize retriever
        self.retriever = MultiVectorRetriever(
            vectorstore=self.vectorstore,
            docstore=self.docstore,
            id_key=self.id_key,
            search_kwargs={"k": top_k}
        )
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            max_tokens=2000
        )
        
        # Track document types for proper handling
        self.doc_type_map = {}  # Maps doc_id to type (text, table, image)
           
    def add_texts(
        self,
        texts: List[str],
        text_summaries: List[str]
    ) -> List[str]:
        """
        Add text documents to the retriever
        
        Args:
            texts: Raw text content
            text_summaries: Summaries for semantic search
            metadata: Optional metadata for each text
            
        Returns:
            List of document IDs
        """
        doc_ids = [str(uuid.uuid4()) for _ in texts]
        
        # Create summary documents for vector store
        summary_docs = [
            Document(
                page_content=summary,
                metadata={
                    self.id_key: doc_ids[i],
                    "doc_type": "text"
                }
            )
            for i, summary in enumerate(text_summaries)
        ]
        
        # Add summaries to vector store
        self.retriever.vectorstore.add_documents(summary_docs)
        
        # Store raw texts in docstore
        self.retriever.docstore.mset(list(zip(doc_ids, texts)))
        
        # Track document types
        for doc_id in doc_ids:
            self.doc_type_map[doc_id] = "text"
        
        return doc_ids
    
    def add_tables(
        self,
        tables: List[str],
        table_summaries: List[str]
    ) -> List[str]:
        """
        Add table documents to the retriever
        
        Args:
            tables: Raw table content (as markdown/HTML/text)
            table_summaries: Summaries for semantic search
            metadata: Optional metadata for each table
            
        Returns:
            List of document IDs
        """
        doc_ids = [str(uuid.uuid4()) for _ in tables]
        
        # Create summary documents for vector store
        summary_docs = [
            Document(
                page_content=summary,
                metadata={
                    self.id_key: doc_ids[i],
                    "doc_type": "table"
                }
            )
            for i, summary in enumerate(table_summaries)
        ]
        
        # Add summaries to vector store
        self.retriever.vectorstore.add_documents(summary_docs)
        
        # Store raw tables in docstore
        self.retriever.docstore.mset(list(zip(doc_ids, tables)))
        
        # Track document types
        for doc_id in doc_ids:
            self.doc_type_map[doc_id] = "table"
        
        return doc_ids
    
    def add_images(
        self,
        images: List[str],  # Can be paths or base64 strings
        image_summaries: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> List[str]:
        """
        Add image documents to the retriever
        
        Args:
            images: Image file paths or base64 strings
            image_summaries: Summaries/descriptions for semantic search
            metadata: Optional metadata for each image
            are_paths: Whether images are file paths (True) or base64 strings (False)
            
        Returns:
            List of document IDs
        """
        doc_ids = [str(uuid.uuid4()) for _ in images]
        
        # Create summary documents for vector store
        summary_docs = [
            Document(
                page_content=summary,
                metadata={
                    self.id_key: doc_ids[i],
                    "doc_type": "image"
                }
            )
            for i, summary in enumerate(image_summaries)
        ]
        
        # Add summaries to vector store
        self.retriever.vectorstore.add_documents(summary_docs)
        
        # Store encoded images in docstore
        self.retriever.docstore.mset(list(zip(doc_ids, images)))
        
        # Track document types
        for doc_id in doc_ids:
            self.doc_type_map[doc_id] = "image"
        
        return doc_ids
    
    # def _get_metadata_value(self, metadata: Any, key: str, default: Any = None) -> Any:
    #     """
    #     Safely extract value from metadata (handles both dict and object types)
        
    #     Args:
    #         metadata: Metadata object (dict or ElementMetadata)
    #         key: Key to extract
    #         default: Default value if key not found
            
    #     Returns:
    #         Extracted value or default
    #     """
    #     if isinstance(metadata, dict):
    #         return metadata.get(key, default)
    #     else:
    #         # Handle object types (like ElementMetadata)
    #         return getattr(metadata, key, default)


    
    def prepare_context(
        self,
        retrieved_docs) -> Tuple[str, List[Dict]]:
        """
        Prepare context from retrieved documents
        Separates text/tables from images for proper formatting
        
        Args:
            retrieved_docs: Documents retrieved from vector store
            
        Returns:
            Tuple of (text_context, image_contents)
        """
        text_parts = []
        image_contents = []
        table_contents = []
        
        for i, doc in enumerate(retrieved_docs):
            # Get the doc_id from metadata
            orignal_elements = doc.metadata.orig_elements
            for ele in orignal_elements:   
                elem_dict = ele.to_dict()         
                doc_type = elem_dict.get('type', '')
                
                # if doc_type == "text":
                #     text_parts.append(f"[Text Document {i+1}]\n{raw_content}\n")
                
                if doc_type == "Table":
                    metadata = elem_dict.get('metadata', {})
                    if 'text_as_html' in metadata:
                        table_contents.append(metadata['text_as_html'])

                elif doc_type == "Image":
                    # Images are stored as base64 strings
                    metadata = elem_dict.get('metadata', {})
                    if 'image_base64' in metadata:
                        image_contents.append(metadata['image_base64'])

                else:
                    # Text elements (NarrativeText, Title, ListItem, etc.)
                    text_content = elem_dict.get('text', '')
                    if text_content and text_content.strip():
                        text_parts.append(text_content)


        return {
        "images": image_contents,
        "tables": table_contents,
        "texts": text_parts}

    
    def build_prompt(self, kwargs):
        """
        Build multimodal prompt with text, tables, and images
        
        Args:
            kwargs: Dict with 'context' and 'question'
            
        Returns:
            ChatPromptTemplate with multimodal content
        """
        docs_by_type = kwargs["context"]
        user_question = kwargs["question"]
        
        # Build text context
        context_parts = []
        
        print("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@", docs_by_type["texts"])
        # Add text content
        if docs_by_type["texts"]:
            context_parts.append("=== TEXT CONTENT ===")
            context_parts.append("\n\n".join(docs_by_type["texts"]))
        
        # Add table content
        if docs_by_type["tables"]:
            context_parts.append("\n=== TABLES ===")
            for i, table in enumerate(docs_by_type["tables"], 1):
                context_parts.append(f"\nTable {i}:\n{table}")
        
        context_text = "\n".join(context_parts)
        
        # Construct prompt
        prompt_template = f"""Answer the question based only on the following context, which can include text, tables, and images.

    Context:
    {context_text}

    Question: {user_question}

    Instructions:
    - Use information from text, tables, and images to answer comprehensively
    - If tables contain relevant data, reference specific values
    - If images show relevant information, describe what you observe
    - Cite which sources you used (text, specific tables, or images)
    - If the context doesn't contain enough information, say so
    """
        
        # Build prompt content with text
        prompt_content = [{"type": "text", "text": prompt_template}]
        
        # Add images
        if docs_by_type["images"]:
            for image_b64 in docs_by_type["images"]:
                prompt_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                })
        
        return ChatPromptTemplate.from_messages([
            HumanMessage(content=prompt_content),
        ])
    
    def create_chain(self):
        chain = (
            {
                "context": self.retriever | RunnableLambda(self.prepare_context),
                "question": RunnablePassthrough(),
            }
            | RunnableLambda(self.build_prompt)
            | self.llm
            | StrOutputParser()
        )
        return chain




if __name__ == "__main__":

    pdf_path = "./data/attention_all_you_need.pdf"

    ## step 1: process document and seperate text, tables and images
    processor = DocumentProcessor()
    partition_chunks = processor.split_pdf_into_chunks(pdf_path)
    print(partition_chunks)

    texts, tables, images = processor.seperate_text_table_image(partition_chunks)   
    print("Texts: ", len(texts))
    print("Tables: ", len(tables))
    print("Images: ", len(images))

    ## step 2: create summary model
    model_creator = ModelCreator()

    ## step 3: Summarize text and table
    text_table_summary_chain = model_creator.summarize_text_table()
    text_summaries = text_table_summary_chain.batch(texts, {"max_concurrency": 1})

    table_html = [table.metadata.text_as_html for table in tables]
    table_summaries = text_table_summary_chain.batch(table_html, {"max_concurrency": 1})
    

    ## step 4: Summarize the image
    image_summary_chain = model_creator.summarize_image()
    image_summaries = image_summary_chain.batch(images)
    
    ## step 5: add text, image and table to vectorstore
    pipeline = MultimodalRAGPipeline(
        collection_name="advanced-multimodal-rag",
        model_name="gpt-4o-mini",
        temperature=0.0,
        top_k=5
    )

    text_ids = pipeline.add_texts(texts, text_summaries)
    print(f"Added {len(text_ids)} text documents")

    table_ids = pipeline.add_tables(tables, table_summaries)
    print(f"Added {len(table_ids)} table documents")

    image_ids = pipeline.add_images(images, image_summaries)
    print(f"Added {len(image_ids)} table documents")

    question = "what is multihead attention?"
    chain = pipeline.create_chain()
    answer = chain.invoke(question)
    print(f"Answer: {answer}")
    
