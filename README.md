## 📚 Multi-Modal RAG System using Unstructured & Docling

This repository implements a **Multi-Modal Retrieval-Augmented Generation (RAG)** system using two different document processing approaches:

- 🔹 **Unstructured-based pipeline** (fast, general-purpose parsing)  
- 🔹 **Docling-based pipeline** (layout-aware, structure-preserving)  

The project is designed to **compare, experiment, and build production-ready RAG systems** capable of handling:

- 📄 Text  
- 📊 Tables  
- 🖼 Images  

---

## 🚀 Key Features

- 🧠 Multi-modal document understanding (text + tables + images)  
- 📄 Two independent RAG pipelines: **Unstructured** & **Docling**  
- 🔍 Semantic search using embeddings  
- 🧩 Modular architecture for easy experimentation  
- 🖼 Image extraction and processing (Docling)  

---

## 🧠 What is Multi-Modal RAG?

Traditional **RAG systems** primarily work with **text-only data**.

**Multi-Modal RAG** extends this capability by incorporating multiple data types:

- 📄 **Text**  
- 📊 **Tables**  
- 🖼 **Images**  

### 🚀 Why it matters

This enables the system to:

- Understand document **structure and layout**  
- Retrieve more **relevant and contextual information**  
- Generate more **accurate and complete answers**  

## 🔍 Pipeline Overview

### 1️⃣ Unstructured Pipeline

The **Unstructured pipeline** focuses on:

- Extracting raw text from documents (PDF, HTML, images)
- OCR support for scanned files
- Basic chunking and embedding

#### ✅ Best For

- Simple PDFs  
- Fast processing  
- General-purpose RAG systems  

---

### 2️⃣ Docling Pipeline

The **Docling pipeline** is more advanced and focuses on:

- Layout-aware document understanding  
- Structure-preserving chunking  
- Table and image extraction  
- Multi-modal RAG (text + visuals)  

#### ✅ Best For

- Complex PDFs (reports, invoices, research papers)  
- Documents with tables and structured layouts  
- High-quality retrieval  

---

### ⚖️ Unstructured vs Docling

| Feature           | Unstructured | Docling    |
|------------------ |------------- |----------- |
| Parsing Speed     | Fast         | Moderate   |
| Layout Awareness  | Limited      | Strong     |
| Table Handling    | Basic        | Advanced   |
| Image Handling	| Limited	   | Advanced   |
| Chunk Quality	    | Standard	   | Context-aware |
| Use Case	        | Simple docs  | Complex structured docs |

---

### ⚙️ Installation

1. Clone Repository
    ```
    git clone https://github.com/your-username/multimodal-rag.git

    cd multimodal-rag 
    ```

2. Create Virtual Environment
    ```
    python -m venv rag_env
    ```
    #### Activate (Linux / WSL)
    ```
    source rag_env/bin/activate
    ```
    #### Activate (Windows)
    ```
    rag_env\Scripts\activate
    ```

3. Install Dependencies
    ```
    pip install -r requirements.txt
    ```

4. Environment Variables
    ```
    Create a .env file:

    OPENAI_API_KEY=your_api_key_here
    ```
5.  Usage

    Run Unstructured Pipeline
    ```
    python unstructured/rag_pipeline.py
    ```
    Run Docling Pipeline
    ```
    python docling/docling_pipeline.py
    ```