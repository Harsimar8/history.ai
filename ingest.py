import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def ingest_document(file_path):
    print(f"🔄 Loading document: {file_path}...")
    
    # 1. Detect file type and load the data
    if file_path.endswith('.pdf'):
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path)
    raw_documents = loader.load()
    
    # 2. Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(raw_documents)
    print(f"✂️ Split document into {len(chunks)} chunks.")
    
    # 3. Initialize stable, 100% local HuggingFace embeddings
    print("✨ Loading local embedding model (No API keys needed)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 4. Store and Persist into FAISS Index
    print("📦 Vectorizing chunks locally and saving to FAISS Index...")
    vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)
    vector_store.save_local("faiss_db")
    print("✅ Ingestion complete! Local database successfully saved to 'faiss_db'.")

if __name__ == "__main__":
    file_to_upload = "indian-history.pdf" 
    
    if not os.path.exists(file_to_upload):
        print(f"❌ Error: Could not find '{file_to_upload}' in this folder.")
    else:
        ingest_document(file_to_upload)