import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
# from langchain.chains import RetrievalQA
from langchain_classic.chains import RetrievalQA

class ResearchAssistant:
    def __init__(self):
        self.groq_api_key = None
        self.vector_store = None
        self.qa_chain = None

    def set_api_key(self, key):
        self.groq_api_key = key
        os.environ["GROQ_API_KEY"] = key

    def process_pdf(self, file_path):
        """1. Ingest and Chunk the PDF"""
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        
        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_documents(documents)
        return chunks

    def create_vector_store(self, chunks):
        """2. Index the chunks (Using Free Local Embeddings)"""
        # This uses your CPU to create embeddings (Free)
        # It might take a few seconds longer than OpenAI, but it costs $0
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        
        self.vector_store = FAISS.from_documents(chunks, embeddings)
        return "Processing Complete. Paper Indexed."

    def setup_qa_chain(self):
        """3. Setup the RAG Chat Chain (Using Groq + Llama 3)"""
        if not self.vector_store:
            return None
        
        if not self.groq_api_key:
            raise ValueError("Groq API Key not set")
            
        # Using Llama 3 via Groq
        llm = ChatGroq(
            temperature=0, 
            model_name="llama-3.1-8b-instant"
        )
        
        retriever = self.vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )

    def ask_question(self, query):
        """4. Answer questions"""
        if not self.qa_chain:
            return "Please process a paper first.", []
        
        result = self.qa_chain.invoke({"query": query})
        answer = result["result"]
        
        # Basic source citation
        sources = [doc.metadata.get("page", 0) for doc in result["source_documents"]]
        return answer, sources