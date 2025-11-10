"""
LangChain Showcase Demo
------------------------
This demo shows how to build an AI-powered Question Answering System
using LangChain, OpenAI, and FAISS Vector Store.

Key Concepts Demonstrated:
1. Loading and chunking text documents
2. Generating embeddings
3. Storing embeddings in a vector database (FAISS)
4. Retrieving relevant context for a query
5. Using an LLM (OpenAI) to answer based on retrieved context
"""

# =========================
# 🧩 Import Required Modules
# =========================
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.docstore.document import Document
import os

# =====================================
# 🔧 Step 1: Set up API Key Environment
# =====================================
# Replace with your OpenAI API key or set via environment variable
os.environ["OPENAI_API_KEY"] = "your_openai_api_key_here"

# ====================================
# 📚 Step 2: Load a Sample Knowledge Base
# ====================================
text = """
LangChain is an open-source framework designed to help developers build powerful applications that are powered by large language models (LLMs).
It provides components and templates to chain together multiple prompts, tools, models, and external data sources.

Key Features:
- Chains: Connect multiple LLM calls in sequence for multi-step reasoning.
- Agents: Give LLMs the ability to decide what actions to take next (like searching the web or running a calculator).
- Memory: Allow your chatbot to remember context from previous interactions.
- Vector Stores: Store and retrieve information using embeddings (numerical vector representations of text).
- Integrations: Connect with tools like OpenAI, HuggingFace, FAISS, Pinecone, and more.

LangChain is widely used in building chatbots, AI tutors, intelligent search systems, summarizers, and virtual assistants.
"""

# Create a few artificial paragraphs to make it larger
extra_info = """
LangChain enables developers to work with both structured and unstructured data sources.
It supports retrieval from text files, CSVs, PDFs, and APIs.
A popular use case is "Retrieval-Augmented Generation" (RAG), where an LLM retrieves facts from an external source before answering.
This helps improve accuracy and reliability.

Another key aspect is the modularity — you can plug in different vector databases, models, or retrievers.
This flexibility makes LangChain a great choice for research, education, and production-grade AI applications.
"""

# Combine documents
full_text = text + "\n" + extra_info

# =================================================
# ✂️ Step 3: Split the Document into Manageable Chunks
# =================================================
print("🔹 Splitting text into chunks...")
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.split_text(full_text)

docs = [Document(page_content=chunk) for chunk in chunks]
print(f"✅ Total Chunks Created: {len(docs)}")

# ====================================
# 🧠 Step 4: Generate Embeddings & Store in FAISS
# ====================================
print("🔹 Generating embeddings and building FAISS index...")
embeddings = OpenAIEmbeddings()
vector_store = FAISS.from_documents(docs, embeddings)

print("✅ Vector Store successfully created!")

# =====================================
# 🔍 Step 5: Create a Retriever + QA Chain
# =====================================
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"   # “stuff” = simple combine documents into a single prompt
)

# =====================================
# 💬 Step 6: Ask Interactive Questions
# =====================================
print("\n==============================")
print("🤖 LangChain Q&A System Ready!")
print("==============================")
print("Type your question below (or 'exit' to quit)\n")

while True:
    user_query = input("❓ Ask a question: ").strip()
    if user_query.lower() in ["exit", "quit"]:
        print("👋 Exiting demo. Have a great day!")
        break

    print("🔎 Retrieving relevant context and generating answer...\n")
    answer = qa_chain.run(user_query)
    print("💡 Answer:", answer)
    print("-" * 60)
