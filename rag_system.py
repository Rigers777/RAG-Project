from pathlib import Path
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load the document
file_path = Path("data/knowledge.txt")
text = file_path.read_text(encoding="utf-8")

documents = [
    Document(
        page_content=text,
        metadata={"source": str(file_path)}
    )
]

# 2. Split the document into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print(f"Number of chunks: {len(chunks)}")

# 3. Create embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# 4. Store embeddings in ChromaDB
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings
)

# 5. Initialize the language model
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0,
    num_ctx=2048
)

print("\nRAG System is ready!")

# 6. Ask questions
while True:

    question = input("\nEnter your question: ")

    if question.lower().strip() == "exit":
        print("RAG System closed.")
        break

    if not question.strip():
        continue

    # Retrieve relevant chunks
    results = vector_store.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        doc.page_content for doc in results
    )

    # Create the prompt
    prompt = f"""
    Answer the question using only the context below.
    If the answer is not in the context, say that
    you do not have enough information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    # Generate the answer
    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response.content)

    print("\nRetrieved Context:")
    print(context)
