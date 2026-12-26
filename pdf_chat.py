
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


# 1. Load the PDF document
pdf_path = Path(__file__).resolve().parent / "data" / "rag_survey.pdf"

reader = PdfReader(pdf_path)

documents = []

print(f"Total PDF pages: {len(reader.pages)}")

for i, page in enumerate(reader.pages):

    text = page.extract_text() or ""

    if text.strip():
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": pdf_path.name,
                    "page": i + 1
                }
            )
        )

if not documents:
    raise ValueError("No readable text found in the PDF.")

print(f"Successfully loaded pages: {len(documents)}")


# 2. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = text_splitter.split_documents(documents)

print(f"Total text chunks: {len(chunks)}")


# 3. Initialize the embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# 4. Create the ChromaDB vector database
print("Creating vector database...")

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="rag_pdf"
)

print("Vector database created successfully!")


# 5. Initialize the language model
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0,
    num_ctx=4096
)


# 6. Start the PDF chatbot
print("\n" + "=" * 50)
print("LOCAL PDF CHATBOT")
print("Model: Llama 3.2")
print("Vector Database: ChromaDB")
print("Document: rag_survey.pdf")
print("Type 'exit' to close the chatbot.")
print("=" * 50)


while True:

    question = input("\nEnter your question: ").strip()

    if question.lower() == "exit":
        print("PDF Chatbot closed.")
        break

    if not question:
        continue

    # 7. Retrieve relevant document chunks
    results = vector_store.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        f"[Page {doc.metadata['page']}]\n{doc.page_content}"
        for doc in results
    )

    # 8. Create the prompt
    prompt = f"""
    You are an academic PDF assistant.

    Answer the question using only the provided context.
    Combine relevant information when necessary.
    Provide a clear and accurate answer.

    If the context does not contain enough information,
    state that you do not have enough information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    # 9. Generate the answer
    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response.content)

    # 10. Display retrieved source pages
    pages = sorted(
        set(doc.metadata["page"] for doc in results)
    )

    print("\nRetrieved Source Pages:")
    print(", ".join(str(page) for page in pages))

    print("\nRetrieved Context:")
    print(context)

    print("\n" + "-" * 50)
