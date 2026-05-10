from fastapi import APIRouter
from app.services.llm_service import ask_llm
from fastapi import UploadFile, File
import shutil
from app.services.pdf_service import extract_text_from_pdf
from app.services.chunk_service import chunk_text
from app.services.embedding_service import generate_embeddings
from sentence_transformers import SentenceTransformer
from app.services.vector_store_service import VectorStore
from app.services.rag_service import build_prompt
vector_store = VectorStore()
from app.services.local_llm_service import ask_local_llm

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

router = APIRouter()


@router.get("/")
def health_check():

    return {
        "status": "AI Document Assistant Running"
    }


@router.get("/ask")
def ask_question():

    response = ask_llm(
        "Explain Retrieval Augmented Generation in simple words"
    )

    return {
        "response": response
    }

@router.post("/upload-pdf")
def upload_pdf(file: UploadFile = File(...)):

    file_path = f"documents/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    extracted_text = extract_text_from_pdf(file_path)

    chunks = chunk_text(extracted_text)

    vectors = generate_embeddings(chunks)

    vector_store.create_index(
        vectors,
        chunks
    )

    return {
        "filename": file.filename,
        "total_chunks": len(chunks),
        "message": "Embeddings stored in FAISS"
    }

@router.get("/search")
def search_query(query: str):

    query_embedding = embedding_model.encode(query)

    results = vector_store.search(
        query_embedding
    )

    return {
        "query": query,
        "results": results
    }

@router.get("/ask-rag")
def ask_rag(query: str):

    query_embedding = embedding_model.encode(query)

    retrieved_chunks = vector_store.search(
        query_embedding,
        top_k=8
    )

    prompt = build_prompt(
        query,
        retrieved_chunks
    )

    answer = ask_local_llm(prompt)

    return {
        "query": query,
        "answer": answer,
        "retrieved_chunks": retrieved_chunks
    }