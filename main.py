import logging
import uuid
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
import inngest
import inngest.fast_api
from openai import OpenAI, AuthenticationError, APIStatusError

from data_loader import load_and_chunk_pdf, embed_text
from qdrant_storage.vector_db import QdrantStorage
from customs import RAGUpsertResult, RAGChunkSrc

load_dotenv()

app = FastAPI()

# ------------------ CLIENTS ------------------

inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer()
)

# OpenAI SDK is used purely as the HTTP client — all calls go to OpenRouter (OpenAI-compatible API)
openrouter_client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# ------------------ INGEST FUNCTION ------------------

@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
)
async def rag_ingest_pdf(ctx: inngest.Context):

    def _load(ctx: inngest.Context) -> RAGChunkSrc:
        print("RAW EVENT:", ctx.event.name, ctx.event.data)

        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)

        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkSrc(chunks=chunks, source_id=source_id)

    def _upsert(chunks_and_src: RAGChunkSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id

        vecs = embed_text(chunks)

        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}"))
            for i in range(len(chunks))
        ]

        payloads = [
            {"source": source_id, "text": chunks[i]}
            for i in range(len(chunks))
        ]

        QdrantStorage().upsert(ids, vecs, payloads)
        return RAGUpsertResult(ingested=len(chunks))

    chunks_and_src = await ctx.step.run(
        "load-and-chunk",
        lambda: _load(ctx),
        output_type=RAGChunkSrc
    )

    ingested = await ctx.step.run(
        "embed-and-upsert",
        lambda: _upsert(chunks_and_src),
        output_type=RAGUpsertResult
    )

    return ingested.model_dump()

# ------------------ QUERY AGENT ------------------

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5

@app.post("/query")
async def query_rag(req: QueryRequest):
    # Step 1: embed the question
    try:
        query_vec = embed_text([req.question])[0]
    except AuthenticationError:
        raise HTTPException(status_code=502, detail="OpenRouter API key is invalid or expired. Check your .env file and RESTART the uvicorn server.")
    except APIStatusError as e:
        raise HTTPException(status_code=502, detail=f"OpenRouter API error during embedding: {e.message}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Embedding failed: {str(e)}")

    # Step 2: search Qdrant
    store = QdrantStorage()
    found = store.search(query_vec, req.top_k)

    if not found["contexts"]:
        raise HTTPException(
            status_code=404,
            detail="No documents found in the vector store. Please ingest a PDF first using the 'Ingest Document' button."
        )

    context_block = "\n\n".join(found["contexts"])

    # Step 3: call LLM via OpenRouter
    try:
        completion = openrouter_client.chat.completions.create(
            model="openai/gpt-4o-mini",  # OpenRouter model ID format: provider/model
            messages=[
                {"role": "system", "content": "Answer strictly using the provided context."},
                {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {req.question}"}
            ],
            temperature=0.2,
            max_tokens=512
        )
    except AuthenticationError:
        raise HTTPException(status_code=502, detail="OpenRouter API key is invalid or expired. Check your .env file and RESTART the uvicorn server.")
    except APIStatusError as e:
        raise HTTPException(status_code=502, detail=f"LLM API error: {e.message}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {str(e)}")

    answer = completion.choices[0].message.content.strip()

    return {
        "answer": answer,
        "sources": found["sources"],
        "num_contexts": len(found["contexts"])
    }

# ------------------ INGEST ENDPOINTS ------------------

class IngestRequest(BaseModel):
    pdf_path: str
    source_id: str | None = None

@app.post("/ingest")
async def ingest_pdf(req: IngestRequest):
    """Trigger the Inngest rag/ingest_pdf workflow (requires Inngest Dev Server running)."""
    await inngest_client.send(
        inngest.Event(
            name="rag/ingest_pdf",
            data={"pdf_path": req.pdf_path, "source_id": req.source_id or req.pdf_path}
        )
    )
    return {"status": "event sent", "pdf_path": req.pdf_path}

@app.post("/ingest/sync")
async def ingest_pdf_sync(req: IngestRequest):
    """
    Synchronous ingest — no Inngest Dev Server needed.
    Loads, chunks, embeds and stores the PDF directly in this process.
    Use this on Windows / environments where the Inngest CLI cannot be installed.
    """
    source_id = req.source_id or req.pdf_path

    chunks = load_and_chunk_pdf(req.pdf_path)
    if not chunks:
        raise HTTPException(status_code=400, detail="PDF produced no text chunks. Is it a scanned/image PDF?")

    vecs = embed_text(chunks)

    ids = [
        str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}"))
        for i in range(len(chunks))
    ]
    payloads = [
        {"source": source_id, "text": chunks[i]}
        for i in range(len(chunks))
    ]

    QdrantStorage().upsert(ids, vecs, payloads)
    return {"status": "ok", "ingested": len(chunks), "source_id": source_id}

# ------------------ FASTAPI ↔ INNGEST ------------------

inngest.fast_api.serve(
    app,
    inngest_client,
    functions=[rag_ingest_pdf]
)
