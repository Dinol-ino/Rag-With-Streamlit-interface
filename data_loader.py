from dotenv import load_dotenv
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from openai import OpenAI   # OpenAI SDK used as HTTP client — API calls go to OpenRouter
import os

load_dotenv()

# OpenRouter is OpenAI-API-compatible; we point the SDK at OpenRouter's base URL.
openrouter_client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# OpenRouter model ID format: "provider/model-name"
EMBED_MODEL = "openai/text-embedding-3-large"  # 3072-dim embeddings via OpenRouter → OpenAI

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)

def load_and_chunk_pdf(path: str) -> list[str]:
    docs = PDFReader().load_data(file=path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for text in texts:
        chunks.extend(splitter.split_text(text))
    return chunks

def embed_text(texts: list[str]) -> list[list[float]]:
    response = openrouter_client.embeddings.create(
        model=EMBED_MODEL,
        input=texts
    )
    return [item.embedding for item in response.data]
