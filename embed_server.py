from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, CrossEncoder
import uvicorn

app = FastAPI()
model = SentenceTransformer("NAMAA-Space/bojji", trust_remote_code=True)

class EmbedRequest(BaseModel):
    input: list[str]

@app.post("/v1/embeddings")
def embed(req: EmbedRequest):
    embeddings = model.encode(req.input).tolist()
    return {
        "data": [{"embedding": e, "index": i} for i, e in enumerate(embeddings)],
        "model": "NAMAA-Space/bojji"
    }


class RerankRequest(BaseModel):
    query: str
    documents: list[str]

reranker = CrossEncoder('ALJIACHI/Mizan-Rerank-v1')

@app.post("/v1/rerank")
def rerank(req: RerankRequest):
    pairs = [[req.query, doc] for doc in req.documents]
    scores = reranker.predict(pairs).tolist()
    # Optional: sort by score
    sorted_docs = sorted(zip(req.documents, scores), key=lambda x: x[1], reverse=True)
    return {"results": [{"document": doc, "score": s} for doc, s in sorted_docs]}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)