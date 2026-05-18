FROM python:3.10-slim

WORKDIR /app

# Copy requirements and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding and reranking models during build
# This saves the user from downloading them on first run.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('NAMAA-Space/bojji', trust_remote_code=True); CrossEncoder('ALJIACHI/Mizan-Rerank-v1')"

# Copy the rest of the application code
COPY embed_server.py .

EXPOSE 8000

CMD ["python", "embed_server.py"]