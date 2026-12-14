FROM python:3.11-slim

# System fonts for Unicode math symbols in PDF exports (DejaVu Sans)
RUN apt-get update && \
    apt-get install -y --no-install-recommends fonts-dejavu-core fonts-dejavu-extra && \
    rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces executes containers under non-root UID 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1

# Hugging Face Spaces routes traffic to port 7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
