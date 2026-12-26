# syntax=docker/dockerfile:1
FROM python:3.11-slim
RUN useradd --create-home --uid 1000 app
WORKDIR /app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
      torch==2.14.1 torchvision==0.29.1
COPY pyproject.toml README.md ./
RUN mkdir -p src/ddpm && touch src/ddpm/__init__.py
RUN pip install --no-cache-dir ".[serve]"
COPY src/ src/
RUN pip install --no-cache-dir --no-deps .
ENV DEVICE=cpu
EXPOSE 8000
CMD ["uvicorn", "ddpm.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]