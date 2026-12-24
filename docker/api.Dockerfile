# syntax=docker/dockerfile:1
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
      torch==2.14.1 torchvision==0.29.1
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir ".[serve]"
ENV DEVICE=cpu
EXPOSE 8000
CMD ["uvicorn", "ddpm.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]