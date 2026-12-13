FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml ./
COPY reportlens ./reportlens
RUN pip install --no-cache-dir ".[local]"
COPY data/index ./data/index
EXPOSE 8000
CMD ["uvicorn", "reportlens.api:app", "--host", "0.0.0.0", "--port", "8000"]
