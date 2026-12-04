FROM python:3.14-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/app.py src/app.py
COPY src/__init__.py src/__init__.py
COPY model/ model/
ENV MODEL_VERSION=1.0
EXPOSE 8000
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]