FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-mvp.txt .
RUN pip install --no-cache-dir -r requirements-mvp.txt
COPY solution.py .
COPY ruzik_agent/ ruzik_agent/
ENTRYPOINT ["python", "/app/solution.py"]
