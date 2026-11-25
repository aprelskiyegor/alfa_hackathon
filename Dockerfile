# Локальная проверка в условиях платформы: Python 3.12 и версии из requirements.txt организаторов.
# docker build -t alfa-agent . && docker run --rm --network none -e AGENT_TIME_BUDGET=600 \
#   -v "$PWD/../data/Регрессия:/task" alfa-agent /task/task.md
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY solution.py agent_*.py ./
ENTRYPOINT ["python", "solution.py"]
