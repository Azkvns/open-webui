FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && groupadd --gid 10001 modelservice \
    && useradd --uid 10001 --gid 10001 --no-create-home modelservice
COPY mac_agent.py ./
USER 10001:10001
EXPOSE 1235
ENTRYPOINT ["python", "/app/mac_agent.py", "--config", "/config/config.json"]
