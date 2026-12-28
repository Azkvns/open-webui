FROM node:22-bookworm-slim AS sdk
WORKDIR /sdk
COPY package.json package-lock.json ./
RUN npm ci --omit=dev --ignore-scripts

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt ./
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir -r requirements.txt \
    && groupadd --gid 10001 modelservice \
    && useradd --uid 10001 --gid 10001 --no-create-home modelservice
COPY --from=sdk /usr/local/bin/node /usr/local/bin/node
COPY --from=sdk /sdk/node_modules ./node_modules
COPY package.json mac_agent.py host_launcher.py runtime_sdk.py sdk_bridge.mjs ./
RUN node --input-type=module -e "import('@lmstudio/sdk')"
USER 10001:10001
EXPOSE 1235
ENTRYPOINT ["python", "/app/mac_agent.py", "--config", "/config/config.json"]
