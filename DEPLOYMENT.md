# Conclave Deployment

This deployment guide is aligned with the Qwen Cloud proof-of-deployment checklist:
the backend should run on Alibaba Cloud, expose a verifiable health endpoint, use
Qwen Cloud API credentials from environment variables, and include public repo
instructions plus an open-source license.

## Requirements Covered

- Code repository includes source, docs, and `LICENSE`.
- Architecture is documented in `ARCHITECTURE.md`.
- Web demo is served by FastAPI at `/`.
- Backend health proof is available at `/health`.
- Qwen Cloud API settings live in `.env`; secrets are never hardcoded.
- Docker and bare-metal ECS/SAS deployment paths are both supported.

## Qwen Cloud Configuration

Copy the example and set your key:

```bash
cp .env.example .env
```

For pay-as-you-go keys:

```env
DASHSCOPE_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1
DASHSCOPE_API_KEY=<pay_as_you_go_key>
```

For Token Plan keys:

```env
DASHSCOPE_BASE_URL=https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
DASHSCOPE_API_KEY=<token_plan_key>
```

The app validates the key/base URL pairing at startup and reports common mismatches
through the CLI, `/api/config`, and the web event stream.

## Local Verification

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-server.txt
bash scripts/verify.sh
```

## Docker Deployment

```bash
docker compose up -d --build
curl http://localhost:8000/health
```

Open `http://localhost:8000` and run a scenario. Use the Demo checkbox only for
synthetic structural testing; live judging should use a real Qwen Cloud key.

## Alibaba Cloud ECS

1. Create an ECS instance with Ubuntu 22.04 or 24.04 LTS.
2. Open only the ports you need in the security group:
   - `22/tcp` from your IP for SSH.
   - `80/tcp` and `443/tcp` if you put Nginx/TLS in front.
   - `8000/tcp` only from your IP or load balancer if exposing Uvicorn directly.
3. Install Docker:

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
```

4. Clone the repository, configure `.env`, and start:

```bash
git clone <your-public-repo-url> /opt/conclave
cd /opt/conclave
cp .env.example .env
nano .env
docker compose up -d --build
curl http://127.0.0.1:8000/health
```

## Alibaba Cloud SAS

Simple Application Server is suitable when Conclave calls Qwen Cloud APIs and
does not need a local GPU. Use the same Docker deployment steps after creating
an Ubuntu image and opening the selected HTTP port.

## Proof Screenshot Checklist

For the submission proof, capture a screenshot that shows:

- Alibaba Cloud ECS/SAS Workbench or instance overview.
- The running Conclave process/container.
- `curl http://127.0.0.1:8000/health` returning `{"status":"ok",...}`.
- The browser UI at `http://<server-ip>:8000` or your domain.

Do not include `.env` contents or API keys in screenshots.
