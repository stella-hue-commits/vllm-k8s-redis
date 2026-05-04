# vLLM + Redis + Kubernetes (tiny stack)

A minimal reference layout: a small **gateway** that proxies OpenAI-compatible chat to **vLLM** and optionally caches responses in **Redis**, plus **Kubernetes** manifests and a **benchmark** harness.

## Layout

| Path | Purpose |
|------|---------|
| `gateway/` | FastAPI proxy + Redis cache (SHA256 key, TTL) |
| `k8s/` | Namespace, Redis, vLLM, gateway, Services |
| `benchmark/` | Async load generator (latency percentiles) |
| `docker-compose.yaml` | Local stack without Kubernetes |
| `.devcontainer/` | [GitHub Codespaces](https://docs.github.com/en/codespaces) dev container (Docker, kubectl, GitHub CLI, Python) |

## GitHub Codespaces

1. Push this repository to GitHub (see **Push to GitHub** below).
2. On the repo page, click **Code** → **Codespaces** → **Create codespace on main** (or your default branch).
3. When the container finishes building, use the integrated terminal. Example:

```bash
# Benchmark deps (also installed on create via postCreateCommand)
pip3 install --user -r benchmark/requirements.txt

# Docker Compose: default Codespaces VMs do not expose an NVIDIA GPU to containers,
# so `vllm` may fail to start. Options: comment `gpus: all` and point gateway at an
# external vLLM URL, or run compose for redis + gateway only and set VLLM_BASE.
docker compose up --build
```

Forwarded ports **8080**, **8000**, and **6379** are configured for visibility in the Codespaces ports panel.

## Push to GitHub

From your machine (after a local commit exists):

```bash
cd vllm-k8s-redis
gh auth login
gh repo create vllm-k8s-redis --public --source=. --remote=origin --push
```

Or create an empty repo in the GitHub UI, then:

```bash
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```

Set your git author locally if needed: `git config user.name "..."` and `git config user.email "..."`.

## Prerequisites

- **GPU nodes** for vLLM in production (vLLM is built for CUDA). Adjust `k8s/vllm-deployment.yaml` `resources.limits.nvidia.com/gpu` and node selectors for your cluster.
- For **CPU-only** experimentation, swap the vLLM image/command for a stub or use a cluster with GPUs.

## Local (Docker Compose)

Requires a machine where Docker can access **NVIDIA GPUs** (the `vllm` service uses `gpus: all`). On hosts without a GPU, remove or comment the `gpus: all` line and use a cluster with GPUs instead, or replace the `vllm` service with your own upstream for development.

```bash
cd vllm-k8s-redis
export VLLM_MODEL=facebook/opt-125m   # optional override
docker compose up --build
```

Set `VLLM_MODEL` to a model you can pull (default `facebook/opt-125m` is small). The gateway listens on `http://localhost:8080` and forwards to vLLM at `http://vllm:8000`.

Health: `curl -s http://localhost:8080/health | jq`

Sample completion:

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"facebook/opt-125m","messages":[{"role":"user","content":"Say hi in one word."}],"max_tokens":16}' | jq
```

## Kubernetes

Build and push (or load into kind) the gateway image tagged `vllm-demo-gateway:latest` as referenced in `k8s/gateway-deployment.yaml`:

```bash
docker build -t vllm-demo-gateway:latest ./gateway
# kind load docker-image vllm-demo-gateway:latest --name <cluster>
```

Apply manifests (includes `ConfigMap` and namespace):

```bash
kubectl apply -f k8s/
```

Edit `k8s/config.yaml` and `k8s/vllm-deployment.yaml` for your model, image digest, GPU count, and node placement before applying.

Port-forward the gateway:

```bash
kubectl -n vllm-demo port-forward svc/gateway 8080:8080
```

## Benchmark

```bash
cd benchmark
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python bench.py --url http://localhost:8080 --concurrency 4 --requests 40
```

Run `bench.py` twice without `--vary` to exercise Redis caching on identical bodies; use `--vary` to force cache misses.

## Notes

- **Secrets**: Redis has no auth in this demo; add a Secret and `requirepass` for real use.
- **vLLM image**: Pin `vllm/vllm-openai` to a specific digest in production.
- **HPA / autoscaling**: Not included; add HPA on gateway CPU or custom metrics if needed.
