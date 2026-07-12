# Lauki Telecom — FAQ Agent on Amazon Bedrock AgentCore

A small crash-course project that builds a customer-care **FAQ agent** and deploys it to
**Amazon Bedrock AgentCore Runtime**. It uses a Groq-hosted LLM, a local FAISS vector
store for retrieval (RAG), and — in the final example — AgentCore Memory for
cross-session recall.

The project grows across three files:

| File | What it is | Where it runs |
|------|------------|---------------|
| [`00_langgraph_agent.py`](00_langgraph_agent.py) | The FAQ agent (RAG + tools) | **Locally** on your machine |
| [`01_agentcore_runtime.py`](01_agentcore_runtime.py) | Same agent, wrapped for AgentCore | **AWS** Bedrock AgentCore Runtime |
| [`02_agentcore_memory.py`](02_agentcore_memory.py) | Adds short- & long-term memory | **AWS** + AgentCore Memory |

Data: [`lauki_qna.csv`](lauki_qna.csv) — the FAQ knowledge base (`question,answer`).

---

## How it works

```
lauki_qna.csv ─► Documents ─► 500-char chunks ─► FastEmbed vectors ─► FAISS index
                                                                          │
   user prompt ─► Groq LLM (tool-calling agent) ──── search tools ────────┘
                          │
                          └─► final answer
```

* **Retrieval (RAG):** the FAQ is embedded once at startup into a FAISS index. Three
  tools (`search_faq`, `search_detailed_faq`, `reformulate_query`) let the agent search it.
* **LLM:** `openai/gpt-oss-20b` served by **Groq** (needs `GROQ_API_KEY`).
* **Embeddings:** **FastEmbed** (ONNX runtime) — chosen because this machine is an
  Intel Mac where PyTorch/`sentence-transformers` won't install (see [Troubleshooting](#troubleshooting)).
* **AgentCore:** `BedrockAgentCoreApp` + `@app.entrypoint` turn the script into a
  container the AgentCore Runtime can host.

---

## Architecture

> 📊 An interactive, styled version of these diagrams is in
> **[`architecture.html`](architecture.html)** — open it in a browser
> (`open architecture.html`).

### System (deploy + run)

```
┌──────────── YOUR MACHINE · Intel Mac (Python 3.12 · uv) ────────────┐
│  00_langgraph_agent.py ──► run locally (uv run)                     │
│  01 / 02 .py    +    .env (GROQ_API_KEY)    +    agentcore CLI      │
└──────────────┬──────────────────────────────────────────────────────┘
               │   agentcore configure  →  launch --env GROQ_API_KEY=…
               ▼
┌───────────────────────────── AWS CLOUD ─────────────────────────────┐
│                                                                      │
│   CodeBuild ──build──► ECR ──image──► Bedrock AgentCore Runtime      │
│   (arm64)                                    │                       │
│                                              ▼  @app.entrypoint      │
│                   ┌──────────── Agent (LangGraph) ───────────┐       │
│    invoke ─────►  │   Groq gpt-oss-20b   ◄──►   FAQ tools     │       │
│    (prompt)       │          │                     │         │       │
│    answer ◄───────┤          └──► FAISS (FastEmbed vectors)  │       │
│                   │   AgentCore Memory   (example 02 only)   │       │
│                   └──────────────────────────────────────────┘       │
│                                                                      │
│   IAM role  ·  S3 source upload  ·  CloudWatch logs & observability  │
└──────────────────────────────────────────────────────────────────────┘
```

### Deployment flow

```
configure ─► launch ─► CodeBuild ─► ECR ─► AgentCore Runtime ─► invoke
 (writes    (upload +   (build       (push   (host the           (send a
  Dockerfile) inject key) arm64 image) image)  container)          prompt)
```

### Request flow (one `invoke`)

```
prompt ─► Runtime ─► @app.entrypoint ─► Agent (LangGraph loop)
                                             │
                     ┌───────────────────────┼───────────────────────┐
                     ▼                        ▼                       ▼
                Groq LLM                FAQ tools → FAISS        Memory (02)
             (gpt-oss-20b)            (semantic search)     (checkpointer+store)
                     │                        │                       │
                     └──────────► final answer ◄──────────────────────┘
                                        │
                                  CloudWatch logs
```

---

## Tech stack

### Language & tooling
| Tool | Version | Role |
|------|---------|------|
| Python | 3.12.4 | Runtime language (pinned for Intel-Mac wheel support) |
| uv | latest | Dependency & virtual-environment manager |

### Model & agent framework
| Component | Version | Role |
|-----------|---------|------|
| **Model** — `openai/gpt-oss-20b` | — | The reasoning LLM (OpenAI open-weight, ~20B params) |
| **Groq** | `groq` 0.37.1 | LLM inference provider (fast hosted serving) |
| **LangChain** | 1.3.11 (`langchain-core` 1.4.8) | Agent framework — `create_agent`, tools, middleware |
| **LangGraph** | 1.2.8 | Graph engine that runs the agent's reason→act loop |
| langchain-groq | 1.1.3 | Groq ↔ LangChain adapter (`ChatGroq`, `init_chat_model`) |

### Retrieval / RAG
| Component | Version | Role |
|-----------|---------|------|
| **Embedding model** — `sentence-transformers/all-MiniLM-L6-v2` | 384-dim | Converts text into vectors |
| **FastEmbed** | 0.8.0 | Runs that embedding model via ONNX (no PyTorch) |
| onnxruntime | 1.23.2 | Inference engine behind FastEmbed |
| **FAISS** | `faiss-cpu` 1.14.3 | In-memory vector similarity search |
| langchain-text-splitters | 1.1.2 | Chunks documents before embedding |

### AWS — Amazon Bedrock AgentCore
| Component | Version | Role |
|-----------|---------|------|
| **Bedrock AgentCore Runtime** | — | Hosts the agent as a managed container |
| **Bedrock AgentCore Memory** | — | Short-/long-term memory backend (example `02`) |
| bedrock-agentcore | 1.17.0 | Runtime SDK (`BedrockAgentCoreApp`, `@app.entrypoint`) |
| bedrock-agentcore-starter-toolkit | 0.3.10 | The `agentcore` CLI (`configure` / `launch` / `invoke`) |
| langgraph-checkpoint-aws | 1.2.0 | AgentCore Memory saver + store for LangGraph |
| langchain-aws | 1.6.2 | LangChain ↔ AWS/Bedrock integrations |
| boto3 | 1.43.42 | AWS SDK for Python |
| Supporting AWS services | — | ECR (image registry), CodeBuild (cloud image build), IAM (execution roles), S3 (source upload), CloudWatch (logs & GenAI observability) |

### Config & observability
| Component | Version | Role |
|-----------|---------|------|
| python-dotenv | 1.2.2 | Loads `.env` when running locally |
| OpenTelemetry (`aws-opentelemetry-distro`) | 0.12.2 (in the container) | Auto-instruments the runtime — the container `CMD` runs `opentelemetry-instrument`; traces flow to CloudWatch GenAI observability |

### How the agent is composed
- **Agent type:** a **tool-calling (ReAct-style) agent** built with LangChain's
  `create_agent`, executed on LangGraph.
- **Tools:** `search_faq`, `search_detailed_faq`, `reformulate_query` — all backed by
  the FAISS index.
- **Memory (`02` only):** a custom `MemoryMiddleware` plus an AgentCore **checkpointer**
  (short-term conversation state) and **store** (long-term recall), scoped by
  `actor_id` + `thread_id`.

---

## Prerequisites

* **macOS** (this repo is pinned for an **Intel / x86_64** Mac — see notes below)
* **[uv](https://docs.astral.sh/uv/)** — Python package/venv manager (`brew install uv`)
* **Python 3.12** — already on this Mac; the project is pinned to it (`.python-version`)
* **AWS account + credentials** with permission for Bedrock AgentCore, ECR, CodeBuild, IAM
* **[Groq API key](https://console.groq.com/keys)** for the LLM
* Docker is **not** required — AgentCore builds the image in the cloud (CodeBuild)

---

## Part A — Run locally (no AWS)

### 1. Install uv

```bash
brew install uv
```

### 2. Create `.env`

Put your keys in a `.env` file in the project root (it is git-ignored):

```dotenv
GROQ_API_KEY="gsk_your_key_here"
HF_TOKEN=                                    # optional; not needed for the all-MiniLM model
AGENTCORE_MEMORY_ID="your-memory-id-here"    # only for example 02 (your AgentCore Memory id)
```

### 3. Install dependencies

```bash
uv sync
```

This creates `.venv` (Python 3.12) and installs everything from
[`pyproject.toml`](pyproject.toml) / `uv.lock`.

### 4. Run the local agent

```bash
# option A: activate the venv once, then run normally
source .venv/bin/activate
python 00_langgraph_agent.py

# option B: no activation needed
uv run 00_langgraph_agent.py
```

You should see the agent answer the sample question ("Explain roaming activation.").

> **Why the odd Python pins?** This is an Intel Mac. Modern PyTorch and onnxruntime no
> longer publish x86_64-macOS wheels, and the versions that do support Python 3.14 have
> no Intel-Mac build. So the project uses **Python 3.12 + FastEmbed** (no torch) and a
> `[tool.uv] required-environments` marker so `uv` resolves Intel-Mac-compatible wheels.

---

## Part B — Deploy to Bedrock AgentCore (`01_agentcore_runtime.py`)

The `agentcore` CLI ships with the `bedrock-agentcore-starter-toolkit` dependency, so it
lives inside `.venv`. Activate the venv (or prefix commands with `uv run`):

```bash
source .venv/bin/activate
```

### 0. Configure AWS credentials

```bash
aws configure                 # or: aws configure sso / set AWS_PROFILE
aws sts get-caller-identity   # sanity check: confirms who you are
export AWS_REGION=us-east-1    # region to deploy the runtime into
```

### 1. `agentcore configure` — set up the agent

```bash
agentcore configure -e 01_agentcore_runtime.py
```

You'll be prompted for an **agent name** and a few options. Notes:

* Agent name rule: **letters, numbers, underscores only** — no hyphens, no spaces.
  Example: `agentcore_lang_runtime`.
* ⚠️ **Type the name — don't paste it.** A pasted trailing newline corrupts the config
  (see [Troubleshooting](#troubleshooting)).
* This writes [`.bedrock_agentcore.yaml`](.bedrock_agentcore.yaml) and generates a
  `Dockerfile` under `.bedrock_agentcore/<agent_name>/`.

### 2. `agentcore launch` — build & deploy

The deployed container does **not** read your local `.env`, so pass the Groq key as a
runtime environment variable:

```bash
# load the key from .env into your shell, then deploy
set -a && source .env && set +a
agentcore launch --env GROQ_API_KEY="$GROQ_API_KEY" --auto-update-on-conflict
```

What this does: uploads the source, builds an ARM64 image with **CodeBuild**, pushes it
to **ECR**, and creates/updates the **AgentCore Runtime**.

Useful flags:

| Flag | Meaning |
|------|---------|
| `--env KEY=VALUE` / `-env` | Set a runtime environment variable (repeatable) |
| `--auto-update-on-conflict` / `-auc` | Update an existing runtime instead of erroring |
| `--local` / `-l` | Run the runtime locally for development |
| `--local-build` / `-lb` | Build locally, deploy to cloud |
| `--force-rebuild-deps` / `-frd` | Force a clean dependency rebuild |

### 3. `agentcore invoke` — call the agent

Use **valid JSON** (double quotes):

```bash
agentcore invoke '{"prompt": "Tell me about roaming activation"}'
```

### 4. `agentcore status` & logs

```bash
agentcore status     # config + runtime details, endpoint, ARN

# Live runtime logs (replace <runtime-id> with the id from the invoke/status output):
aws logs tail /aws/bedrock-agentcore/runtimes/<runtime-id>-DEFAULT \
  --log-stream-name-prefix "$(date +%Y/%m/%d)/[runtime-logs]" --follow

# If a build (not the runtime) failed, inspect CodeBuild:
aws codebuild list-builds --region "$AWS_REGION" --sort-order DESCENDING --max-items 1
aws codebuild batch-get-builds --region "$AWS_REGION" --ids <build-id>
```

### Re-deploying after code changes

Just edit the `.py` file and run `agentcore launch ... --auto-update-on-conflict` again.
It rebuilds the image and updates the runtime in place.

---

## Part C — Memory example (`02_agentcore_memory.py`)

This version remembers conversations. It needs an **AgentCore Memory** resource.

### 1. Create (or find) a Memory resource

```bash
agentcore memory --help          # list the memory sub-commands
# create a memory resource, then copy its id
```

### 2. Put the id in `.env`

`02_agentcore_memory.py` reads the id from the environment (so it stays out of
git). Add it to your `.env`:

```dotenv
AGENTCORE_MEMORY_ID="your-memory-id-here"   # the id from step 1
```

The region is set in the script (`REGION = "ap-southeast-2"`) — change it there
if your Memory resource lives elsewhere.

### 3. Configure, launch, invoke

```bash
agentcore configure -e 02_agentcore_memory.py
set -a && source .env && set +a
agentcore launch \
  --env GROQ_API_KEY="$GROQ_API_KEY" \
  --env AGENTCORE_MEMORY_ID="$AGENTCORE_MEMORY_ID" \
  --auto-update-on-conflict

# pass actor_id (the user) and thread_id (the session) to scope memory:
agentcore invoke '{"prompt": "My name is Mohan", "actor_id": "user-1", "thread_id": "sess-1"}'
agentcore invoke '{"prompt": "What is my name?",  "actor_id": "user-1", "thread_id": "sess-1"}'
```

* **actor_id** = who is talking (stable per user).
* **thread_id** = which conversation/session it is.

---

## Command cheat sheet

```bash
# --- environment ---
brew install uv
uv sync                                   # install deps into .venv (Python 3.12)
source .venv/bin/activate                 # put agentcore / python on PATH
uv run <file>.py                          # ...or run without activating

# --- local ---
python 00_langgraph_agent.py

# --- deploy ---
agentcore configure -e 01_agentcore_runtime.py
set -a && source .env && set +a
agentcore launch --env GROQ_API_KEY="$GROQ_API_KEY" --auto-update-on-conflict
agentcore invoke '{"prompt": "..."}'
agentcore status

# --- cleanup (deletes the AWS resources) ---
agentcore destroy
```

---

## Troubleshooting

Real issues hit while building this project and how they were fixed:

| Symptom | Cause | Fix |
|---------|-------|-----|
| `zsh: command not found: uv` | uv not installed | `brew install uv` |
| `command not found: agentcore` / `python` | venv not on PATH | `source .venv/bin/activate` or use `uv run` |
| `torch ... doesn't have a wheel for the current platform (macosx_..._x86_64)` | Intel Mac; modern PyTorch dropped x86_64-macOS | Use **FastEmbed** (no torch) + **Python 3.12** |
| `onnxruntime ... no wheel for the current platform` | Newest onnxruntime dropped Intel-Mac; only it supports 3.14 | Pin **Python 3.12** + `[tool.uv] required-environments` so uv backtracks to a compatible onnxruntime |
| `Invalid agent name` | Name had a hyphen/space | Use letters/numbers/underscores: `agentcore_lang_runtime` |
| `Invalid policy JSON: Invalid control character` on launch | A **newline** got pasted into the agent name and poisoned the generated IAM policy | Re-enter the name by **typing** it; remove the stray newline from `.bedrock_agentcore.yaml` and the generated dir |
| CodeBuild: `failed to read dockerfile: open Dockerfile: no such file` | Dockerfile sat in a stale, wrongly-named generated dir | Regenerate config cleanly (or move the Dockerfile to the clean `.bedrock_agentcore/<name>/` dir) |
| Runtime crash: `ModuleNotFoundError: No module named 'langchain_huggingface'` | Code imported the torch-based embeddings not in the image | Switch the import to `FastEmbedEmbeddings` |
| Runtime crash: `GroqError: The api_key client option must be set` | `.env` is excluded from the image, so the container had no key | Pass it at deploy: `agentcore launch --env GROQ_API_KEY=...` |

---

## Project layout

```
.
├── 00_langgraph_agent.py      # local RAG FAQ agent
├── 01_agentcore_runtime.py    # same agent, deployed to AgentCore Runtime
├── 02_agentcore_memory.py     # + short/long-term memory
├── lauki_qna.csv              # FAQ knowledge base (question,answer)
├── pyproject.toml             # deps + Intel-Mac pins (Python 3.12, FastEmbed)
├── .python-version            # pins Python 3.12
├── .env                       # GROQ_API_KEY / HF_TOKEN  (git-ignored)
├── .bedrock_agentcore.yaml    # AgentCore agent config (generated by `configure`)
└── .bedrock_agentcore/        # generated Dockerfile & build context (git-ignored)
```

---

## Security notes

* **Never commit `.env`.** It is listed in `.gitignore` and excluded from the container
  image (`.dockerignore`). If a key is ever exposed, rotate it at
  [console.groq.com/keys](https://console.groq.com/keys).
* Runtime secrets are passed with `agentcore launch --env`; for production prefer AWS
  Secrets Manager / AgentCore Identity over plain env vars.
