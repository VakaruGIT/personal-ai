# personal-ai

A self-hosted chat app that answers from your own notes and PDFs. Everything runs on your own hardware with [Ollama](https://ollama.com): no cloud APIs, no accounts, no telemetry.

![personal-ai: a chat answer with numbered sources from the library](docs/screenshot.jpg)

> [!WARNING]
> **There is no login.** Anyone who can reach the web UI can read your library and chats. Run it on your own computer, your home network or a private network such as [Tailscale](https://tailscale.com). **Never expose it to the internet**: no port forwarding, no public reverse proxy, no `0.0.0.0` on a VPS.

## What it does

- **Chat with your library.** Upload Markdown and PDF files into collections. Every answer lists the passages it used, with numbered sources.
- **Hybrid search.** Meaning-based search (embeddings in Qdrant) plus keyword search (BM25), merged into one ranking. Names, codes and exact terms are found even when embeddings miss them.
- **Skills.** Reusable instructions written in Markdown. Type `/name` in the chat to turn one on, `/off` to clear them. A skill can also set the model, temperature, thinking mode and which collections to search.
- **Chat controls.** Stop a reply, regenerate it, edit your question and resend. Each chat has its own model and settings.
- **Chat search and export.** Search across all chats. Export any chat as Markdown.
- **Embedding progress.** A live progress bar while files are indexed.
- **Your models, your rules.** You choose the chat models, the embedding model, the system prompt and the skills. Nothing is set or downloaded for you: until you pick a default, new chats use the first chat model you installed.

## How it works

```mermaid
flowchart LR
    you(["You<br/>(browser)"]) --> app["personal-ai<br/>web app"]
    app -->|stores files and chats| db[("SQLite<br/>+ your files")]
    app -->|"1. find relevant passages"| qdrant[("Qdrant<br/>vector search")]
    app -->|"embed text"| embed["Ollama<br/>embedding model"]
    app -->|"2. question + passages"| llm["Ollama<br/>chat model"]
```

1. You upload a file. The app cuts it into small passages, turns each passage into a vector with the embedding model, and stores it in Qdrant.
2. You ask a question. The app finds the best-matching passages and sends them to the chat model together with your question.
3. The chat model answers from those passages, and the app shows which ones it used.

Everything in the diagram runs in Docker. The chat model can run on the same machine or on a stronger one in your network.

## Choose your setup

| | Setup | Good for |
| --- | --- | --- |
| **1** | **One computer**: everything on your PC or laptop | Trying it out, a single machine with a GPU |
| **2** | **Home lab**: everything on a home server | An always-on server with enough RAM or a GPU |
| **3** | **Hybrid**: library on a small home server (e.g. a Raspberry Pi), chat model on your PC | Library always online, heavy model on the PC only when needed |

```mermaid
flowchart TB
    subgraph one ["1 · One computer"]
        direction LR
        pc1["Your PC or laptop<br/>app + library + AI"]
    end
    subgraph two ["2 · Home lab"]
        direction LR
        dev2["Phone or laptop"] -->|browser| srv2["Home server<br/>app + library + AI"]
    end
    subgraph three ["3 · Hybrid"]
        direction LR
        dev3["Phone or laptop"] -->|browser| srv3["Home server or Pi<br/>app + library"]
        srv3 <-->|"home network<br/>or Tailscale"| gpu3["PC with GPU<br/>AI model"]
    end
    one ~~~ two ~~~ three
```

**What you need**

- Docker with the Compose plugin.
- An embedding model and at least one chat model from the [Ollama library](https://ollama.com/library), sized for your hardware. For example `nomic-embed-text` for embeddings, and a 4B–8B chat model for 8–16 GB of RAM.
- Setup 3 only: a second machine running [Ollama](https://ollama.com/download), on the same home network or Tailscale.

### Setup 1 and 2: everything on one machine

Run these steps on your PC (setup 1) or on your home server (setup 2).

**Step 1. Get the code.**

```bash
git clone https://github.com/VakaruGIT/personal-ai.git
cd personal-ai
cp .env.example .env
```

**Step 2. Start Ollama and pull your models.** Replace the names with the models you want.

```bash
docker compose up -d ollama
docker compose exec ollama ollama pull nomic-embed-text   # embedding model
docker compose exec ollama ollama pull qwen3:8b           # chat model
```

**Step 3. Put the embedding model in `.env`.** `EMBED_DIM` is the model's vector size (768 for `nomic-embed-text`, 1024 for `mxbai-embed-large` or `bge-m3`).

```ini
EMBED_MODEL=nomic-embed-text
EMBED_DIM=768
```

**Step 4. Start the app.**

```bash
docker compose up -d --build
```

Open http://127.0.0.1:8085. Pick your chat model in the model menu of a chat, or set a default on the Settings page.

**Opening it from other devices (setup 2).** The app only listens on the machine itself (`127.0.0.1`) by default. To reach it from your phone or laptop, set `BIND_IP` in `.env` to the server's home-network or Tailscale IP, then run `docker compose up -d`. If you open it by a name instead of the IP (for example a Tailscale MagicDNS name), add that name to `ALLOWED_HOSTS`. Other names are refused, which protects the app from malicious web pages.

**Using a GPU (NVIDIA).** Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), then add this to the `ollama` service in `docker-compose.yml`:

```yaml
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

### Setup 3: hybrid (home server + PC)

The home server keeps your library and creates embeddings. It runs on a Raspberry Pi 5 with 4 GB+ RAM. Your PC only runs the chat model, and the library stays usable while the PC is off.

**Step 1. On the PC: install Ollama and open it to your network.** The commands below are for Linux. On macOS and Windows, set `OLLAMA_HOST` as described in the [Ollama FAQ](https://docs.ollama.com/faq#how-can-i-expose-ollama-on-my-network).

```bash
ollama pull qwen3:8b            # or any chat model you like
sudo systemctl edit ollama      # add the two lines below, then save
```

```ini
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
```

```bash
sudo systemctl restart ollama
```

> [!IMPORTANT]
> Ollama has no login either. Allow port 11434 only from the home server or only on Tailscale, for example `sudo ufw allow in on tailscale0 to any port 11434`.

**Step 2. On the home server: get the code and pull the embedding model.**

```bash
git clone https://github.com/VakaruGIT/personal-ai.git
cd personal-ai
cp .env.example .env
docker compose up -d ollama
docker compose exec ollama ollama pull nomic-embed-text
```

**Step 3. On the home server: fill in `.env`.**

```ini
BIND_IP=192.168.1.20                       # the server's home-network or Tailscale IP
EMBED_MODEL=nomic-embed-text
EMBED_DIM=768
CHAT_OLLAMA_URL=http://192.168.1.10:11434  # the PC
```

**Step 4. On the home server: start the app.**

```bash
docker compose up -d --build
```

Open `http://<BIND_IP>:8085` from any device in your network. The chat shows "Model offline" while the PC is asleep, and the library keeps working.

**Faster indexing (optional).** The PC usually embeds files much faster than the server. Pull the embedding model there too (`ollama pull nomic-embed-text`), then set "Embed files on" in Settings to the chat machine, or to "Chat machine when reachable, else this server". Search keeps using the server, so the library still works while the PC is off.

**Updating from your PC (optional).** `deploy.sh` copies the code to the server with rsync and rebuilds it there. Put `DEPLOY_HOST=<ssh host of the server>` in the PC's `.env`. The server keeps its own `.env` and `data/`, which are never overwritten.

## Updating and your data

Update to the latest version with `git pull && docker compose up -d --build`.

Everything you add lives in `data/` next to `docker-compose.yml`: the SQLite database, your original files, the vectors and the Ollama models. Back up that folder to keep your library. It is never committed to git.

## Settings

| Where | What you set |
| --- | --- |
| `.env` | Listen address and port, allowed host names, embedding model (required), chat Ollama address, default chat model. Every option is explained in `.env.example`. |
| Settings page | System prompt, default model, default temperature, context size, search settings and where files are embedded. Once saved, it wins over `CHAT_MODEL` in `.env`. |
| `config.yaml` | Passage size and overlap, embedding batch size, upload size limit. Restart the app after changes. |

Changing `EMBED_MODEL` or `EMBED_DIM` reindexes all files automatically on the next start.

## Skills

Starter skills are in `skills/`. Upload them on the Skills page, or write your own:

```markdown
---
description: Quiz me, never give the answer first
model: qwen3:8b          # optional, otherwise the chat's model
collections: [Biology]   # optional, search only these collections
tags: [exam]             # optional, search only files with these tags
params:
  temperature: 0.3
  think: true
  rag: false             # turn library search off while the skill is on
---
You are a strict tutor...
```

`skills/fabric/` contains eight prompts adapted from [Fabric](https://github.com/danielmiessler/fabric) by Daniel Miessler, under their MIT license (`skills/fabric/LICENSE`).

## Details

- **Files:** `.md` and `.pdf`, up to 50 MB, with name, tags, description and date. Uploading the same content twice is rejected.
- **Passages:** Markdown is split by headings (each passage keeps its heading path, like `Notes > Pests`), PDFs by page. Long parts are cut at about 500 tokens with some overlap.
- **Scanned PDFs** without a text layer are marked `no text`. There is no OCR.
- **Collections** are a label on each passage, so moving a file between collections needs no re-embedding.
- **Indexing** runs one file at a time in the background, so a Raspberry Pi stays responsive.

## Roadmap

Planned, in no fixed order. Ideas and pull requests are welcome in the issues.

- [OCR for scanned PDFs](https://github.com/VakaruGIT/personal-ai/issues/1)
- [Web search](https://github.com/VakaruGIT/personal-ai/issues/2)
- [Image input](https://github.com/VakaruGIT/personal-ai/issues/3)
- [Plugins](https://github.com/VakaruGIT/personal-ai/issues/4)
- [Mobile app, as a PWA first](https://github.com/VakaruGIT/personal-ai/issues/5)
- [Optional login](https://github.com/VakaruGIT/personal-ai/issues/6)
- [Run the container as a non-root user](https://github.com/VakaruGIT/personal-ai/issues/7)
- [Memory: facts about the user](https://github.com/VakaruGIT/personal-ai/issues/13)

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The tests use an in-memory Qdrant and fake models, so no services need to run.

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to propose changes.

## License

[MIT](LICENSE). The Fabric prompts in `skills/fabric/` keep their own MIT license.
