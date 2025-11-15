# Voice Ticket Creator — Full Setup

Small Flask service that uses ElevenLabs TTS, OpenAI Whisper/STT, GPT LLM and Plivo webhooks to create support tickets from voice calls.

## Prerequisites (macOS)
- Homebrew
- Python 3.10+ (recommended 3.11)
- git
- (optional) GitHub CLI `gh`
- (optional) ngrok (for local webhook tunneling)
- Docker (optional)

Install tools:
```bash
brew update
brew install python@3.11 git
# optional
brew install gh
# download ngrok from https://ngrok.com/download (or use homebrew for a tunnel client)
```

## Files added
- `.env.example` (already present) — copy to `.env` and fill secrets
- `.gitignore` — prevents committing secrets & logs
- `requirements.txt` — Python deps
- `Dockerfile` and `docker-compose.yml` — optional container setup

## Install (local venv)
From project root:
```bash
cd /Users/intern-darshan/Documents/assignment-2
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
# Edit .env and fill real keys
```

Required environment variables (in `.env`):
- OPENAI_API_KEY
- ELEVENLABS_API_KEY
- PLIVO_AUTH_ID
- PLIVO_AUTH_TOKEN
- NGROK_URL (your ngrok public URL)
- ZENDESK_SUBDOMAIN (optional)
- ZENDESK_EMAIL (optional)
- ZENDESK_API_TOKEN (optional)

## Run locally
```bash
source .venv/bin/activate
python app.py
# app listens on 0.0.0.0:8000
```

## Expose via ngrok (for Plivo webhooks)
```bash
ngrok http 8000
# copy public URL and set NGROK_URL in .env or in Plivo webhook settings
```

## Push to GitHub
Option A (with gh):
```bash
git init
git add .
git commit -m "Initial commit: Voice Ticket Creator"
gh auth login
gh repo create YOUR_GITHUB_USERNAME/assignment-2 --public --source=. --remote=origin --push
```
Option B (without gh):
```bash
git init
git add .
git commit -m "Initial commit: Voice Ticket Creator"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/assignment-2.git
git push -u origin main
```
If using HTTPS, create a Personal Access Token and use it when prompted.

## Docker (optional)
Build and run:
```bash
docker build -t voice-ticket-creator .
docker run --env-file .env -p 8000:8000 --rm voice-ticket-creator
```

## Health & test endpoints
- GET /health
- GET /test-audio
- Plivo webhooks: /plivo/answer, /plivo/transcribe, /plivo/hangup

## Notes
- Do not commit `.env`
- Check logs in `logs/app.log`
- app.py contains placeholder TODOs — inspect and implement missing branches before production use

Requirements.txt :
Flask>=2.1
python-dotenv>=1.0
requests>=2.28
openai>=1.0
plivo>=4.0
elevenlabs>=0.1
pipecat>=0.1
