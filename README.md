# FIDUCIA

A credit risk calculator that runs entirely on your own machine. A local AI collects your details in plain conversation, then a fixed formula works out the score. The AI never decides the score.

Built during work experience at NatWest Group, July 2026. This is a prototype for learning, not financial advice.

[![FIDUCIA demo: the assistant asks for details, then the results page shows the score and its breakdown](readme_media/demo.gif)](videos/fiducia-demo.mp4?raw=true)

**[Download the full demo](videos/fiducia-demo.mp4?raw=true)** (2 minutes, 2 MB)

## Demo videos

| Video | Length | Shows |
|---|---|---|
| [Full walkthrough](videos/fiducia-demo.mp4?raw=true) | 1:57 | Sign-up, conversation, score, breakdown and CSV export, using a made-up profile |
| [Accessibility](videos/accessibility-demo.mp4?raw=true) | 0:39 | High contrast theme, dyslexia-friendly font, read-aloud |

## Why it is built this way

- **The score is explainable.** Nine weighted categories add up to a score from 0 to 1000. The same inputs always give the same score, and the report shows where every point came from.
- **The AI only collects data.** It turns conversation into structured values, which are checked before they are saved. It never sees the scoring formula.
- **Protected characteristics are not scored.** Gender is stored but never reaches the scoring code. Employment sector is collected but deliberately not scored.
- **Data stays local.** The model runs through Ollama on your machine, with no API keys and no cloud service.

## How it works

```
Browser (HTML, minimal JavaScript)
      |
      v
FastAPI (main.py)
      |-- conversation.py --> Ollama, qwen3:8b (collects and structures answers)
      |-- db.py -----------> SQLite (sessions, conversation log, structured inputs)
      v
scoring.py (pure functions, no AI) --> score, band and breakdown
```

| Category | Weight |
|---|---|
| Affordability (debt-to-income) | 22.32% |
| Employment stability | 17.86% |
| Payment history (self-declared) | 13.39% |
| Savings buffer and trend | 13.39% |
| Housing status | 8.93% |
| Debt composition | 8.93% |
| Credit history length (self-declared) | 8.04% |
| Dependents | 4.46% |
| Recent credit applications (self-declared) | 2.68% |

## Run it

You need Python 3.11 or newer, [Ollama](https://ollama.com), and about 8 GB of free memory.

```bash
git clone --filter=blob:none https://github.com/kavan-vyas/natwest-fiducia.git
cd natwest-fiducia
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3:8b
uvicorn main:app --port 8000
```

Open http://localhost:8000. Ollama must be running. For Windows and troubleshooting, see the [setup guide](requirements.md).

## Limitations

- The weights are my own design. They are not calibrated against real lending data.
- Payment and credit history are self-declared, so they carry less weight.
- The follow-up assistant is a small language model and can get facts wrong.

## Screenshots

![Results screen with score gauge and factor bars](readme_media/Screenshot%202026-07-09%20at%2011.56.37.png)
![Welcome screen](readme_media/Screenshot%202026-07-09%20at%2011.56.26.png)
![Assistant collecting details](readme_media/Screenshot%202026-07-09%20at%2011.56.32.png)
![Accessibility options](readme_media/Screenshot%202026-07-09%20at%2011.56.41.png)
