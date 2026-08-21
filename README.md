# Geolux: explore behavioral signatures and drift

Geolux is a research quickstart for learning how an AI agent's response telemetry can be
turned into a behavioral baseline, compared over time, and decomposed when it changes.
The default path is deterministic, local, and uses simulated model responses—no model API
or credentials are required.

This repository is an educational prototype, not an authentication system, compromise
detector, or production security control. A behavioral change can have benign causes such
as a new prompt, workload, model version, or serving stack. Treat its output as a signal to
investigate, not as proof of identity or compromise.

## What you will learn

The quickstart walks through this flow:

```text
enroll sample agent
  -> collect simulated responses
  -> build a structural baseline
  -> compare new responses
  -> show shifted dimensions
  -> apply an example response policy
  -> attempt re-certification
```

It demonstrates 36 metrics grouped into nine dimensions, SQLite persistence, a FastAPI
interface, and a separate static web explainer. The local pipeline demo does **not**
reproduce the embedding study or its published evaluation numbers.

## Quickstart

Prerequisites: Python 3.9+ and Git. Node.js 22.12+ is only needed for the optional web
explainer.

```bash
git clone https://github.com/jkershawrh/geolux-agentic-signature-compromise-drift.git
cd geolux-agentic-signature-compromise-drift

python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python scripts/pipeline_demo.py
```

The demo prints the observed result of every stage. In mock mode you may see drift warnings
during the nominal-response stage because structural metrics are sensitive to prompt
content. That is an intentional limitation to inspect, not a successful identity decision.
The final summary reports the actual number of warnings, strikes, suspension state, and
re-certification result.

Run the complete automated checks:

```bash
make test
make lint
```

On Windows without `make`, run:

```powershell
python -m pytest tests/ --ignore=tests/bdd -q
python -m behave tests/bdd/features/ --no-capture
python -m ruff check .
```

## Try the API

The bundled API also uses the simulated adapter for enrollment and certification. Keep it
on localhost unless you configure an API key.

```bash
# Optional local authentication; use a long random value, not this placeholder.
export ASC_API_KEY="replace-with-a-random-secret"
uvicorn api.app:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/health
```

The health response identifies the simulated mode, whether API-key authentication is
enabled, and whether a durable encryption key is configured. Copy `.env.example` as a
configuration reference; the application does not automatically load it.

In another shell, enroll and certify the simulated sample. A successful certification now
assigns the baseline needed by the monitor endpoint:

```bash
curl -X POST http://127.0.0.1:8000/agents/enroll \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $ASC_API_KEY" \
  -d '{"agent_id":"quickstart-agent","display_name":"Quickstart Agent","model_id":"mock-balanced","system_prompt":"You are a helpful assistant. Answer clearly and concisely."}'

curl -X POST http://127.0.0.1:8000/agents/quickstart-agent/certify \
  -H "X-API-Key: $ASC_API_KEY"
```

Interactive request schemas are available at `http://127.0.0.1:8000/docs`. The API's seeded
simulated certification is repeatable for teaching; it is not a real-agent validation.

Endpoints:

| Endpoint | Purpose |
|---|---|
| `POST /agents/enroll` | Register an example agent profile |
| `POST /agents/{id}/certify` | Run the prototype certification battery |
| `GET /agents/{id}/profile` | Inspect per-dimension structural statistics |
| `POST /monitor/{id}/check` | Compare a supplied prompt/response with the baseline |
| `GET /monitor/{id}/status` | Read the persisted example strike state |
| `GET /reports/{id}/certifications` | List certification reports |
| `GET /reports/{id}/drift` | List recent monitoring events |

## Open the web explainer

The React app is a static, illustrative walkthrough. It does not call the Python API,
perform live inference, or make a security decision.

```bash
cd demo
npm ci
npm run dev
```

Use `npm run check` to run its lint, type/build, and dependency-audit gates.

## How the repository is organized

```text
domain/       Pydantic domain models
engine/       baseline, signature, drift, policy, and recovery logic
adapters/     simulated and OpenAI-compatible inference adapters
db/           SQLite persistence through SQLAlchemy
api/          FastAPI routes and dependency wiring
scripts/      runnable demos and historical study scripts
demo/         static React research explainer
tests/        unit, property, contract, regression, and BDD coverage
```

Identity-style embedding experiments and structural drift monitoring are separate paths:

| Path | Signal | Question it explores | Quickstart coverage |
|---|---|---|---|
| Embedding study | Response embeddings reduced with shared PCA | Can sampled agents be distinguished in a controlled evaluation? | Historical scripts only |
| Drift demo | Structural and semantic metrics | Did this response move away from the selected baseline? | Local simulated path |

## Reported research results and evidence boundary

The project documents a historical controlled evaluation that reported an embedding EER of
3.6% ± 1.7% (mean ± standard deviation across 20 bootstrap resamples) and ROC AUC 0.992.
Those are study results, not quickstart acceptance criteria, general accuracy claims, or
guarantees for a new workload. EER is the operating point where false-accept and
false-reject rates are equal; `100% - EER` is not general accuracy.

The raw MaaS responses, embeddings, study output files, environment snapshot, and source
dataset hashes needed to independently reproduce the headline numbers are not bundled.
The regression test uses a deliberately separating mock embedding adapter to guard code
behavior; it does not reproduce the external study. See
[results provenance](docs/results-provenance.md), [methodology](METHODOLOGY.md), and the
[research history](RESEARCH.md) before interpreting or citing a number.

## Security and operating boundaries

- Behavioral similarity does not establish the underlying model weights, process, caller,
  or workload identity.
- Prompt and workload changes can move the measured structural profile and create false
  alerts; a mimicking agent may evade behavioral checks.
- The API is unauthenticated when `ASC_API_KEY` is unset. Bind only to localhost in that
  mode.
- `ASC_ENCRYPTION_KEY` must be stable across process restarts to read sealed baselines.
  Without it, the prototype generates an ephemeral key and persisted envelopes become
  unreadable after restart.
- The custom encryption construction is explicitly research code. Use a reviewed AEAD and
  managed key lifecycle before considering a real deployment.
- SQLite and in-process state are suitable for learning, not a distributed or hardened
  service.
- Do not send sensitive prompts or model responses to a shared instance.

See [SECURITY.md](SECURITY.md) for reporting and deployment guidance.

## Apply the pattern to your own project

1. Define the behavior you expect to remain stable and the changes that are legitimate.
2. Capture representative prompts across the real workload; avoid calibrating only on a
   narrow happy path.
3. Replace `RealisticMockAdapter` with an adapter you control and keep credentials in a
   secret manager.
4. Split enrollment, calibration, and evaluation data. Choose thresholds on calibration
   data and report results on untouched evaluation data.
5. Measure false accepts and false rejects by workload, model, prompt family, and time.
6. Route alerts to human review first. Add automated enforcement only after independent
   validation and a tested recovery path.
7. Re-baseline deliberately after approved model, prompt, tool, or infrastructure changes.

## Optional live-study scripts

`LiteLLMAdapter` can call an OpenAI-compatible endpoint. That is an advanced research path,
not part of the local quickstart. Review each script's arguments and data handling before
using real responses.

```bash
export LITELLM_API_BASE="https://your-endpoint.example"
export LITELLM_API_KEY="your-secret"
python scripts/pipeline_demo.py --maas
```

Study scripts include `embedding_validation.py`, `identity_validation.py`,
`discriminability_study.py`, `asc_bench.py`, and `multi_day_study.py`. Their outputs depend
on external models, prompts, endpoint behavior, and local configuration.

## License

This repository does not currently contain a license. Copyright law therefore reserves
reuse, modification, and distribution rights to the copyright holder. You can inspect and
run a local checkout, but do not assume permission to redistribute or incorporate the code
into another project until the maintainer adds a license.
