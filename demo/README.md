# Geolux static research explainer

This React app is an illustrative companion to the Python quickstart. It uses bundled
static summaries and seeded synthetic geometry to explain the concepts.

It does **not** connect to the FastAPI service, call a model, load raw study embeddings,
verify an agent, or detect compromise. Values labeled “reported” come from the project's
historical study documentation and are not calculated by the browser app.

## Run locally

Prerequisite: Node.js 22.12+.

```bash
npm ci
npm run dev
```

Vite prints the local URL. To validate the same gates used in CI:

```bash
npm run check
```

That command runs Oxlint with warnings denied, a TypeScript production build, and a
high-severity dependency audit.

See `../docs/results-provenance.md` for the evidence boundary around reported results.
