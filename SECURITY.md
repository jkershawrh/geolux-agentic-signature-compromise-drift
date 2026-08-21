# Security policy

## Status

Geolux is an educational research prototype. No released version is supported for
production security use. Its behavioral scores are supplemental observations and must not
be the sole basis for authentication, access control, suspension, or an incident claim.

## Report a vulnerability

Please use GitHub's private vulnerability reporting or a private security advisory for this
repository when available. Do not include real credentials, private prompts, model
responses, or personal data in a public issue. For non-sensitive correctness problems, open
a regular GitHub issue with a minimal synthetic reproducer.

## Safe local operation

- Bind the API to `127.0.0.1` for the quickstart.
- Set a long random `ASC_API_KEY` before exposing the API to another host.
- Keep `ASC_ENCRYPTION_KEY`, `ASC_PROVENANCE_KEY`, and model-provider credentials out of
  source control and logs.
- Use a stable encryption key if persisted signature envelopes must survive restart. Losing
  or rotating that key without migration makes existing envelopes unreadable.
- Treat SQLite files and study outputs as sensitive if they contain prompts or responses.
- Do not rely on the custom `SimpleEncryptor` for production data. Replace it with a reviewed
  authenticated-encryption library and a managed key lifecycle.
- Add TLS, rate limits, request-size limits at the proxy, centralized audit storage, and a
  production database before any networked evaluation.

## Security boundaries

Behavioral similarity cannot establish which model weights, binary, process, operator, or
caller produced a response. Legitimate prompt, model, and workload changes may alert, while
an adaptive mimic may avoid an alert. Independently authenticate callers and workloads and
require human review of behavioral anomalies.
