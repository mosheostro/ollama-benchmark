# Diagnostic runs

Real benchmark runs that exposed a problem of the measurement, not of a model.
They are unchanged and are used by the tests. Do not use their latencies to
compare models. `--latest` does not look in this folder.

| File | What it exposed |
|---|---|
| `benchmark_v4_20261228_115905.json` | **Sleep and reconnects.** The computer went to Modern Standby during both qwen3.5:9b Q06 requests, which then ended as timeouts after 3942 s and 11600 s. Every request also took about 2 s longer than Ollama's own total, because it opened a new connection to `localhost`. |
| `benchmark_v4_20261228_182507.json` | **A second Ollama client.** Another program used `rt-nemotron-3.5-bolt-e4b` with a 16384 context on the same server. Ollama evicted qwen3.5:9b after its requests: 6 of its 9 warm requests contain 30-43 s of load time, and 7 of its 10 requests have no placement. |
