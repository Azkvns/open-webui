# Local model service for macOS

Open WebUI stays on the home Linux server. The Mac runs a small authenticated gateway on port 1235, either in Docker or as a native service. The WebUI backend connects to the Mac over the LAN as an OpenAI-compatible provider; phones and browsers connect only to WebUI. **llmster always runs natively on macOS** to retain access to Metal. Models load on the first generation, not on model-list refreshes.

llmster is LM Studio's standalone runtime, without the desktop app. It can serve the existing GGUF models and MLX models supported by its installed engines. No format conversion is performed by this service.

## Docker gateway + native llmster

Run the Docker container on the Mac, alongside the native llmster process. Docker contains only the Python gateway, its configuration and its ownership/session state. It contains neither model files nor the inference engine, and needs no GPU passthrough or Docker socket.

Requirements: Docker Desktop on the Mac, Python 3.11+ for the setup scripts, and standalone llmster installed using the [official instructions](https://lmstudio.ai/docs/developer/core/headless). Download/import the models first. From this checkout on the Mac:

```sh
python3 extras/mac-model-agent/install.py --runtime-only --bind 0.0.0.0
cd extras/mac-model-agent
python3 configure-docker.py
docker compose up -d --build
```

The first command installs **only llmster startup** as a native user LaunchAgent. It does not install a native gateway or a Python environment on the Mac. It starts `lms daemon up` followed by the native HTTP server, and repeats this at login. Binding to `0.0.0.0` makes the native API reachable through Docker Desktop's `host.docker.internal`; enable LM Studio API authentication and put that separate token in `docker-config/config.json` as `runtime_token` when using a LAN bind. If llmster already starts and serves automatically, skip the first command.

The setup script creates a private `docker-config/config.json`, a writable `docker-state` directory, and a `.env` containing only the local UID/GID so the non-root container can access its bind mounts. Copy `token` from that JSON to the API key of WebUI's server-managed connection at `http://YOUR_MAC_LAN_IP:1235/v1`. The files are ignored by Git and excluded from the Docker build context. Re-running setup preserves the gateway token and existing runtime token.

The container uses `runtime_url=http://host.docker.internal:1234` and `start_runtime=false`. It loads, reloads and unloads models using llmster's native API, preserving Metal/MLX execution on the Mac. **The container cannot start a stopped macOS process**: the lightweight native llmster server remains available, while model weights are loaded only when needed. If the Mac or llmster is unavailable, the gateway returns 503 and retries access on the next request.

If the native HTTP server listens on another port, pass `--runtime-url http://host.docker.internal:PORT` to the setup script. After editing configuration, restart with `docker compose restart`. Do not run both the native gateway and the container on the same port. Enable Docker Desktop startup at login if the container should recover automatically after a Mac reboot.

Useful commands:

```sh
docker compose logs -f
docker compose down
docker compose up -d --build
```

`docker compose down` preserves the bind-mounted settings and ownership state. To remove the optional native llmster startup entry, use `python3 extras/mac-model-agent/install.py --runtime-only --uninstall` from the repository root. This removes its LaunchAgent but does not force-stop the shared llmster runtime.

## Native gateway alternative

Requirements: macOS, Python 3.11 or newer, and the standalone `lms`/llmster installation. Install llmster using the [official instructions](https://lmstudio.ai/docs/developer/core/headless). Download or import the models using LM Studio or `lms` first; this service does not download arbitrary models from browser requests.

From this repository on the Mac:

```sh
python3 extras/mac-model-agent/install.py --bind YOUR_MAC_LAN_IP
```

Replace `YOUR_MAC_LAN_IP` with the actual address of the Mac. Use the same address in WebUI. For WebUI running on that same Mac, omit `--bind` and use `127.0.0.1`. The installer creates a private virtual environment and a user LaunchAgent, which starts at login. It does not require root. Use `--lms /absolute/path/to/lms` for a nonstandard installation.

The installer prints the configuration file location. Copy its `token` value into a **server-managed OpenAI connection** in Open WebUI:

- URL: `http://YOUR_MAC_LAN_IP:1235/v1`
- API key: the generated agent token
- API type: Chat Completions
- Discover models automatically; leave manual model IDs empty

In both modes, the agent token stays in WebUI's backend connection configuration. Browsers communicate with WebUI, not directly with the Mac service. Do not select a browser/direct connection. For non-admin users, register/share the model through the existing model access controls.

Use a dedicated llmster runtime for this workflow. Stop the desktop app's server if it already occupies port 1234. In native-gateway mode the upstream server is started on `127.0.0.1` only. If the LM Studio server requires authentication, put its separate token in `runtime_token` in the gateway configuration.

Refresh the WebUI model list after adding the connection. In a chat, open Model controls → Advanced Params. Local models show a Mac panel with generation controls and a Model loading section. The ordinary generation panel also exposes common controls immediately for other providers.

## Memory and activity

Defaults for the M1 / 16 GB setup:

- One resident LLM at a time; no automatic eviction of a model with active sessions.
- Context is not overridden unless explicitly selected. An unset context is omitted from the load request, so llmster selects its own configuration; the final applied value is read back from the runtime. There is no built-in 4096-token default or 8192-token ceiling.
- The context slider uses the model's reported `max_context_length`, allowing values such as 20,000 or 100,000 tokens when the model reports support. If metadata contains no maximum, the UI offers a number input without inventing a slider ceiling. The model maximum is not a memory-fit guarantee: model weights, context/KV cache and other applications share the Mac's memory.
- Visible chat tabs renew independent 90-second leases every 25 seconds. Hidden tabs release their lease. A lease does not load a model.
- After no leases and no active generation remain, the model unloads after a 300-second grace period. A vanished tab can add the remaining lease lifetime to this delay.
- Running generations hold their own reference until the response ends or the client disconnects. They do not require a live browser heartbeat.
- The lightweight gateway and llmster HTTP listener remain available; the weights and model context are unloaded. The service never shuts down the global LM Studio daemon used by other applications.

Change `idle_seconds`, `lease_seconds`, or `runtime_port` in the private configuration and restart the agent. `context_limit` is an optional administrator policy and defaults to `null` (no additional cap). A configured policy is used as the context on load if no explicit context was chosen. For configurations generated by the earlier installer, remove `context_limit: 8192` or set it to `null` to remove that old policy. An explicitly saved per-model context remains in effect until reset in Model loading.

```sh
launchctl kickstart -k gui/$(id -u)/local.openwebui.model-agent
```

The frontend heartbeat interval is fixed at 25 seconds; keep `lease_seconds` above it. Changing load settings is admin-only and shared across sessions. Apply saves them for the next load; if the model is already loaded, Apply reloads it. Apply is rejected while a generation is active. The service only unloads instances it created, with an ownership record persisted across agent restarts. An externally loaded model must be unloaded in its original application first.

## Settings and reported values

The adapter explicitly declares the controls it supports. It does not infer a universal schema from `/v1/models`. Sampling ranges are adapter/UI policies. Context bounds use reported model metadata and an optional administrator-configured ceiling; the service applies no additional context cap by default.

- Generation: temperature, Top P, Top K, response token limit, repetition, presence and frequency penalties.
- GGUF loading: context, evaluation batch, Flash Attention, GPU KV cache.
- MLX loading: context. GGUF-only flags are not sent to the MLX engine.
- Exact seed, stop strings and logit bias remain available through Advanced Params.

Disabled overrides are omitted, so runtime defaults continue to apply. A dash means no value was reported; the UI does not pretend the suggested slider initial value is a known default. Load values come from the runtime's actual instance configuration. “Last request” shows the most recently forwarded explicit sampling settings, not hidden runtime defaults or a promise of reproducibility. Unsupported engine controls are not advertised. GPU layer allocation, KV quantization, Min P and reasoning presets are not exposed by this first REST adapter; a future SDK adapter can add them with verified engine support.

Configuration/ownership state is stored in `~/Library/Application Support/OpenWebUIModelAgent/state.json`. Agent logs are in its `logs` subdirectory. Prompts and API tokens are not logged by this gateway. The Mac must be awake and reachable over the LAN; starting an HTTP service cannot wake a sleeping Mac.

## Remove or update

Re-run the installer from an updated checkout to replace the agent. Existing tokens, desired load settings and ownership state are preserved. The installer does not update llmster or models.

```sh
python3 extras/mac-model-agent/install.py --uninstall
```

Uninstall stops/removes the LaunchAgent and preserves its private configuration. Allow idle unloading before uninstalling if a model is currently resident; uninstall does not stop someone else's runtime.

## Verification

```sh
python3 -m pip install -r extras/mac-model-agent/requirements.txt
python3 -m unittest discover -s extras/mac-model-agent -v
```

Tests use an in-process fake native v1 API and do not download models. Real inference speed, GPU compatibility, memory usage, LaunchAgent startup and Mac sleep/wake require validation on the target Mac. Run one worker only.

API references: [native model list](https://lmstudio.ai/docs/developer/rest/list), [load](https://lmstudio.ai/docs/developer/rest/load), [unload](https://lmstudio.ai/docs/developer/rest/unload), [Chat Completions](https://lmstudio.ai/docs/developer/openai-compat/chat-completions), [server CLI](https://lmstudio.ai/docs/cli/serve/server-start).
