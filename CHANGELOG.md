# Changelog

## Unreleased

## 0.3.3 - 2026-12-14

- Classify OpenAI-compatible SSE/JSON stream errors into retryable (`TransientHttp`, `ResourceUnavailable`, `RateLimited`) vs terminal (`FinishError`, `Cancelled`) error codes while attaching sanitized upstream metadata (`upstream_code`, `upstream_type`, `upstream_param`, `request_id`) via boxed `UpstreamErrorDetails` without leaking upstream prose, plus sanitized transport cause logging and `x-request-id` propagation.
- Add dynamic tool lifecycle APIs (`DynamicToolResolver`, `ToolAdvertisementFilter`, `register_hidden`, `upsert`, `upsert_hidden`, `unregister`, `descriptors_with_budget`) while keeping explicit allowlists (`subset`) fail-closed, and add opt-in `RuntimeRecoveryPolicy` (`UnregisteredToolPolicy::FeedbackToModel` and bounded unpublished `InvalidToolCall` recovery).
- Emit incremental `ToolCallDelta` and `StreamContentBoundary` (`ReasoningPart` / `TextMessage`) events across Responses, Chat Completions, `aifluxon-api`, and Python bindings; hydrate empty `response.completed` outputs from finalized `response.output_item.done` items.
- Add typed `OpenAiWireHook`, normalized `TokenUsage` (`ModelTurn::normalized_usage`), and prefix-cache-friendly `ephemeral_instructions` / Responses developer-role promotion; fix Python `RUN_BUDGET_EXCEEDED` error kind classification.

## 0.3.2 - 2026-12-05

- Replace per-run Python event polling threads with a Tokio-native batched push pump and direct PyO3 dict serialization, eliminating ThreadPoolExecutor exhaustion deadlocks under concurrent approval-paused runs and speeding up Python SSE streaming.
- Add zero-copy SSE event callback parsing (`push_with`) with full EventSource newline boundaries and a zero-`serde_json::Value` borrowed Serde fast path for Chat Completions and Responses streaming deltas.
- Precompile Arc-shared JSON Schema tool validators, optimize context prefix hashing/pruning and `JsonFileSessionStore` incremental indexing, and switch `RunTable` and `OperationStore` to fine-grained per-run/indexed locking with deadline wakeups.
- Harden concurrency, security, and protocol boundaries: cancel sibling approval waits on parallel tool failure, bound `ToolCallAssembler` slots and `InMemoryRunCheckpointStore` retention, validate `SkillId` on deserialization, bound Argon2 parameters with key zeroization in `EncryptedFileSecretStore`, coalesce concurrent Codex OAuth refreshes, and redact Bearer credentials.

## 0.3.1 - 2026-11-16

- Add structured ProviderError failures with machine-readable codes, HTTP status, and retry delays.
- Use per-run event notifications and bounded terminal-run retention to limit runtime memory growth.
- Give provider instances their own HTTP clients with configurable proxy and timeout settings.
- Make asynchronous ToolLedger claims atomic to prevent duplicate tool execution.

## 0.3.0 - 2026-10-26

- Complete Python run options with finite/unlimited budgets, tool allowlists, provider features, session keys and explicit capability grants.
- Add canonical message/tool-call replay, complete session history, provider capabilities, public tool registration and Rust-backed DeepSeek search/fetch tools.
- Expand Python tool schemas and structured multimodal results; execute async tools on the caller's event loop.
- Fix result-only and abandoned event-consumer hangs, reject premature stream closure, release native stream handles and complete native type declarations.
- Enforce Rust facade tool allowlists in execution as well as provider advertisement.
- Honor the custom provider's cumulative-stream override through Python and the Rust JSON factory.

## 0.2.1

- Recognize current `deepseek-flash` vision and Responses support while retaining legacy vision model compatibility.
- Preserve the requested Responses protocol for Python image-returning tools and current Flash thinking controls.
- Verify URL, bytes, local-file, and provider-file-ID image tool results, including single-image results and replay-safe execution.
- Document the Python image protocol and add a host-authorized `view_image` example.
- Validate complete provider streams and tool arguments, with bounded recovery before visible output or hosted side effects.
- Tool argument schema failures now return retryable structured tool results with JSON Pointer paths instead of failing the entire run.

## 0.2.0

- Added ordered multimodal Python prompts with public URL, provider file ID, bytes, data URL, and local-file image sources.
- Added replay-safe Python tool image results for OpenAI-compatible Responses providers, including DeepSeek Vision.
- Added Python protocol regression coverage for Custom provider tool-call IDs in Chat Completions and Responses modes.

### Added

- Linux x86_64 and Linux aarch64 Python wheels for CPython 3.11–3.14.
- manylinux2014 / glibc 2.17 compatibility with native x86_64 and ARM64 clean-install verification.
- Cross-platform source tests, concurrent-agent smoke coverage, wheel matrix validation, and native dependency audits.

### Changed

- Provider and OAuth HTTP clients now use Rustls with native certificate roots instead of native-tls.
- Python release promotion now verifies a 12-wheel matrix and SHA256 manifest, then reuses the exact TestPyPI-verified artifacts for production PyPI.

### Security

- Linux headless authentication uses an explicitly selected encrypted vault with no plaintext or implicit credential-store fallback.
- Unix encrypted vault creation enforces owner-only `0600` permissions and fails closed if permissions cannot be applied.

## 0.1.1

- Codex OAuth is owned by `aifluxon-auth` and exposed through `aifluxon-api::CodexAuth` and the Python `CodexAuth` SDK.
- Python `Agent` accepts `reasoning_effort`, `thinking`, and `thinking_budget` and forwards them as `ProviderFeatureRequest`.
- Python `Agent` accepts `system_prompt` and prepends it as a canonical system message. Session turns replace the leading system message instead of stacking copies.
- DeepSeek V4 Pro supports the Responses API in addition to Chat Completions. Python `api_mode` selects `"chat_completions"` or `"responses"`. `low` reasoning effort remains Flash-only.
- Responses tool history is serialized as `function_call` / `function_call_output` items. Codex encrypted reasoning is replayed as stored items.
- DeepSeek thinking content is replayed after tool-call turns.
- OpenAI-compatible providers resolve a `CredentialSource` on every remote turn. OAuth 401 retries at most once.
- System keyring, encrypted vault, and memory secret stores. No plaintext JSON fallback.

## 0.1.0

Initial experimental release.

- In-process agent backend through `aifluxon-api`
- Providers: OpenAI, DeepSeek, Qwen, Kimi, Gemini, Codex, and custom OpenAI-compatible endpoints
- Persistent sessions, async events, Python tools, approval policy, and operations
- Python SDK for Windows x86_64, CPython 3.11–3.14
- ChatGPT Web and DeepSeek Web are not part of the public Python SDK
