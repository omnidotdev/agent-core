# @omnidotdev/agent-core

## 0.1.1

### Patch Changes

- [#5](https://github.com/omnidotdev/agent-core/pull/5) [`0944c8c`](https://github.com/omnidotdev/agent-core/commit/0944c8cf00f3638a384cedf441c81937a6c2a5fe) Thanks [@coopbri](https://github.com/coopbri)! - `Embedder` now targets any OpenAI-compatible `/embeddings` endpoint: `Embedder::with_config(api_key, model, base_url)` takes the API root (e.g. a Synapse gateway's `/v1` with a provider-prefixed model id such as `openai/text-embedding-3-small`), and `endpoint_url()`, `base_url()`, and `model()` expose where requests go. `Embedder::new` and `with_model` still default to OpenAI. The embedder and `LlmCondenser` now refuse a Synapse API key (`synapse_` prefix) bound for a known third-party vendor host (new `EmbedderError::SynapseKeyToVendor`), so a misrouted key fails closed instead of leaking. New `knowledge::endpoint` helpers: `is_synapse_key`, `is_vendor_host`, `OPENAI_BASE_URL`

- [#8](https://github.com/omnidotdev/agent-core/pull/8) [`412b0d2`](https://github.com/omnidotdev/agent-core/commit/412b0d2caba7c78b06ddc8b8248894bb6574e01c) Thanks [@coopbri](https://github.com/coopbri)! - The default model registry no longer lists models their providers have shut down: `gpt-4-turbo` and `o1` move to `gpt-5.6-sol`, `gpt-3.5-turbo` and `o1-mini` to `gpt-5.6-terra`, `gemini-2.0-flash` to `gemini-3.6-flash`, and `gemini-1.5-pro` to `gemini-3.8-flash`
