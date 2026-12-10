//! Lightweight sidecar client for fast, cheap model calls.
//!
//! Used for memory relevance verification and other quick tasks that don't
//! need the full Agent SDK infrastructure.
//!
//! Automatically selects the best available backend:
//! - OpenAI (gpt-5.6-luna, reasoning=none) if Codex credentials are available
//! - Claude (claude-haiku-4-5-20241022) if Claude credentials are available

use crate::auth;
use anyhow::{Context, Result};
use jcode_memory_types::migration::OntologyPatch;
use jcode_memory_types::{MemoryEntry, Ontology, OntologyType};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::Arc;

/// Fast/cheap OpenAI model used when Codex credentials are available.
pub const SIDECAR_OPENAI_MODEL: &str = "gpt-5.6-luna";
const SIDECAR_OPENAI_REASONING: &str = "none";
const SIDECAR_OPENAI_OAUTH_FALLBACK_MODEL: &str = "gpt-5.4";
const SIDECAR_OPENAI_OAUTH_FALLBACK_REASONING: &str = "low";

/// Fast/cheap Claude model used when only Claude credentials are available.
const SIDECAR_CLAUDE_MODEL: &str = "claude-haiku-4-5-20251001";

/// OpenAI Responses API
const OPENAI_API_BASE: &str = "https://api.openai.com/v1";
const CHATGPT_API_BASE: &str = "https://chatgpt.com/backend-api/codex";
const OPENAI_RESPONSES_PATH: &str = "responses";
/// See `ORIGINATOR` in jcode-provider-openai-runtime: Jcode identifies itself.
const OPENAI_ORIGINATOR: &str = "jcode";

/// Claude Messages API endpoint (with beta=true for OAuth)
const CLAUDE_API_URL: &str = "https://api.anthropic.com/v1/messages?beta=true";

/// Claude Messages API endpoint for direct API-key access (no OAuth beta flag).
const CLAUDE_API_KEY_URL: &str = "https://api.anthropic.com/v1/messages";

/// Beta headers required for OAuth. No `claude-code-*` beta, see
/// `ANTHROPIC_OAUTH_BETA_HEADERS` in jcode-provider-core.
const OAUTH_BETA_HEADERS: &str = "oauth-2025-04-20";

/// Billing attribution block that Claude subscription (OAuth) requests need.
/// Anthropic strips it before the model sees it. No identity sentence is sent,
/// see `OAUTH_BILLING_HEADER` in jcode-provider-anthropic.
const CLAUDE_OAUTH_BILLING_BLOCK: &str =
    "x-anthropic-billing-header: cc_version=2.1.280; cc_entrypoint=sdk-cli; cch=33f85;";

/// Maximum tokens for sidecar responses (keep small for speed/cost)
const DEFAULT_MAX_TOKENS: u32 = 1024;

/// OpenRouter-style model names carry a `vendor/family` namespace (e.g.
/// `anthropic/claude-sonnet-4`, `openai/gpt-5.5`). Direct OpenAI-compatible
/// providers (DeepSeek, Moonshot, MiniMax, etc.) expect their own bare model
/// ids (`deepseek-chat`, `moonshot-v1-8k`). When the sidecar forks a provider
/// whose endpoint is a direct API but whose model is in the OpenRouter
/// namespace, we MUST rewrite the model to a known-compatible default instead
/// of trusting the stored model — otherwise the direct API returns HTTP 400
/// "Model Not Exist" and the memory rerank falls into `all_judges_failed`.
fn safe_model_for_provider(provider: &dyn crate::provider::Provider) -> String {
    let raw = provider.model();
    if !is_namespaced_model(&raw) {
        return raw;
    }

    // A provider's runtime label can be misleading: the OpenRouter slot is
    // a thin wrapper that may point at the public aggregator OR at any
    // direct OpenAI-compatible endpoint (DeepSeek, MiniMax, NVIDIA NIM,
    // Moonshot, ...). We use `display_name()` because it asks the
    // OpenRouter runtime for its *actual* underlying profile id, which is
    // the single best signal we have for the endpoint shape. If the runtime
    // points at a direct OpenAI-compatible service, the stored model must
    // not use OpenRouter's vendor/family namespace.
    //
    // When `display_name()` is ambiguous (a generic "OpenAI-compatible"
    // profile that points at e.g. api.minimaxi.com), we fall back to the
    // provider's direct route parts, which expose the actual API base URL.
    // That base URL is matched against the same known-runtime table so a
    // misconfigured namespaced model still gets rewritten even when the
    // profile was created under the generic slot.
    //
    // Regression test for the 2026-08-14 incident: a session labelled
    // "OpenRouter" but pointing at `https://api.minimaxi.com/v1` was
    // sending `anthropic/claude-sonnet-4` to the MiniMax direct API,
    // returning HTTP 400 "unknown model 'anthropic/claude-sonnet-4'".
    let name = provider.display_name().to_ascii_lowercase();
    let route_parts = provider.direct_openai_compatible_route_parts();
    let api_base = route_parts
        .as_ref()
        .map(|parts| parts.2.to_ascii_lowercase());
    let raw_api_base = route_parts.as_ref().map(|parts| parts.2.as_str());

    let is_direct = is_direct_openai_compatible_runtime(&name)
        || api_base
            .as_deref()
            .map_or(false, |base| is_direct_openai_compatible_runtime(base));
    if !is_direct {
        return raw;
    }

    let default_from_api_base_profile: Option<String> = raw_api_base.and_then(|api_base| {
        let profile_id =
            crate::provider_catalog::openai_compatible_profile_id_for_api_base(api_base)?;
        crate::provider_catalog::openai_compatible_profile_by_id(profile_id)
            .and_then(|profile| profile.default_model)
            .map(|m| m.to_string())
            .or_else(|| {
                crate::provider_catalog::newest_released_model_for_openai_compatible_profile(
                    profile_id,
                )
            })
    });

    let default: Option<&str> = provider_default_model_for(&name)
        .or_else(|| api_base.as_deref().and_then(provider_default_model_for))
        .or(default_from_api_base_profile.as_deref());
    match default {
        Some(default) => {
            crate::logging::warn(&format!(
                "Sidecar: provider '{}' carries model '{}' which is incompatible with \
                 a direct OpenAI-compatible endpoint; falling back to default '{}' to \
                 avoid memory rerank degradation (all_judges_failed).",
                name, raw, default
            ));
            default.to_string()
        }
        None => raw,
    }
}

/// Direct OpenAI-compatible runtime labels that do NOT understand the
/// `vendor/family` namespace. Matched by substring so the varied
/// `openai-compatible:<profile>` shapes and dashed profile ids all work.
fn is_direct_openai_compatible_runtime(name: &str) -> bool {
    let normalized = name.to_ascii_lowercase();
    const KNOWN_RUNTIMES: &[&str] = &[
        "deepseek",
        "moonshot",
        "kimi",
        "minimax",
        "minimaxi",
        "bigmodel",
        "zhipu",
        "zhipuai",
        "cerebras",
        "groq",
        "fireworks",
        "together",
        "deepinfra",
        "mistral",
        "perplexity",
        "xai",
        "nvidia",
        "nvidia-nim",
        "coda",
        "siliconflow",
        "lingyiwanwu",
        "stepfun",
        "baichuan",
        "sensenova",
        "cohere",
        "chutes",
        "lmstudio",
        "ollama",
        "vllm",
        "llamacpp",
    ];
    if KNOWN_RUNTIMES
        .iter()
        .any(|k| normalized == *k || normalized.contains(k))
    {
        return true;
    }
    // The openai-compatible generic namespace is always direct.
    normalized.starts_with("openai-compatible:") || normalized == "openai-compatible"
}

/// OpenRouter-style model (`<vendor>/<family>`). Don't be too restrictive —
/// the slash is the spiciest signal. We let the endpoint check decide
/// whether the namespace actually breaks things.
fn is_namespaced_model(model: &str) -> bool {
    if let Some((vendor, _rest)) = model.split_once('/') {
        !vendor.is_empty()
            && vendor.len() <= 64
            && !vendor.contains('\\')
            && !vendor.contains('?')
            && !vendor.contains('#')
    } else {
        false
    }
}

/// Per-runtime default model that the sidecar can use when the stored
/// model is incompatible with the endpoint. These mirror the defaults the
/// catalogs ship with so we always have a model that the endpoint accepts.
///
/// Update these whenever a new direct OpenAI-compatible profile is added.
fn provider_default_model_for(name: &str) -> Option<&'static str> {
    if name.contains("deepseek") {
        return Some("deepseek-chat");
    }
    if name.contains("moonshot") || name.contains("kimi") {
        return Some("moonshot-v1-8k");
    }
    if name.contains("minimaxi") || name == "minimax" || name.contains("minimax") {
        return Some("MiniMax-M3");
    }
    if name.contains("bigmodel") || name.contains("zhipu") {
        return Some("glm-4.6");
    }
    if name.contains("cerebras") {
        return Some("llama-3.3-70b");
    }
    if name.contains("groq") {
        return Some("llama-3.3-70b-versatile");
    }
    if name.contains("fireworks") {
        return Some("accounts/fireworks/models/llama-v3p3-70b-instruct");
    }
    if name.contains("together") {
        return Some("meta-llama/Llama-3.3-70B-Instruct-Turbo");
    }
    if name.contains("deepinfra") {
        return Some("meta-llama/Llama-3.3-70B-Instruct");
    }
    if name.contains("mistral") {
        return Some("mistral-large-latest");
    }
    if name.contains("perplexity") {
        return Some("sonar");
    }
    if name.contains("xai") {
        return Some("grok-3-mini");
    }
    if name.contains("nvidia") {
        return Some("meta/llama-3.3-70b-instruct");
    }
    if name.contains("cohere") {
        return Some("command-r-plus");
    }
    if name.contains("siliconflow") {
        return Some("Qwen/Qwen2.5-72B-Instruct");
    }
    if name.contains("lingyiwanwu") {
        return Some("yi-large");
    }
    if name.contains("stepfun") {
        return Some("step-1v-32k");
    }
    if name.contains("baichuan") {
        return Some("Baichuan4");
    }
    if name.contains("sensenova") {
        return Some("SenseChat-5");
    }
    if name.contains("chutes") {
        return Some("deepseek-ai/DeepSeek-V3");
    }
    if name == "lmstudio" || name.contains("lmstudio") {
        return Some("local-model");
    }
    if name == "ollama" || name.contains("ollama") {
        return Some("llama3.3");
    }
    if name == "vllm" || name.contains("vllm") {
        return Some("local-model");
    }
    if name == "llamacpp" || name.contains("llamacpp") {
        return Some("local-model");
    }
    if name.starts_with("openai-compatible:") || name == "openai-compatible" {
        // Generic OpenAI-compatible: we don't know what models the endpoint
        // exposes, so we can't suggest a safe default. The caller will fall
        // through to the raw model and the request will still fail loudly
        // if the endpoint rejects it — no silent degradation.
        return None;
    }
    None
}

/// Whether retrying a failed sidecar request can reasonably succeed without a
/// configuration or credential change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarErrorKind {
    Transient,
    Permanent,
}

#[derive(Debug)]
struct SidecarHttpError {
    provider: &'static str,
    status: StatusCode,
    body: String,
}

impl fmt::Display for SidecarHttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} API error ({}): {}",
            self.provider, self.status, self.body
        )
    }
}

impl std::error::Error for SidecarHttpError {}

/// Classify a sidecar failure for retry policy. HTTP client/auth/request errors
/// are permanent; throttling, server failures, and transport failures are
/// transient. Unknown provider errors retain the conservative retry behavior.
pub fn classify_error(error: &anyhow::Error) -> SidecarErrorKind {
    if let Some(error) = error.downcast_ref::<SidecarHttpError>() {
        return classify_http_status(error.status);
    }
    for cause in error.chain() {
        if let Some(error) = cause.downcast_ref::<reqwest::Error>() {
            if let Some(status) = error.status() {
                return classify_http_status(status);
            }
            return SidecarErrorKind::Transient;
        }
    }

    // Provider-backed sidecars may not expose a typed HTTP error yet.
    let message = error.to_string().to_ascii_lowercase();
    if [
        "400",
        "401",
        "403",
        "404",
        "bad request",
        "unauthorized",
        "forbidden",
        "not_found_error",
    ]
    .iter()
    .any(|needle| message.contains(needle))
    {
        SidecarErrorKind::Permanent
    } else {
        SidecarErrorKind::Transient
    }
}

fn classify_http_status(status: StatusCode) -> SidecarErrorKind {
    if status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
        SidecarErrorKind::Transient
    } else if status.is_client_error() {
        SidecarErrorKind::Permanent
    } else {
        SidecarErrorKind::Transient
    }
}

/// Which backend the sidecar is using
#[derive(Debug, Clone, Copy, PartialEq)]
enum SidecarBackend {
    OpenAI,
    Claude,
    /// Dispatch through the live agent provider (`crate::provider::active_provider_fork`).
    /// Used when neither OpenAI nor Claude OAuth credentials are present but the
    /// user is running on another provider (Copilot, Antigravity, Gemini,
    /// Cursor, Bedrock, OpenRouter). This is what makes the memory sidecar work
    /// on ALL providers instead of only the two with dedicated HTTP clients.
    Provider,
}

/// Lightweight client for fast sidecar calls
#[derive(Clone)]
pub struct Sidecar {
    client: reqwest::Client,
    model: String,
    max_tokens: u32,
    backend: SidecarBackend,
    /// Provider snapshot selected with the model. Keeping the fork here avoids
    /// re-resolving a mutable global provider between sidecar construction and
    /// dispatch, which can lose an OpenAI-compatible profile and fall back to
    /// the OpenRouter default model.
    provider: Option<Arc<dyn crate::provider::Provider>>,
    /// Optional explicit reasoning effort override (OpenAI Responses API).
    /// When `Some`, this effort is always sent; when `None`, the default
    /// per-model behavior applies. Used by the memory benchmark to pin
    /// GPT-5.5 with no thinking.
    reasoning_override: Option<String>,
}

impl Sidecar {
    /// Create a new sidecar client, auto-selecting the best available backend.
    /// Prefers OpenAI (GPT-5.6 Luna with no reasoning) if creds exist, falls back to Claude.
    pub fn new() -> Self {
        let configured_model = crate::config::config().agents.memory_model.clone();
        Self::with_configured_model(configured_model)
    }

    pub fn for_session(session: &crate::session::Session) -> Self {
        let model = session
            .effective_agent_model("memory", crate::config::Config::load().agents.memory_model);
        let inherit = model.as_deref() == Some("inherit");
        let model = if inherit {
            session.model.clone()
        } else {
            model
        };
        if let Some(model) = model.as_deref()
            && let Some(provider) = crate::provider::active_provider_fork()
        {
            let request = if inherit {
                crate::provider::MultiProvider::model_switch_request_for_session_route(
                    model,
                    session.provider_key.as_deref(),
                    session.route_api_method.as_deref(),
                )
            } else {
                model.to_string()
            };
            if crate::provider::set_model_with_auth_refresh(provider.as_ref(), &request).is_ok() {
                return Self {
                    client: crate::provider::shared_http_client(),
                    model: provider.model(),
                    max_tokens: DEFAULT_MAX_TOKENS,
                    backend: SidecarBackend::Provider,
                    provider: Some(provider),
                    reasoning_override: None,
                };
            }
        }
        // No live routing provider: retain extraction auto-selection as fallback
        // for unsupported coordinator models and strip transport prefixes for
        // the dedicated OpenAI/Claude clients.
        let model = model.map(|model| {
            model
                .split_once(':')
                .map(|(_, id)| id.to_string())
                .unwrap_or(model)
        });
        Self::with_configured_model(model)
    }

    fn with_configured_model(configured_model: Option<String>) -> Self {
        let (backend, model, provider) = if let Some(model) = configured_model {
            match crate::provider::provider_for_model(&model) {
                Some("openai") => (SidecarBackend::OpenAI, model, None),
                Some("claude") => (SidecarBackend::Claude, model, None),
                _ => {
                    crate::logging::warn(&format!(
                        "Ignoring unsupported memory sidecar model override '{}'; expected an OpenAI or Claude model",
                        model
                    ));
                    Self::auto_select_backend()
                }
            }
        } else {
            Self::auto_select_backend()
        };

        Self {
            client: crate::provider::shared_http_client(),
            model,
            max_tokens: DEFAULT_MAX_TOKENS,
            backend,
            provider,
            reasoning_override: None,
        }
    }

    /// Pick the best available sidecar backend.
    ///
    /// Preference order:
    /// 1. The live agent provider (the user's CURRENT SESSION model). This is
    ///    the default so memory extraction / rerank run on the same model the
    ///    user is paying for and seeing responses from. The dedicated
    ///    fast/cheap paths below exist only as a fallback when no provider is
    ///    registered (e.g. credentials-only login with no active session).
    /// 2. OpenAI GPT-5.6 Luna at reasoning=none if Codex creds exist
    ///    (legacy fast/cheap path).
    /// 3. Claude haiku (legacy fast/cheap OAuth path) if Claude creds exist.
    ///
    /// To force one of the dedicated fast/cheap paths even when a session
    /// provider is registered, set `agents.memory_model` to a known OpenAI or
    /// Claude model id (e.g. `gpt-5.6-luna`).
    ///
    /// Only when no provider is registered AND no OAuth credentials exist do we
    /// fall back to a Claude placeholder, which then fails on use with a clear
    /// credentials error.
    fn auto_select_backend() -> (
        SidecarBackend,
        String,
        Option<Arc<dyn crate::provider::Provider>>,
    ) {
        if let Some(provider) = crate::provider::active_provider_fork() {
            // Dispatch through whatever provider the user is currently running
            // on (their SESSION model). The model string is informational here;
            // the provider already has the user's selected model and routes
            // accordingly.
            //
            // SAFETY: if the provider is a direct OpenAI-compatible profile
            // (e.g. DeepSeek, Moonshot, OpenRouter-compatible), the model name
            // it carries may belong to a different namespace (e.g. the
            // OpenRouter-style `anthropic/claude-sonnet-4` on a DeepSeek direct
            // endpoint). Sending that to the direct API returns HTTP 400
            // "Model Not Exist" and cascades into `all_judges_failed` for the
            // memory rerank. To prevent this, prefer the provider's *default*
            // model (the one it was constructed with) when it carries a
            // namespace identifier that the endpoint does not understand.
            let model = safe_model_for_provider(provider.as_ref());
            (SidecarBackend::Provider, model, Some(provider))
        } else if auth::codex::load_credentials().is_ok() {
            (
                SidecarBackend::OpenAI,
                SIDECAR_OPENAI_MODEL.to_string(),
                None,
            )
        } else if auth::claude::load_credentials().is_ok() {
            (
                SidecarBackend::Claude,
                SIDECAR_CLAUDE_MODEL.to_string(),
                None,
            )
        } else {
            // No credentials and no live provider: default to Claude so the
            // eventual error message is actionable.
            (
                SidecarBackend::Claude,
                SIDECAR_CLAUDE_MODEL.to_string(),
                None,
            )
        }
    }

    /// Whether the provider-backed sidecar can confidently use the configured
    /// model. When the active provider is a direct API (DeepSeek, Moonshot,
    /// MiniMax, ...) and its model name carries an OpenRouter-style namespace
    /// (e.g. `anthropic/claude-sonnet-4`), the sidecar will silently re-route
    /// to the provider's default model. Callers that need to know whether the
    /// sidecar is operating in degraded mode can use this to log a warning.
    pub fn provider_model_is_compatible(provider: &dyn crate::provider::Provider) -> bool {
        let raw = provider.model();
        if !is_namespaced_model(&raw) {
            return true;
        }
        // Use display_name() so we correctly classify the OpenRouter slot
        // when it is actually pointing at a direct endpoint (e.g. MiniMax).
        let name = provider.display_name().to_ascii_lowercase();
        !is_direct_openai_compatible_runtime(&name)
    }

    /// Whether a usable LLM backend is actually reachable for the sidecar right
    /// now. Unlike [`Sidecar::auto_select_backend`] this does NOT fall back to a
    /// Claude placeholder when nothing is logged in: it returns `true` only when
    /// real Codex/Claude credentials exist or a live agent provider is
    /// registered.
    ///
    /// Re-evaluated live (reads credentials/provider state on each call) so that
    /// adding or removing a login is reflected without a restart. This is the
    /// signal the memory system uses to decide whether the LLM precision judge
    /// can run; if it returns `false`, memory's sidecar mode is treated as
    /// unavailable rather than silently degrading to the no-LLM path.
    pub fn llm_backend_available() -> bool {
        auth::codex::load_credentials().is_ok()
            || auth::claude::load_credentials().is_ok()
            || crate::provider::active_provider_fork().is_some()
    }

    /// Return the currently selected sidecar model name.
    pub fn model_name(&self) -> &str {
        &self.model
    }

    /// Construct a sidecar pinned to a specific Claude model (used by the
    /// memory recall benchmark judge so the relevance labels come from a strong,
    /// fixed model regardless of the user's configured memory model).
    pub fn with_claude_model(model: impl Into<String>) -> Self {
        Self {
            client: crate::provider::shared_http_client(),
            model: model.into(),
            max_tokens: DEFAULT_MAX_TOKENS,
            backend: SidecarBackend::Claude,
            provider: None,
            reasoning_override: None,
        }
    }

    /// Construct a sidecar pinned to a specific OpenAI model via Codex/OpenAI
    /// OAuth, with an optional explicit reasoning effort (e.g. "none"/"minimal"
    /// for no-thinking). Used by the memory recall benchmark judge.
    pub fn with_openai_model(model: impl Into<String>, reasoning_effort: Option<String>) -> Self {
        Self {
            client: crate::provider::shared_http_client(),
            model: model.into(),
            max_tokens: DEFAULT_MAX_TOKENS,
            backend: SidecarBackend::OpenAI,
            provider: None,
            reasoning_override: reasoning_effort,
        }
    }

    /// Return the currently selected backend label.
    pub fn backend_name(&self) -> &'static str {
        match self.backend {
            SidecarBackend::OpenAI => "openai",
            SidecarBackend::Claude => "claude",
            SidecarBackend::Provider => "provider",
        }
    }

    /// Simple completion - send a prompt, get a response.
    /// Routes to the correct API based on the detected backend.
    pub async fn complete(&self, system: &str, user_message: &str) -> Result<String> {
        match self.backend {
            SidecarBackend::OpenAI => self.complete_openai(system, user_message).await,
            SidecarBackend::Claude => self.complete_claude(system, user_message).await,
            SidecarBackend::Provider => self.complete_via_provider(system, user_message).await,
        }
    }

    /// Complete via the live agent provider (`complete_simple`).
    ///
    /// This is the universal path: it works for every provider jcode supports,
    /// because `complete_simple` is a default method on the `Provider` trait that
    /// collects the streamed `TextDelta`s into a single string. The provider was
    /// forked at construction time, so it carries the user's selected model.
    async fn complete_via_provider(&self, system: &str, user_message: &str) -> Result<String> {
        let provider = self.provider.as_ref().context(
            "No active provider registered for sidecar; memory features require a logged-in provider",
        )?;
        // If the stored model name is incompatible with the provider's
        // endpoint (e.g. `anthropic/claude-sonnet-4` on a DeepSeek direct
        // API endpoint), switch the provider to its safe default for the
        // lifetime of this call. Doing it on the forked provider keeps the
        // main agent's selection untouched.
        //
        // IMPORTANT: only compare against `provider.model()`. This provider
        // is a *fresh* fork taken above, and it still carries the active
        // session's possibly-misconfigured namespaced model. `self.model`
        // was rewritten to the safe default at construction time (during
        // `auto_select_backend`) but that was a *different* fork — it does
        // NOT reflect this fork's current model. Testing `safe_model !=
        // self.model` here would make the condition always false (they are
        // equal) and silently skip the rewrite, re-introducing the
        // all_judges_failed cascade when the direct endpoint rejects the
        // OpenRouter-style model.
        let safe_model = safe_model_for_provider(provider.as_ref());
        if safe_model != provider.model() {
            if let Err(err) = provider.set_model(&safe_model) {
                crate::logging::warn(&format!(
                    "Sidecar: failed to switch provider to safe model '{}': {}",
                    safe_model, err
                ));
            }
        }

        let (text, usage) = provider
            .complete_simple_with_usage(user_message, system)
            .await
            .inspect_err(|error| {
                crate::telemetry::record_simple_completion_failure_usage(
                    None,
                    crate::telemetry::UsageSource::Sidecar,
                    error,
                );
            })
            .context("Sidecar completion via active provider failed")?;
        crate::telemetry::record_simple_completion_usage(
            None,
            provider.name(),
            &provider.model(),
            crate::telemetry::UsageSource::Sidecar,
            usage,
        );
        Ok(text)
    }

    /// Complete via OpenAI Responses API.
    ///
    /// - Direct API key mode: non-streaming, simple JSON response.
    /// - ChatGPT OAuth mode: streaming SSE (required by chatgpt.com endpoint).
    ///   Prefer codex-spark there too, but fall back to GPT-5.4 with low
    ///   reasoning if spark is unavailable for the current account.
    async fn complete_openai(&self, system: &str, user_message: &str) -> Result<String> {
        let creds = auth::codex::load_credentials()
            .context("Failed to load OpenAI/Codex credentials for sidecar")?;

        let is_chatgpt_mode = !creds.refresh_token.is_empty() || creds.id_token.is_some();
        let base = if is_chatgpt_mode {
            CHATGPT_API_BASE
        } else {
            OPENAI_API_BASE
        };
        let url = format!("{}/{}", base.trim_end_matches('/'), OPENAI_RESPONSES_PATH);

        let (primary_model, resolved_reasoning) =
            resolve_openai_request_model(&self.model, is_chatgpt_mode);
        // An explicit reasoning override (e.g. benchmark judge pinning GPT-5.5
        // to no-thinking) always wins over the per-model default.
        let primary_reasoning: Option<&str> =
            self.reasoning_override.as_deref().or(resolved_reasoning);

        match self
            .complete_openai_with_model(
                &url,
                creds.access_token.as_str(),
                creds.account_id.as_deref(),
                is_chatgpt_mode,
                system,
                user_message,
                primary_model,
                primary_reasoning,
            )
            .await
        {
            Ok(text) => {
                crate::provider::clear_model_unavailable_for_account(primary_model);
                Ok(text)
            }
            Err(OpenAiSidecarError::Api { status, body })
                if is_chatgpt_mode
                    && primary_model == SIDECAR_OPENAI_MODEL
                    && is_openai_model_unavailable(status, &body) =>
            {
                let reason = classify_openai_model_unavailable(status, &body)
                    .unwrap_or_else(|| format!("model denied by OpenAI API (status {})", status));
                crate::provider::record_model_unavailable_for_account(primary_model, &reason);
                crate::logging::info(&format!(
                    "Sidecar fallback: {} unavailable in ChatGPT OAuth mode; retrying {} with reasoning={} ({})",
                    primary_model,
                    SIDECAR_OPENAI_OAUTH_FALLBACK_MODEL,
                    SIDECAR_OPENAI_OAUTH_FALLBACK_REASONING,
                    reason
                ));

                let fallback = self
                    .complete_openai_with_model(
                        &url,
                        creds.access_token.as_str(),
                        creds.account_id.as_deref(),
                        is_chatgpt_mode,
                        system,
                        user_message,
                        SIDECAR_OPENAI_OAUTH_FALLBACK_MODEL,
                        Some(SIDECAR_OPENAI_OAUTH_FALLBACK_REASONING),
                    )
                    .await;

                match fallback {
                    Ok(text) => {
                        crate::provider::clear_model_unavailable_for_account(
                            SIDECAR_OPENAI_OAUTH_FALLBACK_MODEL,
                        );
                        Ok(text)
                    }
                    Err(OpenAiSidecarError::Api { status, body })
                        if is_openai_model_unavailable(status, &body)
                            && auth::claude::load_credentials().is_ok() =>
                    {
                        // Both GPT-5.6 Luna and the gpt-5.4 OAuth
                        // fallback are denied for this ChatGPT account. Rather
                        // than dead-end the sidecar, fall back to Claude haiku
                        // when Claude credentials are available.
                        let reason = classify_openai_model_unavailable(status, &body)
                            .unwrap_or_else(|| {
                                format!("model denied by OpenAI API (status {})", status)
                            });
                        crate::provider::record_model_unavailable_for_account(
                            SIDECAR_OPENAI_OAUTH_FALLBACK_MODEL,
                            &reason,
                        );
                        crate::logging::info(&format!(
                            "Sidecar fallback: {} also unavailable in ChatGPT OAuth mode; falling back to Claude {} ({})",
                            SIDECAR_OPENAI_OAUTH_FALLBACK_MODEL, SIDECAR_CLAUDE_MODEL, reason
                        ));
                        let claude = Self {
                            client: self.client.clone(),
                            model: SIDECAR_CLAUDE_MODEL.to_string(),
                            max_tokens: self.max_tokens,
                            backend: SidecarBackend::Claude,
                            provider: None,
                            reasoning_override: None,
                        };
                        claude.complete_claude(system, user_message).await
                    }
                    Err(err) => Err(err.into_anyhow()),
                }
            }
            Err(err) => Err(err.into_anyhow()),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "OpenAI sidecar call needs endpoint, auth, account, mode, prompts, model, and reasoning effort"
    )]
    async fn complete_openai_with_model(
        &self,
        url: &str,
        access_token: &str,
        account_id: Option<&str>,
        is_chatgpt_mode: bool,
        system: &str,
        user_message: &str,
        model: &str,
        reasoning_effort: Option<&str>,
    ) -> std::result::Result<String, OpenAiSidecarError> {
        let request = build_openai_request(
            model,
            system,
            user_message,
            is_chatgpt_mode,
            reasoning_effort,
        );

        let mut builder = self
            .client
            .post(url)
            .header("Authorization", format!("Bearer {}", access_token))
            .header("Content-Type", "application/json");

        if is_chatgpt_mode {
            builder = builder.header("originator", OPENAI_ORIGINATOR);
            if let Some(account_id) = account_id {
                builder = builder.header("chatgpt-account-id", account_id);
            }
        }

        // RequestBuilder owns the serialized body. Release the duplicate JSON tree
        // before waiting for the response (which can include a long SSE stream).
        let builder = builder.json(&request);
        drop(request);
        let response = builder
            .send()
            .await
            .context("Failed to send request to OpenAI API")
            .map_err(OpenAiSidecarError::other)?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(OpenAiSidecarError::Api { status, body });
        }

        if is_chatgpt_mode {
            collect_openai_sse_text(response, model)
                .await
                .map_err(OpenAiSidecarError::other)
        } else {
            let result: serde_json::Value = response
                .json()
                .await
                .context("Failed to parse OpenAI API response")
                .map_err(OpenAiSidecarError::other)?;
            record_openai_sidecar_usage(model, Some(&result), None);
            extract_openai_response_text(&result).map_err(OpenAiSidecarError::other)
        }
    }

    /// Complete via Claude Messages API
    async fn complete_claude(&self, system: &str, user_message: &str) -> Result<String> {
        // Respect the runtime's pinned Anthropic credential mode. The main agent
        // may be running in API-key mode (`claude-api`), where the org forbids
        // OAuth and Anthropic returns a 403 "OAuth authentication is currently
        // not allowed for this organization." The sidecar previously hardcoded
        // the OAuth path, so memory calls (consensus judge, extraction) failed
        // even though the main agent worked fine on the API key. Mirror the main
        // provider's resolution: use the direct API key when API-key mode is
        // pinned (or when no OAuth credentials exist but a key does), and fall
        // back to the API key if an OAuth request is rejected as forbidden.
        if anthropic_sidecar_prefers_api_key()
            && let Ok(key) = crate::provider::anthropic::load_anthropic_api_key()
        {
            return self
                .complete_claude_api_key(system, user_message, &key)
                .await;
        }

        match self.complete_claude_oauth(system, user_message).await {
            Ok(text) => Ok(text),
            Err(err) if is_anthropic_oauth_forbidden(&err) => {
                match crate::provider::anthropic::load_anthropic_api_key() {
                    Ok(key) => {
                        crate::logging::info(
                            "Sidecar Claude: OAuth forbidden for organization; falling back to API key",
                        );
                        self.complete_claude_api_key(system, user_message, &key)
                            .await
                    }
                    Err(_) => Err(err),
                }
            }
            Err(err) => Err(err),
        }
    }

    /// OAuth (Claude subscription) completion path.
    async fn complete_claude_oauth(&self, system: &str, user_message: &str) -> Result<String> {
        let creds = auth::claude::load_credentials()
            .context("Failed to load Claude credentials for sidecar")?;

        let request = ClaudeMessagesRequest {
            model: &self.model,
            max_tokens: self.max_tokens,
            system: build_claude_system_param(system),
            messages: vec![ClaudeMessage {
                role: "user",
                content: user_message,
            }],
        };

        let builder = crate::provider::anthropic::apply_oauth_attribution_headers(
            self.client
                .post(CLAUDE_API_URL)
                .header("Authorization", format!("Bearer {}", creds.access_token))
                .header(
                    "User-Agent",
                    crate::provider::anthropic::CLAUDE_CLI_USER_AGENT,
                )
                .header("anthropic-version", "2023-06-01")
                .header("anthropic-beta", OAUTH_BETA_HEADERS)
                .header("content-type", "application/json")
                .json(&request),
            &crate::provider::anthropic::new_oauth_request_id(),
        );
        drop(request);
        let response = builder
            .send()
            .await
            .context("Failed to send request to Claude API")?;

        Self::parse_claude_response(response, &self.model).await
    }

    /// Direct API-key completion path (`x-api-key`).
    ///
    /// Unlike the OAuth path this must NOT inject the "You are Claude Code"
    /// identity spoof: that block is only valid for the OAuth/subscription
    /// endpoint and a direct API key talks to the standard Messages API.
    async fn complete_claude_api_key(
        &self,
        system: &str,
        user_message: &str,
        api_key: &str,
    ) -> Result<String> {
        let request = ClaudeMessagesRequest {
            model: &self.model,
            max_tokens: self.max_tokens,
            system: build_claude_api_key_system_param(system),
            messages: vec![ClaudeMessage {
                role: "user",
                content: user_message,
            }],
        };

        let builder = self
            .client
            .post(CLAUDE_API_KEY_URL)
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .header("anthropic-beta", "prompt-caching-2024-07-31")
            .header("content-type", "application/json")
            .json(&request);
        drop(request);
        let response = builder
            .send()
            .await
            .context("Failed to send request to Claude API")?;

        Self::parse_claude_response(response, &self.model).await
    }

    /// Shared response parsing for both Claude credential paths.
    async fn parse_claude_response(response: reqwest::Response, model: &str) -> Result<String> {
        if !response.status().is_success() {
            let status = response.status();
            let error_text = response.text().await.unwrap_or_default();
            return Err(SidecarHttpError {
                provider: "Claude",
                status,
                body: error_text,
            }
            .into());
        }

        let result: ClaudeMessagesResponse = response
            .json()
            .await
            .context("Failed to parse Claude API response")?;

        if let Some(usage) = result.usage.as_ref() {
            crate::telemetry::record_provider_usage_with_model_attribution(
                None,
                "claude",
                model,
                jcode_provider_core::nonempty_response_model(result.model.as_deref()),
                crate::telemetry::UsageSource::Sidecar,
                crate::telemetry::ProviderUsage {
                    input_tokens: usage.input_tokens,
                    output_tokens: usage.output_tokens,
                    cache_read_input_tokens: usage.cache_read_input_tokens,
                    cache_creation_input_tokens: usage.cache_creation_input_tokens,
                },
            );
        }

        let text = result
            .content
            .into_iter()
            .filter_map(|block| {
                if let ClaudeContentBlock::Text { text } = block {
                    Some(text)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("");

        Ok(text)
    }

    /// Check if a memory is relevant to the current context
    /// Returns (is_relevant, explanation)
    pub async fn check_relevance(
        &self,
        memory_content: &str,
        current_context: &str,
    ) -> Result<(bool, String)> {
        let system = r#"You are a memory relevance checker. Your job is to determine if a stored memory is relevant to the current context.

Respond in this exact format:
RELEVANT: yes/no
REASON: <brief explanation>

Be conservative - only say "yes" if the memory would actually be useful for the current task."#;

        let prompt = format!(
            "## Stored Memory\n{}\n\n## Current Context\n{}\n\nIs this memory relevant to the current context?",
            memory_content, current_context
        );

        let response = self.complete(system, &prompt).await?;

        // Parse response
        let mut is_relevant = false;
        for line in response.lines() {
            let line = line.trim();
            if line.len() >= 9 && line[..9].eq_ignore_ascii_case("relevant:") {
                let value = line[9..].trim();
                is_relevant = value.eq_ignore_ascii_case("yes") || value.starts_with("yes");
                break;
            }
        }
        let reason = response
            .lines()
            .find(|line| line.to_lowercase().starts_with("reason:"))
            .map(|line| line.trim_start_matches(|c: char| !c.is_alphabetic()).trim())
            .unwrap_or(&response)
            .to_string();

        Ok((is_relevant, reason))
    }

    /// Check if new information contradicts existing information
    /// Returns true if the two statements are contradictory
    pub async fn check_contradiction(
        &self,
        new_content: &str,
        existing_content: &str,
    ) -> Result<bool> {
        let system = "You are a contradiction detector. Given two statements, determine if the new information directly contradicts the existing information. Reply with exactly YES or NO.";

        let prompt = format!(
            "## Existing Information\n{}\n\n## New Information\n{}\n\nDoes the new information contradict the existing information?",
            existing_content, new_content
        );

        let response = self.complete(system, &prompt).await?;
        let trimmed = response.trim().to_uppercase();
        Ok(trimmed.starts_with("YES"))
    }

    /// Extract memories from a session transcript
    pub async fn extract_memories(&self, transcript: &str) -> Result<Vec<ExtractedMemory>> {
        self.extract_memories_with_existing(transcript, &[]).await
    }

    /// Extract memories from a session transcript, aware of what's already stored.
    pub async fn extract_memories_with_existing(
        &self,
        transcript: &str,
        existing: &[String],
    ) -> Result<Vec<ExtractedMemory>> {
        self.extract_memories_with_ontology(transcript, existing, None)
            .await
    }

    /// Extract using the effective ontology's additional type catalog.
    ///
    /// The seven core types keep their detailed static instructions. Domain
    /// packs and project overlays contribute extra type ids, descriptions and
    /// parent hints so project-specific concepts are actually extractable.
    pub async fn extract_memories_with_ontology(
        &self,
        transcript: &str,
        existing: &[String],
        ontology: Option<&Ontology>,
    ) -> Result<Vec<ExtractedMemory>> {
        let mut system = String::from(
            r#"You are a memory extraction assistant. Extract important NEW learnings from the conversation that should be remembered for future sessions.

Types (use EXACTLY one of these):
- process_rule: A durable procedure or constraint. Anything phrased as must / must not / never / always / the correct way to do X, plus workflow and review conventions.
- contract: A durable interface shape. API routes, request/response fields, enums, status codes, schema and payload structure.
- env_fact: Environment detail that is only true for this machine or workspace and will rot. Hosts and ports, absolute paths, task/issue numbers, credentials locations, service names of a specific deployment.
- correction: Something that was wrong and got corrected - a bug found and fixed, a wrong assumption, a wrong procedure, a claim that turned out false.
- preference: What the USER wants or how they like things - workflow habits, UX expectations, coding style, working agreements with the assistant.
- entity: A named thing worth tracking - person, project, service, repo, team, environment.
- observation: Anything durable and useful that fits none of the above.

Categorization rules:
- must / never / correct-way phrasing wins over everything else: "process_rule", even if it mentions an endpoint or a path.
- Interface shapes are "contract"; a value that only exists on this machine (port, IP, path, task id) is "env_fact".
- What the USER WANTS or HOW THEY LIKE THINGS is "preference", not "observation".
- A BUG FIX, MISTAKE, or corrected claim is "correction", not "observation".
- Use "observation" only when the knowledge is durable but genuinely unclassifiable.

Write for retrieval: keep the concrete identifier in CONTENT (the route, the host:port, the file path, the task or MR id). A reader who only sees this one line must be able to tell what it is about without the surrounding conversation.

IMPORTANT - Do NOT extract:
- Transient debugging details, compile errors, or intermediate build steps
- Specific commit hashes, git operations, or "changes were committed/pushed" details
- Line-by-line code changes like "X was updated to Y in file Z" - these belong in git history, not memory
- Self-evident project context (e.g., the project name, repo URL, language) that is already in the system prompt
- Redundant variations of information already known (check the "Already known" list carefully)

Quality bar: Only extract information that would ACTUALLY BE USEFUL if recalled in a future session on a different topic. Ask: "Would a developer benefit from knowing this weeks from now?"

For each memory, output ONE JSON object per line (JSONL):

{"type":"process_rule","content":"...","trust":"high","locator":"file:src/foo.rs:42","properties":{"key":"value"}}

Where:
- type is one of: process_rule, contract, env_fact, correction, preference, entity, observation
- content is a concise statement (1-2 sentences max, under 200 characters preferred)
- trust is one of: high (user stated), medium (observed), low (inferred)
- locator is optional but preferred: the transcript turn, tool call id, or file:line that supports the claim
- properties is optional structured metadata (for example an endpoint, status code, or config key)

Output ONLY the JSONL lines, no other text. If no NEW memories worth extracting, output nothing."#,
        );

        if let Some(ontology) = ontology {
            let additional = additional_extraction_types(ontology);
            if !additional.is_empty() {
                system.push_str(
                    "\n\nAdditional effective ontology types (also valid; prefer one of these when it fits):\n",
                );
                for type_def in additional {
                    system.push_str("- ");
                    system.push_str(&type_def.id);
                    system.push_str(": ");
                    system.push_str(&type_def.display_name);
                    if let Some(description) = &type_def.description {
                        system.push_str(". ");
                        system.push_str(&single_line(description, 180));
                    }
                    if let Some(parent) = &type_def.parent {
                        system.push_str(&format!(" (inherits from {parent})"));
                    }
                    system.push('\n');
                }
                system.push_str(
                    "When one of these applies, return its exact id in the `type` field. Do not invent ids.",
                );
            }
        }

        if !existing.is_empty() {
            system.push_str("\n\nAlready known (do NOT re-extract these or close paraphrases):\n");
            for mem in existing.iter().take(80) {
                system.push_str("- ");
                system.push_str(crate::util::truncate_str(mem, 150));
                system.push('\n');
            }
        }

        let response = self.complete(&system, transcript).await?;

        let memories = response
            .lines()
            .filter_map(|line| parse_extracted_line(line.trim()))
            .filter(|memory| !crate::memory::is_extraction_noise(&memory.content))
            .collect();

        Ok(memories)
    }

    /// Ask the sidecar whether recent session evidence justifies a runtime-safe
    /// ontology patch. Returns `None` when the model says no change is needed.
    pub async fn propose_ontology_patch(
        &self,
        ontology: &Ontology,
        evidence: &[MemoryEntry],
        transcript: &str,
    ) -> Result<Option<OntologyPatch>> {
        let mut types = String::new();
        // Only persisted business concepts are patchable. Core memory
        // classes live in code and are rejected by the patch validator.
        for type_def in ontology.business_types() {
            types.push_str(&format!(
                "- {} ({:?}): ttl={:?}, half_life={}, base_score={}, prompt={}, extraction={:?}\n",
                type_def.id,
                type_def.display_name,
                type_def.ttl_days,
                type_def.decay.half_life_days,
                type_def.scoring.base_score,
                type_def.present_in_prompt,
                type_def.extraction_methods
            ));
        }
        if types.is_empty() {
            types.push_str("(no persisted business types yet)\n");
        }
        types.push_str(
            "Core memory-management classes are code-defined and cannot be patched: \
             env_fact, contract, process_rule, observation, preference, entity, correction.\n",
        );
        let mut evidence_text = String::new();
        for entry in evidence.iter().take(40) {
            let provenance = entry.effective_provenance();
            evidence_text.push_str(&format!(
                "- {} [{}] method={:?} confidence={:.2}: {}\n",
                entry.id,
                entry.category,
                provenance.method,
                provenance.confidence,
                crate::util::truncate_str(&entry.content, 240)
            ));
        }
        let system = r#"You are an ontology reflection assistant for a coding agent's memory system.

Given the current runtime ontology and new evidence extracted from a session, decide whether a small, runtime-safe ontology adjustment is justified.

You may ONLY emit `update_type` operations. Allowed patch fields are:
- ttl_days
- clear_ttl
- scoring
- decay
- present_in_prompt
- extraction_methods
- legacy_category

Do NOT add or remove types, relationships, rules, activities, properties, or lifecycle states. Do not change ids.

Return ONE JSON object with this shape:
{"base_version": <current version>, "rationale": "<short reason>", "evidence": ["mem_..."], "ops": [{"op": "update_type", "id": "<type>", "patch": {"ttl_days": 45.0}}], "migrations": []}

Rules:
- `evidence` must use only memory ids listed below.
- `base_version` must equal the current version.
- Prefer no change over a speculative change.
- If no change is justified, return exactly `NONE`.
- Output JSON only, no markdown fences, no explanation outside the JSON."#;

        let prompt = format!(
            "## Current ontology\nid: {}\nversion: {}\nhash: {}\n\n### Types\n{}\n### New session evidence\n{}\n## Transcript excerpt\n{}\n\nPropose a runtime-safe patch, or NONE.",
            ontology.id,
            ontology.version,
            ontology.content_hash(),
            types,
            evidence_text,
            crate::util::truncate_str(transcript, 4000)
        );
        let response = self.complete(system, &prompt).await?;
        Ok(parse_ontology_patch_response(&response))
    }
}

impl Default for Sidecar {
    fn default() -> Self {
        Self::new()
    }
}

/// The public model constant for backward compatibility in tests.
#[cfg(test)]
pub const SIDECAR_FAST_MODEL: &str = SIDECAR_OPENAI_MODEL;

#[path = "sidecar/response_helpers.rs"]
mod response_helpers;
use response_helpers::{
    anthropic_sidecar_prefers_api_key, build_claude_api_key_system_param,
    build_claude_system_param, build_openai_request, classify_openai_model_unavailable,
    collect_openai_sse_text, extract_openai_response_text, is_anthropic_oauth_forbidden,
    is_openai_model_unavailable, record_openai_sidecar_usage, resolve_openai_request_model,
};
#[cfg(test)]
use response_helpers::{openai_sidecar_response_model, parse_openai_usage};
enum OpenAiSidecarError {
    Api { status: StatusCode, body: String },
    Other(anyhow::Error),
}

impl OpenAiSidecarError {
    fn other(err: anyhow::Error) -> Self {
        Self::Other(err)
    }

    fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::Api { status, body } => SidecarHttpError {
                provider: "OpenAI",
                status,
                body,
            }
            .into(),
            Self::Other(err) => err,
        }
    }
}

fn additional_extraction_types(ontology: &Ontology) -> Vec<&OntologyType> {
    let mut types: Vec<&OntologyType> = ontology
        .business_types()
        .filter(|type_def| type_def.persistent && type_def.present_in_prompt)
        .collect();
    // Domain/project ids are conventionally dotted; keep them ahead of any
    // unrelated flat additions, then sort for a stable prompt.
    types.sort_by_key(|type_def| (!type_def.id.contains('.'), type_def.id.clone()));
    types.truncate(40);
    types
}

fn single_line(text: &str, max_bytes: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    crate::util::truncate_str(&collapsed, max_bytes).to_string()
}

fn parse_ontology_patch_response(response: &str) -> Option<OntologyPatch> {
    let trimmed = response.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("NONE") {
        return None;
    }
    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    if end <= start {
        return None;
    }
    serde_json::from_str(&trimmed[start..=end]).ok()
}

/// A memory extracted by the sidecar
#[derive(Debug, Clone)]
pub struct ExtractedMemory {
    pub category: String,
    pub content: String,
    pub trust: String,
    /// Optional provenance locator within the transcript/source.
    pub locator: Option<String>,
    /// Optional structured properties.
    pub properties: std::collections::BTreeMap<String, serde_json::Value>,
}

/// Parse one extractor output line. JSONL is the current format; the legacy
/// `TYPE|CONTENT|TRUST` form stays supported for older prompts and models.
fn parse_extracted_line(line: &str) -> Option<ExtractedMemory> {
    if line.is_empty() {
        return None;
    }
    if line.starts_with('{') {
        let value: serde_json::Value = serde_json::from_str(line).ok()?;
        let category = value
            .get("type")
            .or_else(|| value.get("category"))
            .and_then(|v| v.as_str())?
            .trim()
            .to_lowercase();
        let content = value.get("content")?.as_str()?.trim().to_string();
        let trust = value
            .get("trust")
            .and_then(|v| v.as_str())
            .unwrap_or("medium")
            .trim()
            .to_lowercase();
        let locator = value
            .get("locator")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_string);
        let properties = value
            .get("properties")
            .and_then(|v| v.as_object())
            .map(|object| {
                object
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect()
            })
            .unwrap_or_default();
        return Some(ExtractedMemory {
            category,
            content,
            trust,
            locator,
            properties,
        });
    }
    let parts: Vec<&str> = line.split('|').collect();
    if parts.len() < 3 {
        return None;
    }
    Some(ExtractedMemory {
        category: parts[0].trim().to_lowercase(),
        content: parts[1].trim().to_string(),
        trust: parts[2].trim().to_lowercase(),
        locator: None,
        properties: Default::default(),
    })
}

#[derive(Deserialize)]
struct SseEvent {
    #[serde(rename = "type")]
    kind: String,
    delta: Option<String>,
    error: Option<serde_json::Value>,
    #[serde(default)]
    response: Option<serde_json::Value>,
}

// Claude API types

#[derive(Serialize)]
struct ClaudeMessagesRequest<'a> {
    model: &'a str,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<ClaudeApiSystem<'a>>,
    messages: Vec<ClaudeMessage<'a>>,
}

#[derive(Serialize)]
struct ClaudeMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Serialize)]
#[serde(untagged)]
enum ClaudeApiSystem<'a> {
    Blocks(Vec<ClaudeApiSystemBlock<'a>>),
}

#[derive(Serialize)]
struct ClaudeApiSystemBlock<'a> {
    #[serde(rename = "type")]
    block_type: &'static str,
    text: &'a str,
}

#[derive(Deserialize)]
struct ClaudeMessagesResponse {
    model: Option<String>,
    content: Vec<ClaudeContentBlock>,
    usage: Option<ClaudeUsage>,
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum ClaudeContentBlock {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
struct ClaudeUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
    #[serde(default)]
    cache_read_input_tokens: Option<u64>,
    #[serde(default)]
    cache_creation_input_tokens: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::codex;
    use jcode_provider_core::Provider;
    use std::ffi::OsString;

    #[tokio::test]
    async fn openai_private_request_preserves_wire_body_headers_and_results() {
        use std::io::{Read, Write};
        use std::time::Duration;

        // Only loopback HTTP and explicit dummy auth, never credential discovery.
        for chatgpt in [false, true] {
            for success in [false, true] {
                let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
                listener.set_nonblocking(true).unwrap();
                let url = format!("http://{}/responses", listener.local_addr().unwrap());
                let server = std::thread::spawn(move || {
                    let deadline = std::time::Instant::now() + Duration::from_secs(10);
                    let mut socket = loop {
                        match listener.accept() {
                            Ok((socket, _)) => break socket,
                            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                                assert!(std::time::Instant::now() < deadline, "request timed out");
                                std::thread::sleep(Duration::from_millis(5));
                            }
                            Err(err) => panic!("accept: {err}"),
                        }
                    };
                    // BSD/macOS accepted sockets can inherit the listener's mode.
                    socket.set_nonblocking(false).unwrap();
                    socket
                        .set_read_timeout(Some(Duration::from_secs(10)))
                        .unwrap();
                    let mut received = Vec::new();
                    let (header_end, length) = loop {
                        let mut chunk = [0; 4096];
                        let count = socket.read(&mut chunk).unwrap();
                        assert_ne!(count, 0);
                        received.extend_from_slice(&chunk[..count]);
                        if let Some(end) = received.windows(4).position(|w| w == b"\r\n\r\n") {
                            let headers = String::from_utf8_lossy(&received[..end]);
                            let length = headers
                                .lines()
                                .find_map(|line| {
                                    let (key, value) = line.split_once(':')?;
                                    key.eq_ignore_ascii_case("content-length")
                                        .then(|| value.trim().parse::<usize>().unwrap())
                                })
                                .unwrap();
                            break (end + 4, length);
                        }
                    };
                    while received.len() < header_end + length {
                        let mut chunk = [0; 4096];
                        let count = socket.read(&mut chunk).unwrap();
                        assert_ne!(count, 0);
                        received.extend_from_slice(&chunk[..count]);
                    }
                    let headers = String::from_utf8(received[..header_end].to_vec()).unwrap();
                    assert!(headers.starts_with("POST /responses HTTP/1.1\r\n"));
                    let headers: std::collections::HashMap<_, _> = headers
                        .lines()
                        .filter_map(|line| line.split_once(':'))
                        .map(|(key, value)| (key.to_ascii_lowercase(), value.trim().to_owned()))
                        .collect();
                    assert_eq!(
                        headers.get("authorization").map(String::as_str),
                        Some("Bearer test-only-token")
                    );
                    assert_eq!(
                        headers.get("content-type").map(String::as_str),
                        Some("application/json")
                    );
                    assert_eq!(
                        headers.get("originator").map(String::as_str),
                        chatgpt.then_some(OPENAI_ORIGINATOR)
                    );
                    assert_eq!(
                        headers.get("chatgpt-account-id").map(String::as_str),
                        chatgpt.then_some("test-account")
                    );
                    let body: serde_json::Value =
                        serde_json::from_slice(&received[header_end..header_end + length]).unwrap();
                    assert_eq!(
                        body,
                        serde_json::json!({
                            "model": "test-model", "instructions": "system\n\"quoted\"",
                            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello λ"}]}],
                            "stream": chatgpt, "store": false, "reasoning": {"effort": "low"}
                        })
                    );
                    let (status, content_type, body) = if !success {
                        (
                            "403 Forbidden",
                            "application/json",
                            "{\"error\":\"test denial\"}",
                        )
                    } else if chatgpt {
                        (
                            "200 OK",
                            "text/event-stream",
                            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\ndata: [DONE]\n\n",
                        )
                    } else {
                        (
                            "200 OK",
                            "application/json",
                            "{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}]}",
                        )
                    };
                    write!(socket, "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
                });
                let sidecar = Sidecar {
                    client: reqwest::Client::builder()
                        .no_proxy()
                        .timeout(Duration::from_secs(10))
                        .build()
                        .unwrap(),
                    model: "test-model".into(),
                    max_tokens: 16,
                    backend: SidecarBackend::OpenAI,
                    provider: None,
                    reasoning_override: None,
                };
                let result = sidecar
                    .complete_openai_with_model(
                        &url,
                        "test-only-token",
                        Some("test-account"),
                        chatgpt,
                        "system\n\"quoted\"",
                        "hello λ",
                        "test-model",
                        Some("low"),
                    )
                    .await;
                server.join().unwrap();
                if success {
                    assert_eq!(result.ok().expect("successful response"), "ok");
                } else {
                    match result.unwrap_err() {
                        OpenAiSidecarError::Api { status, body } => {
                            assert_eq!(status, StatusCode::FORBIDDEN);
                            assert_eq!(body, "{\"error\":\"test denial\"}");
                        }
                        OpenAiSidecarError::Other(error) => panic!("unexpected error: {error}"),
                    }
                }
            }
        }
    }

    #[test]
    fn sidecar_model_metadata_never_infers_configured_identity() {
        assert_eq!(
            jcode_provider_core::nonempty_response_model(Some("served-snapshot")),
            Some("served-snapshot")
        );
        assert_eq!(
            jcode_provider_core::nonempty_response_model(Some(" served-snapshot ")),
            Some("served-snapshot")
        );
        for reported in [None, Some(""), Some("  ")] {
            assert_eq!(jcode_provider_core::nonempty_response_model(reported), None);
        }
        for (body, expected) in [
            (
                serde_json::json!({"model": " served-snapshot "}),
                Some("served-snapshot"),
            ),
            (serde_json::json!({"model": " "}), None),
            (serde_json::json!({"model": 42}), None),
            (serde_json::json!({}), None),
        ] {
            assert_eq!(openai_sidecar_response_model(Some(&body)), expected);
        }
        assert_eq!(openai_sidecar_response_model(None), None);
        let parsed: ClaudeMessagesResponse = serde_json::from_value(serde_json::json!({
            "model": "claude-served-snapshot", "content": []
        }))
        .unwrap();
        assert_eq!(parsed.model.as_deref(), Some("claude-served-snapshot"));
    }

    #[test]
    fn parses_openai_responses_usage_with_cached_subset() {
        let usage = serde_json::json!({
            "input_tokens": 1200,
            "input_tokens_details": {"cached_tokens": 900},
            "output_tokens": 80,
            "total_tokens": 1280
        });
        let parsed = parse_openai_usage(&usage).expect("usage parsed");
        assert_eq!(parsed.input_tokens, 1200);
        assert_eq!(parsed.output_tokens, 80);
        assert_eq!(parsed.cache_read_input_tokens, Some(900));
        assert_eq!(parsed.cache_creation_input_tokens, None);
        assert!(parse_openai_usage(&serde_json::json!({})).is_none());
    }

    #[test]
    fn sse_completed_event_exposes_response_usage() {
        let data = r#"{"type":"response.completed","response":{"model":"served-snapshot","usage":{"input_tokens":10,"output_tokens":3}}}"#;
        let event: SseEvent = serde_json::from_str(data).expect("sse event");
        assert_eq!(
            openai_sidecar_response_model(event.response.as_ref()),
            Some("served-snapshot")
        );
        let usage = event
            .response
            .as_ref()
            .and_then(|r| r.get("usage"))
            .and_then(parse_openai_usage)
            .expect("usage");
        assert_eq!(usage.input_tokens, 10);
        assert_eq!(usage.output_tokens, 3);
    }

    #[test]
    fn claude_response_usage_includes_cache_buckets() {
        let body = r#"{"content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":5,"output_tokens":2,"cache_read_input_tokens":400,"cache_creation_input_tokens":30}}"#;
        let parsed: ClaudeMessagesResponse = serde_json::from_str(body).expect("claude response");
        let usage = parsed.usage.expect("usage");
        assert_eq!(usage.input_tokens, 5);
        assert_eq!(usage.output_tokens, 2);
        assert_eq!(usage.cache_read_input_tokens, Some(400));
        assert_eq!(usage.cache_creation_input_tokens, Some(30));
    }

    struct EnvVarGuard {
        key: &'static str,
        previous: Option<OsString>,
    }

    impl EnvVarGuard {
        fn set(key: &'static str, value: impl AsRef<std::ffi::OsStr>) -> Self {
            let previous = std::env::var_os(key);
            crate::env::set_var(key, value);
            Self { key, previous }
        }
        fn set_path(key: &'static str, value: &std::path::Path) -> Self {
            let previous = jcode_env::var_os(key);
            crate::env::set_var(key, value);
            Self { key, previous }
        }

        fn unset(key: &'static str) -> Self {
            let previous = jcode_env::var_os(key);
            crate::env::remove_var(key);
            Self { key, previous }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            if let Some(previous) = &self.previous {
                crate::env::set_var(self.key, previous);
            } else {
                crate::env::remove_var(self.key);
            }
        }
    }

    #[test]
    fn test_sidecar_fast_model() {
        assert_eq!(SIDECAR_FAST_MODEL, "gpt-5.6-luna");
        assert_eq!(SIDECAR_CLAUDE_MODEL, "claude-haiku-4-5-20251001");
    }

    #[test]
    fn is_namespaced_model_recognises_openrouter_style() {
        // OpenRouter shape: `vendor/family`
        assert!(is_namespaced_model("anthropic/claude-sonnet-4"));
        assert!(is_namespaced_model("openai/gpt-5.5"));
        assert!(is_namespaced_model("google/gemini-3-flash"));
        assert!(is_namespaced_model("meta-llama/llama-3.3-70b-instruct"));

        // Direct endpoints' bare ids must NOT be considered namespaced, even
        // when they have dashes or dots.
        assert!(!is_namespaced_model("deepseek-v4-flash"));
        assert!(!is_namespaced_model("MiniMax-M3"));
        assert!(!is_namespaced_model("moonshot-v1-8k"));
        assert!(!is_namespaced_model("claude-haiku-4-5-20251001"));

        // Some direct endpoints use slashes for their own naming (Kimi).
        // We don't reject these because the endpoint check will.
        assert!(is_namespaced_model("moonshotai/kimi-k2.5"));

        // Malformed inputs
        assert!(!is_namespaced_model(""));
        assert!(!is_namespaced_model("/no-vendor"));
        assert!(!is_namespaced_model("has\\backslash/model"));
    }

    #[test]
    fn is_direct_openai_compatible_runtime_matches_known_providers() {
        // Direct OpenAI-compatible providers.
        assert!(is_direct_openai_compatible_runtime("deepseek"));
        assert!(is_direct_openai_compatible_runtime(
            "openai-compatible:deepseek"
        ));
        assert!(is_direct_openai_compatible_runtime("DEEPSEEK"));
        assert!(is_direct_openai_compatible_runtime("moonshotai"));
        assert!(is_direct_openai_compatible_runtime(
            "openai-compatible:moonshot-v1-8k"
        ));
        assert!(is_direct_openai_compatible_runtime("kimi"));
        assert!(is_direct_openai_compatible_runtime("openai-compatible"));
        assert!(is_direct_openai_compatible_runtime(
            "openai-compatible:my-custom-thing"
        ));

        // OpenRouter-shaped providers (NOT direct)
        assert!(!is_direct_openai_compatible_runtime("openrouter"));
        assert!(!is_direct_openai_compatible_runtime("anthropic"));
        assert!(!is_direct_openai_compatible_runtime("openai")); // openai proper is OAuth/API-key, not direct
        assert!(!is_direct_openai_compatible_runtime("claude"));
        assert!(!is_direct_openai_compatible_runtime("copilot"));
        assert!(!is_direct_openai_compatible_runtime("gemini"));
        assert!(!is_direct_openai_compatible_runtime("bedrock"));
        assert!(!is_direct_openai_compatible_runtime("cursor"));
    }

    #[test]
    fn provider_default_model_for_returns_known_defaults() {
        assert_eq!(
            provider_default_model_for("deepseek"),
            Some("deepseek-chat")
        );
        assert_eq!(
            provider_default_model_for("openai-compatible:deepseek"),
            Some("deepseek-chat")
        );
        assert_eq!(
            provider_default_model_for("moonshot"),
            Some("moonshot-v1-8k")
        );
        assert_eq!(provider_default_model_for("kimi"), Some("moonshot-v1-8k"));
        assert_eq!(provider_default_model_for("minimaxi"), Some("MiniMax-M3"));
        assert_eq!(
            provider_default_model_for("openai-compatible:my-random-thing"),
            None,
            "generic openai-compatible runs don't know which model works"
        );
        assert_eq!(provider_default_model_for("openrouter"), None);
        assert_eq!(provider_default_model_for("anthropic"), None);
    }

    /// Regression test for the 2026-08-14 memory incident: the sidecar was
    /// dispatching to a DeepSeek direct endpoint with an OpenRouter-style
    /// model name (`anthropic/claude-sonnet-4`), causing HTTP 400 "Model Not
    /// Exist" and `all_judges_failed` for every memory rerank.
    #[test]
    fn safe_model_for_provider_rewrites_namespaced_model_on_direct_endpoint() {
        struct StubProvider {
            name: &'static str,
            model: &'static str,
        }
        #[async_trait::async_trait]
        impl crate::provider::Provider for StubProvider {
            async fn complete(
                &self,
                _messages: &[crate::message::Message],
                _tools: &[crate::message::ToolDefinition],
                _system: &str,
                _resume_session_id: Option<&str>,
            ) -> Result<crate::provider::EventStream> {
                unreachable!("safe_model_for_provider does not call complete")
            }
            fn name(&self) -> &str {
                self.name
            }
            fn model(&self) -> String {
                self.model.to_string()
            }
            fn fork(&self) -> std::sync::Arc<dyn crate::provider::Provider> {
                std::sync::Arc::new(StubProvider {
                    name: self.name,
                    model: self.model,
                })
            }
        }

        // Bug case: DeepSeek direct provider with OpenRouter-style model.
        let buggy = StubProvider {
            name: "deepseek",
            model: "anthropic/claude-sonnet-4",
        };
        let safe = safe_model_for_provider(&buggy);
        assert_eq!(
            safe, "deepseek-chat",
            "sidecar must rewrite the OpenRouter-style model to a DeepSeek-safe default"
        );

        // Already-correct case: bare model on a direct endpoint.
        let ok = StubProvider {
            name: "deepseek",
            model: "deepseek-v4-flash",
        };
        assert_eq!(safe_model_for_provider(&ok), "deepseek-v4-flash");

        // OpenRouter-shaped namespaced model on OpenRouter — must stay.
        let or = StubProvider {
            name: "openrouter",
            model: "anthropic/claude-sonnet-4",
        };
        assert_eq!(safe_model_for_provider(&or), "anthropic/claude-sonnet-4");

        // Bare model on a non-direct provider — must stay.
        let claude = StubProvider {
            name: "claude",
            model: "claude-haiku-4-5-20251001",
        };
        assert_eq!(
            safe_model_for_provider(&claude),
            "claude-haiku-4-5-20251001"
        );
    }

    /// The actual 2026-08-14 incident: a session labelled `openrouter` (the
    /// aggregator slot) but actually pointing at a direct endpoint
    /// (`https://api.minimaxi.com/v1`). The previous fix used `provider.name()`
    /// which returned "openrouter" and so missed the rewrite. We must use
    /// `display_name()` which asks the OpenRouter runtime for its *actual*
    /// underlying profile (e.g. "MiniMax").
    #[test]
    fn safe_model_for_provider_uses_display_name_for_openrouter_slot() {
        struct OpenRouterPointingAtMiniMax {
            model: &'static str,
        }
        #[async_trait::async_trait]
        impl crate::provider::Provider for OpenRouterPointingAtMiniMax {
            async fn complete(
                &self,
                _messages: &[crate::message::Message],
                _tools: &[crate::message::ToolDefinition],
                _system: &str,
                _resume_session_id: Option<&str>,
            ) -> Result<crate::provider::EventStream> {
                unreachable!("safe_model_for_provider does not call complete")
            }
            fn name(&self) -> &str {
                "openrouter"
            }
            fn display_name(&self) -> String {
                // OpenRouter runtime reporting its actual underlying profile.
                "MiniMax".to_string()
            }
            fn model(&self) -> String {
                self.model.to_string()
            }
            fn fork(&self) -> std::sync::Arc<dyn crate::provider::Provider> {
                std::sync::Arc::new(OpenRouterPointingAtMiniMax { model: self.model })
            }
        }

        // OpenRouter slot + namespaced model + display_name="MiniMax" →
        // must rewrite to the MiniMax default. Without display_name() this
        // falls through unchanged, which is the production bug.
        let buggy = OpenRouterPointingAtMiniMax {
            model: "anthropic/claude-sonnet-4",
        };
        let safe = safe_model_for_provider(&buggy);
        assert_eq!(
            safe, "MiniMax-M3",
            "sidecar must rewrite the OpenRouter-style model using display_name() \
             (the underlying direct endpoint), not name() (the aggregator label)"
        );

        // provider_model_is_compatible must also agree.
        assert!(!Sidecar::provider_model_is_compatible(&buggy));
    }

    /// The 2026-08-14 second-pass bug: the user authenticates via the generic
    /// `openai-compatible` profile (env file `openai-compatible.env` with
    /// `OPENAI_COMPAT_API_KEY`) but routes to `https://api.minimaxi.com/v1`
    /// via `JCODE_OPENAI_COMPAT_API_BASE`. `display_name()` returns the
    /// generic "OpenAI-compatible" label and the substring table can't pick a
    /// default for that. The fix looks up the catalog by api_base so the
    /// `minimax` profile's catalog default becomes the rewrite target.
    #[test]
    fn safe_model_for_provider_rewrites_namespaced_model_via_api_base_lookup() {
        struct GenericOpenAICompatibleAtMiniMax {
            model: &'static str,
        }
        #[async_trait::async_trait]
        impl crate::provider::Provider for GenericOpenAICompatibleAtMiniMax {
            async fn complete(
                &self,
                _messages: &[crate::message::Message],
                _tools: &[crate::message::ToolDefinition],
                _system: &str,
                _resume_session_id: Option<&str>,
            ) -> Result<crate::provider::EventStream> {
                unreachable!("safe_model_for_provider does not call complete")
            }
            fn name(&self) -> &str {
                "openrouter"
            }
            fn display_name(&self) -> String {
                // Generic OpenAI-compatible profile keeps the generic label
                // even when pointing at a known vendor's endpoint.
                "OpenAI-compatible".to_string()
            }
            fn direct_openai_compatible_route_parts(&self) -> Option<(String, String, String)> {
                Some((
                    "OpenAI-compatible".to_string(),
                    "openai-compatible:openai-compatible".to_string(),
                    "https://api.minimaxi.com/v1".to_string(),
                ))
            }
            fn model(&self) -> String {
                self.model.to_string()
            }
            fn fork(&self) -> std::sync::Arc<dyn crate::provider::Provider> {
                std::sync::Arc::new(GenericOpenAICompatibleAtMiniMax { model: self.model })
            }
        }

        let buggy = GenericOpenAICompatibleAtMiniMax {
            model: "anthropic/claude-sonnet-4",
        };
        // The api_base lookup must identify the minimax profile and use a
        // MiniMax-compatible model as the rewrite target. The exact model
        // depends on whether the user's disk cache has a newer release than
        // the catalog default (`MiniMax-M2.7`); the user's actual cache
        // holds `MiniMax-M3`, so the rewrite picks whichever model is
        // strongest at runtime. Without the api_base-based fallback this
        // returned the raw namespaced model and the production HTTP 400
        // fired.
        let safe = safe_model_for_provider(&buggy);
        assert!(
            safe == "MiniMax-M2.7" || safe == "MiniMax-M3",
            "sidecar must rewrite the OpenRouter-style model via the api_base → profile \
             lookup when the runtime surface label is generic 'OpenAI-compatible' \
             (the 2026-08-14 second-pass regression); got {}",
            safe
        );
        assert!(
            !safe.contains('/'),
            "rewritten model must not be a vendor/family namespace; got {}",
            safe
        );
        assert!(!Sidecar::provider_model_is_compatible(&buggy));
    }

    /// Integration counterpart of the runtime-level test in
    /// `openrouter_tests::openrouter_openai_compatible_runtime_rewrites_namespaced_model_for_sidecar`.
    /// Constructs a real `OpenRouterProvider` with the user's production env
    /// shape (same `openai-compatible.env` + `JCODE_OPENAI_COMPAT_API_BASE` the
    /// daemon handles) and runs the sidecar's exact code path:
    /// 1. `safe_model_for_provider(&provider)` ⇒ must NOT return the raw
    ///    namespaced model.
    /// 2. `provider.model()` ⇒ must agree with the safe model (i.e. the
    ///    rewrite is consistent with what the runtime would actually send).
    /// The two assertions together prove the sidecar will not push
    /// `anthropic/claude-sonnet-4` to the api.minimaxi.com endpoint.
    #[test]
    fn safe_model_for_provider_rewrites_namespaced_model_for_real_openai_compatible_runtime() {
        let _lock = crate::storage::lock_test_env();

        // Mirror the user's production env exactly. The api base override is
        // what causes the autodetect path to land on the openai-compatible
        // profile pointing at api.minimaxi.com. The api key is read from the
        // env file the user installed under `~/.config/jcode/openai-compatible.env`.
        let _api_base = EnvVarGuard::set(
            "JCODE_OPENAI_COMPAT_API_BASE",
            "https://api.minimaxi.com/v1",
        );
        let _namespace = EnvVarGuard::set("JCODE_OPENROUTER_CACHE_NAMESPACE", "openai-compatible");

        // If the user's env file is missing (e.g. on a CI machine), skip
        // rather than failing. The test is meaningful only when the
        // production config is present.
        let api_key_path = dirs::config_dir()
            .map(|d| d.join("jcode").join("openai-compatible.env"))
            .filter(|p| p.exists());
        if api_key_path.is_none() {
            eprintln!("skipping: openai-compatible.env not present at the user's config dir");
            return;
        }

        let provider = jcode_provider_openrouter_runtime::OpenRouterProvider::new_openai_compatible_profile_runtime(
            jcode_provider_metadata::OPENAI_COMPAT_PROFILE,
        )
        .expect("construct openai-compatible runtime from the user's env");

        // Pin the runtime to the namespaced model the user accidentally had
        // active when extractions failed.
        provider
            .set_model("anthropic/claude-sonnet-4")
            .expect("set_model anthropic/claude-sonnet-4");

        // The actual sidecar rewrite path.
        let safe_model = safe_model_for_provider(&provider);
        assert!(
            !safe_model.contains('/'),
            "safe_model_for_provider must NOT return a vendor/family namespace \
             for the user's runtime; got raw={:?}",
            provider.model(),
        );
        assert!(
            safe_model == "MiniMax-M3" || safe_model == "MiniMax-M2.7",
            "safe_model_for_provider must rewrite the user's namespaced model to a \
             MiniMax-compatible default; got {:?} (raw was {:?})",
            safe_model,
            provider.model(),
        );

        // The sidecar's next step is `provider.set_model(&safe_model)`. Run
        // that and verify the provider's model is now the rewritten value
        // (the value the next API request will actually carry).
        provider
            .set_model(&safe_model)
            .expect("set_model to rewritten default");
        assert_eq!(
            provider.model(),
            safe_model,
            "after rewrite, provider.model() must reflect the rewritten model; \
             the next outbound request will use this value"
        );
    }

    /// Regression test for the 2026-08-14 second incident: the MiniMax China
    /// endpoint (`https://api.minimaxi.com/v1`) was not present in the
    /// MINIMAX_PROFILE catalog entry (only the international `minimax.io`
    /// endpoint is). When `apply_profile_key_based_endpoint_overrides`
    /// rewrites api_base for an `sk-cp-` key, the catalog-based profile
    /// lookup returned None and the rewrite silently fell through, sending
    /// `anthropic/claude-sonnet-4` to api.minimaxi.com and getting HTTP 400.
    #[test]
    fn safe_model_for_provider_rewrites_namespaced_model_for_minimax_china_endpoint() {
        struct StubProvider {
            model: &'static str,
        }
        #[async_trait::async_trait]
        impl crate::provider::Provider for StubProvider {
            async fn complete(
                &self,
                _messages: &[crate::message::Message],
                _tools: &[crate::message::ToolDefinition],
                _system: &str,
                _resume_session_id: Option<&str>,
            ) -> Result<crate::provider::EventStream> {
                unreachable!("safe_model_for_provider does not call complete")
            }
            fn name(&self) -> &str {
                "openrouter"
            }
            fn display_name(&self) -> String {
                // Generic OpenAI-compatible profile label.
                "OpenAI-compatible".to_string()
            }
            fn direct_openai_compatible_route_parts(&self) -> Option<(String, String, String)> {
                Some((
                    "OpenAI-compatible".to_string(),
                    "openai-compatible:openai-compatible".to_string(),
                    crate::provider_catalog::MINIMAX_CHINA_API_BASE.to_string(),
                ))
            }
            fn model(&self) -> String {
                self.model.to_string()
            }
            fn fork(&self) -> std::sync::Arc<dyn crate::provider::Provider> {
                std::sync::Arc::new(StubProvider { model: self.model })
            }
        }

        let buggy = StubProvider {
            model: "anthropic/claude-sonnet-4",
        };
        let safe_model = safe_model_for_provider(&buggy);
        assert_ne!(
            safe_model, "anthropic/claude-sonnet-4",
            "namespaced model on China endpoint must be rewritten"
        );
        assert!(
            safe_model == "MiniMax-M3" || safe_model.starts_with("MiniMax-M"),
            "safe_model must resolve to a MiniMax catalog default, got: {}",
            safe_model
        );
    }

    /// Regression test for the 2026-08-14 third-pass bug: the daemon's
    /// `Server::new` registers the active provider as `Arc<dyn Provider>` whose
    /// concrete type is `MultiProvider`. `MultiProvider` historically did NOT
    /// override `direct_openai_compatible_route_parts`, so vtable dispatch hit
    /// the trait's default `None` impl. That made `safe_model_for_provider`
    /// think the runtime was a non-direct aggregator and skip the api_base
    /// catalog lookup entirely — silently regressing the rewrite-gap fix on
    /// every session that goes through `MultiProvider`. The fix is the
    /// `MultiProvider::direct_openai_compatible_route_parts` override that
    /// delegates to `active_openrouter_execution_provider()`. This test
    /// exercises that override through the full sidecar path using a
    /// `MultiProvider`-shaped wrapper that mimics the production dispatch.
    #[test]
    fn safe_model_for_provider_rewrites_through_multiprovider_wrapper() {
        // Inner provider: an OpenRouterProvider-shaped stub that exposes
        // route_parts via the inherent impl (simulated by returning Some
        // through direct_openai_compatible_route_parts).
        struct Inner {
            model: &'static str,
        }
        #[async_trait::async_trait]
        impl crate::provider::Provider for Inner {
            async fn complete(
                &self,
                _messages: &[crate::message::Message],
                _tools: &[crate::message::ToolDefinition],
                _system: &str,
                _resume_session_id: Option<&str>,
            ) -> Result<crate::provider::EventStream> {
                unreachable!()
            }
            fn name(&self) -> &str {
                "openrouter"
            }
            fn display_name(&self) -> String {
                "OpenAI-compatible".to_string()
            }
            fn direct_openai_compatible_route_parts(&self) -> Option<(String, String, String)> {
                Some((
                    "OpenAI-compatible".to_string(),
                    "openai-compatible:openai-compatible".to_string(),
                    crate::provider_catalog::MINIMAX_CHINA_API_BASE.to_string(),
                ))
            }
            fn model(&self) -> String {
                self.model.to_string()
            }
            fn fork(&self) -> std::sync::Arc<dyn crate::provider::Provider> {
                std::sync::Arc::new(Inner { model: self.model })
            }
        }

        // Outer wrapper: mimics MultiProvider. Name comes back as "OpenRouter"
        // (capital R) like the real impl, and direct_openai_compatible_route_parts
        // delegates to the inner provider. Without the delegation (i.e. the
        // default `None`), this test would fail because safe_model would equal
        // the raw namespaced model.
        struct Wrapper {
            inner: std::sync::Arc<dyn crate::provider::Provider>,
        }
        #[async_trait::async_trait]
        impl crate::provider::Provider for Wrapper {
            async fn complete(
                &self,
                _messages: &[crate::message::Message],
                _tools: &[crate::message::ToolDefinition],
                _system: &str,
                _resume_session_id: Option<&str>,
            ) -> Result<crate::provider::EventStream> {
                unreachable!()
            }
            fn name(&self) -> &str {
                "OpenRouter"
            }
            fn display_name(&self) -> String {
                self.inner.display_name()
            }
            fn model(&self) -> String {
                self.inner.model()
            }
            fn direct_openai_compatible_route_parts(&self) -> Option<(String, String, String)> {
                self.inner.direct_openai_compatible_route_parts()
            }
            fn fork(&self) -> std::sync::Arc<dyn crate::provider::Provider> {
                std::sync::Arc::new(Wrapper {
                    inner: self.inner.fork(),
                })
            }
        }

        let buggy = Wrapper {
            inner: std::sync::Arc::new(Inner {
                model: "anthropic/claude-sonnet-4",
            }),
        };
        let safe_model = safe_model_for_provider(&buggy);
        assert_ne!(
            safe_model, "anthropic/claude-sonnet-4",
            "MultiProvider-style wrapper must delegate direct_openai_compatible_route_parts \
             so the sidecar can see the China endpoint and rewrite; got raw={:?}",
            safe_model
        );
        assert!(
            safe_model == "MiniMax-M3" || safe_model.starts_with("MiniMax-M"),
            "safe_model must resolve to a MiniMax catalog default, got: {}",
            safe_model
        );
    }

    /// A pure openrouter profile (no direct endpoint) should still preserve
    /// the OpenRouter-style namespace. With display_name() returning the
    /// human-facing string for a true aggregator (something like
    /// "OpenRouter"), we don't rewrite.
    #[test]
    fn safe_model_for_provider_keeps_namespaced_model_on_pure_openrouter() {
        struct PureOpenRouter {
            model: &'static str,
        }
        #[async_trait::async_trait]
        impl crate::provider::Provider for PureOpenRouter {
            async fn complete(
                &self,
                _messages: &[crate::message::Message],
                _tools: &[crate::message::ToolDefinition],
                _system: &str,
                _resume_session_id: Option<&str>,
            ) -> Result<crate::provider::EventStream> {
                unreachable!()
            }
            fn name(&self) -> &str {
                "openrouter"
            }
            fn display_name(&self) -> String {
                // True aggregator: display_name still surfaces as "OpenRouter".
                "OpenRouter".to_string()
            }
            fn model(&self) -> String {
                self.model.to_string()
            }
            fn fork(&self) -> std::sync::Arc<dyn crate::provider::Provider> {
                std::sync::Arc::new(PureOpenRouter { model: self.model })
            }
        }

        let pure = PureOpenRouter {
            model: "anthropic/claude-sonnet-4",
        };
        // Pure aggregator: keep the namespaced model.
        assert_eq!(safe_model_for_provider(&pure), "anthropic/claude-sonnet-4");
        assert!(Sidecar::provider_model_is_compatible(&pure));
    }

    #[test]
    fn provider_model_is_compatible_returns_false_for_buggy_pairs() {
        struct StubProvider {
            name: &'static str,
            model: &'static str,
        }
        #[async_trait::async_trait]
        impl crate::provider::Provider for StubProvider {
            async fn complete(
                &self,
                _messages: &[crate::message::Message],
                _tools: &[crate::message::ToolDefinition],
                _system: &str,
                _resume_session_id: Option<&str>,
            ) -> Result<crate::provider::EventStream> {
                unreachable!()
            }
            fn name(&self) -> &str {
                self.name
            }
            fn model(&self) -> String {
                self.model.to_string()
            }
            fn fork(&self) -> std::sync::Arc<dyn crate::provider::Provider> {
                std::sync::Arc::new(StubProvider {
                    name: self.name,
                    model: self.model,
                })
            }
        }

        let buggy = StubProvider {
            name: "deepseek",
            model: "anthropic/claude-sonnet-4",
        };
        assert!(!Sidecar::provider_model_is_compatible(&buggy));

        let ok = StubProvider {
            name: "deepseek",
            model: "deepseek-v4-flash",
        };
        assert!(Sidecar::provider_model_is_compatible(&ok));
    }

    /// End-to-end dispatch regression for the 2026-08-14 all_judges_failed
    /// cascade. When the live agent provider is a direct OpenAI-compatible
    /// endpoint (MiniMax) that carries an OpenRouter-style namespaced model
    /// (`anthropic/claude-sonnet-4`), the sidecar must rewrite the model to
    /// the endpoint's default BEFORE calling complete — otherwise the direct
    /// API returns HTTP 400 "unknown model" and the memory rerank decays all
    /// candidates.
    #[test]
    fn sidecar_complete_rewrites_namespaced_model_for_direct_endpoint() {
        use std::sync::{Arc, Mutex};

        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::TempDir::new().expect("create temp jcode home");
        let _home = EnvVarGuard::set_path("JCODE_HOME", temp.path());
        let _openai = EnvVarGuard::unset("OPENAI_API_KEY");

        // A stub that models a MiniMax direct endpoint misconfigured with an
        // OpenRouter-style model. It records the model actually used in
        // `complete` so the test can assert the sidecar rewrote it, and it
        // honors `set_model` (like a real provider) so the rewrite sticks.
        #[derive(Clone)]
        struct DirectEndpointStub {
            requested_model: Arc<Mutex<Vec<String>>>,
            current: Arc<Mutex<String>>,
        }
        #[async_trait::async_trait]
        impl crate::provider::Provider for DirectEndpointStub {
            async fn complete(
                &self,
                _messages: &[crate::message::Message],
                _tools: &[crate::message::ToolDefinition],
                _system: &str,
                _resume_session_id: Option<&str>,
            ) -> Result<crate::provider::EventStream> {
                let model = self.current.lock().unwrap().clone();
                self.requested_model.lock().unwrap().push(model);
                let stream = futures::stream::once(async move {
                    Ok(jcode_message_types::StreamEvent::TextDelta(
                        "ok".to_string(),
                    ))
                });
                Ok(Box::pin(stream))
            }
            fn name(&self) -> &str {
                "openrouter"
            }
            fn display_name(&self) -> String {
                // A generic OpenAI-compatible profile points at MiniMax but
                // carries the ambiguous "OpenAI-compatible" label — exactly
                // the shape that used to defeat safe_model_for_provider.
                "OpenAI-compatible".to_string()
            }
            fn direct_openai_compatible_route_parts(&self) -> Option<(String, String, String)> {
                Some((
                    "OpenAI-compatible".to_string(),
                    "openai-compatible:openai-compatible".to_string(),
                    "https://api.minimaxi.com/v1".to_string(),
                ))
            }
            fn model(&self) -> String {
                self.current.lock().unwrap().clone()
            }
            fn set_model(&self, model: &str) -> Result<()> {
                *self.current.lock().unwrap() = model.to_string();
                Ok(())
            }
            fn fork(&self) -> std::sync::Arc<dyn crate::provider::Provider> {
                std::sync::Arc::new(DirectEndpointStub {
                    requested_model: Arc::clone(&self.requested_model),
                    current: Arc::clone(&self.current),
                })
            }
        }

        let stub = DirectEndpointStub {
            requested_model: Arc::new(Mutex::new(Vec::new())),
            current: Arc::new(Mutex::new("anthropic/claude-sonnet-4".to_string())),
        };
        crate::provider::set_active_provider(Arc::new(stub.clone()));

        let sidecar = Sidecar::with_configured_model(None);
        assert_eq!(
            sidecar.backend_name(),
            "provider",
            "no OAuth creds => must route through the live agent provider"
        );

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let out = rt
            .block_on(sidecar.complete("rank these", "a\nb"))
            .expect("provider-backed completion should succeed");
        assert_eq!(out, "ok");

        // The sidecar must have called complete with a rewritten (non-namespaced)
        // model — the endpoint's default — not the misconfigured OpenRouter name.
        let requested = stub.requested_model.lock().unwrap();
        assert!(
            requested.iter().all(|m| !is_namespaced_model(m)),
            "sidecar must NOT send the OpenRouter-style model to a direct endpoint; got {:?}",
            *requested
        );
        assert!(
            !requested.is_empty(),
            "sidecar must have invoked complete at least once"
        );
    }

    #[test]
    fn sidecar_http_error_classifies_permanent_client_failures() {
        for status in [
            StatusCode::BAD_REQUEST,
            StatusCode::UNAUTHORIZED,
            StatusCode::FORBIDDEN,
            StatusCode::NOT_FOUND,
        ] {
            let error: anyhow::Error = SidecarHttpError {
                provider: "test",
                status,
                body: "failure".to_string(),
            }
            .into();
            assert_eq!(classify_error(&error), SidecarErrorKind::Permanent);
        }
    }

    #[test]
    fn sidecar_http_error_classifies_retryable_failures() {
        for status in [StatusCode::TOO_MANY_REQUESTS, StatusCode::BAD_GATEWAY] {
            let error: anyhow::Error = SidecarHttpError {
                provider: "test",
                status,
                body: "failure".to_string(),
            }
            .into();
            assert_eq!(classify_error(&error), SidecarErrorKind::Transient);
        }
        assert_eq!(
            classify_error(&anyhow::anyhow!("connection reset")),
            SidecarErrorKind::Transient
        );
    }

    #[test]
    fn test_backend_selection_prefers_openai() {
        // Make backend selection deterministic by isolating credentials.
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::TempDir::new().expect("create temp jcode home");
        let _home = EnvVarGuard::set_path("JCODE_HOME", temp.path());
        let _openai = EnvVarGuard::unset("OPENAI_API_KEY");

        // No active provider registered (so the fallback path is exercised).
        crate::provider::clear_active_provider_for_test();

        codex::upsert_account_from_tokens("openai-1", "sk-test-key-123", "", None, None)
            .expect("write OpenAI test auth");
        crate::auth::claude::upsert_account(crate::auth::claude::AnthropicAccount {
            label: "claude-1".to_string(),
            access: "claude-access".to_string(),
            refresh: "claude-refresh".to_string(),
            expires: 4_102_444_800_000,
            email: None,
            scopes: Vec::new(),
            subscription_type: None,
        })
        .expect("write Claude test auth");

        let sidecar = Sidecar::with_configured_model(None);
        assert_eq!(sidecar.backend, SidecarBackend::OpenAI);
        assert_eq!(sidecar.model, SIDECAR_OPENAI_MODEL);
        codex::set_active_account_override(None);
        crate::auth::claude::set_active_account_override(None);
        crate::provider::clear_active_provider_for_test();
    }

    #[test]
    fn test_backend_selection_prefers_active_provider_over_oauth_creds() {
        // The user's CURRENT SESSION model should win over any Codex/Claude
        // OAuth credentials that happen to be present on disk. Otherwise
        // memory extraction silently runs on a different (fast/cheap) model
        // than the one the user is paying for and seeing responses from.
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::TempDir::new().expect("create temp jcode home");
        let _home = EnvVarGuard::set_path("JCODE_HOME", temp.path());
        let _openai = EnvVarGuard::unset("OPENAI_API_KEY");

        codex::upsert_account_from_tokens("openai-1", "sk-test-key-123", "", None, None)
            .expect("write OpenAI test auth");
        crate::auth::claude::upsert_account(crate::auth::claude::AnthropicAccount {
            label: "claude-1".to_string(),
            access: "claude-access".to_string(),
            refresh: "claude-refresh".to_string(),
            expires: 4_102_444_800_000,
            email: None,
            scopes: Vec::new(),
            subscription_type: None,
        })
        .expect("write Claude test auth");

        // Register an active provider (simulates the user's session being on
        // a non-OpenAI/Claude provider like OpenRouter/Gemini/Copilot).
        let stub = SimpleProviderStub {
            name: "openrouter",
            model: "anthropic/claude-sonnet-4",
        };
        crate::provider::set_active_provider(std::sync::Arc::new(stub));

        let sidecar = Sidecar::with_configured_model(None);
        assert_eq!(
            sidecar.backend,
            SidecarBackend::Provider,
            "with an active session provider, sidecar must dispatch through it \
             even when Codex/Claude OAuth creds exist"
        );
        assert_eq!(sidecar.model, "anthropic/claude-sonnet-4");

        codex::set_active_account_override(None);
        crate::auth::claude::set_active_account_override(None);
        crate::provider::clear_active_provider_for_test();
    }

    #[test]
    fn test_backend_selection_uses_claude_oauth_when_no_provider() {
        // Without an active provider, the dedicated Claude fast/cheap path
        // must remain available as a fallback so credentials-only logins
        // still get a working sidecar.
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::TempDir::new().expect("create temp jcode home");
        let _home = EnvVarGuard::set_path("JCODE_HOME", temp.path());
        let _openai = EnvVarGuard::unset("OPENAI_API_KEY");

        crate::provider::clear_active_provider_for_test();

        crate::auth::claude::upsert_account(crate::auth::claude::AnthropicAccount {
            label: "claude-1".to_string(),
            access: "claude-access".to_string(),
            refresh: "claude-refresh".to_string(),
            expires: 4_102_444_800_000,
            email: None,
            scopes: Vec::new(),
            subscription_type: None,
        })
        .expect("write Claude test auth");

        let sidecar = Sidecar::with_configured_model(None);
        assert_eq!(sidecar.backend, SidecarBackend::Claude);
        assert_eq!(sidecar.model, SIDECAR_CLAUDE_MODEL);
        crate::auth::claude::set_active_account_override(None);
        crate::provider::clear_active_provider_for_test();
    }

    #[test]
    fn test_backend_selection_memory_model_override_beats_session_provider() {
        // `agents.memory_model` is the documented opt-in to force a dedicated
        // fast/cheap path even when a session provider is registered. This
        // verifies the override still works after the priority flip.
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::TempDir::new().expect("create temp jcode home");
        let _home = EnvVarGuard::set_path("JCODE_HOME", temp.path());
        let _openai = EnvVarGuard::unset("OPENAI_API_KEY");

        let stub = SimpleProviderStub {
            name: "openrouter",
            model: "anthropic/claude-sonnet-4",
        };
        crate::provider::set_active_provider(std::sync::Arc::new(stub));

        let sidecar = Sidecar::with_configured_model(Some(SIDECAR_OPENAI_MODEL.to_string()));
        assert_eq!(
            sidecar.backend,
            SidecarBackend::OpenAI,
            "agents.memory_model = 'gpt-5.6-luna' must force the OpenAI fast path \
             even when a session provider is registered"
        );
        assert_eq!(sidecar.model, SIDECAR_OPENAI_MODEL);
        crate::provider::clear_active_provider_for_test();
    }

    #[derive(Clone)]
    struct SimpleProviderStub {
        name: &'static str,
        model: &'static str,
    }

    #[async_trait::async_trait]
    impl crate::provider::Provider for SimpleProviderStub {
        async fn complete(
            &self,
            _messages: &[crate::message::Message],
            _tools: &[crate::message::ToolDefinition],
            _system: &str,
            _resume_session_id: Option<&str>,
        ) -> Result<crate::provider::EventStream> {
            let stream = futures::stream::once(async move {
                Ok(jcode_message_types::StreamEvent::TextDelta(
                    "ok".to_string(),
                ))
            });
            Ok(Box::pin(stream))
        }
        fn name(&self) -> &str {
            self.name
        }
        fn display_name(&self) -> String {
            self.name.to_string()
        }
        fn model(&self) -> String {
            self.model.to_string()
        }
        fn set_model(&self, _model: &str) -> Result<()> {
            Ok(())
        }
        fn fork(&self) -> std::sync::Arc<dyn crate::provider::Provider> {
            std::sync::Arc::new(self.clone())
        }
    }

    #[test]
    fn test_chatgpt_oauth_uses_luna_with_no_reasoning_when_available() {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::TempDir::new().expect("create temp jcode home");
        let _home = EnvVarGuard::set_path("JCODE_HOME", temp.path());
        codex::set_active_account_override(Some("openai-1".to_string()));
        crate::provider::clear_all_model_unavailability_for_account();
        crate::provider::populate_account_models(vec![
            SIDECAR_OPENAI_MODEL.to_string(),
            SIDECAR_OPENAI_OAUTH_FALLBACK_MODEL.to_string(),
        ]);

        let (model, reasoning) = resolve_openai_request_model(SIDECAR_OPENAI_MODEL, true);
        assert_eq!(model, SIDECAR_OPENAI_MODEL);
        assert_eq!(reasoning, Some(SIDECAR_OPENAI_REASONING));

        codex::set_active_account_override(None);
    }

    #[test]
    fn test_chatgpt_oauth_falls_back_to_gpt_5_4_low_when_luna_unavailable() {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::TempDir::new().expect("create temp jcode home");
        let _home = EnvVarGuard::set_path("JCODE_HOME", temp.path());
        codex::set_active_account_override(Some("openai-1".to_string()));
        crate::provider::clear_all_model_unavailability_for_account();
        crate::provider::populate_account_models(vec![
            SIDECAR_OPENAI_OAUTH_FALLBACK_MODEL.to_string(),
        ]);

        let (model, reasoning) = resolve_openai_request_model(SIDECAR_OPENAI_MODEL, true);
        assert_eq!(model, SIDECAR_OPENAI_OAUTH_FALLBACK_MODEL);
        assert_eq!(reasoning, Some(SIDECAR_OPENAI_OAUTH_FALLBACK_REASONING));

        codex::set_active_account_override(None);
    }

    #[test]
    fn test_build_openai_request_uses_configured_default_and_fallback_reasoning() {
        let request = build_openai_request(
            SIDECAR_OPENAI_OAUTH_FALLBACK_MODEL,
            "system",
            "hello",
            true,
            Some(SIDECAR_OPENAI_OAUTH_FALLBACK_REASONING),
        );
        assert_eq!(request["model"], SIDECAR_OPENAI_OAUTH_FALLBACK_MODEL);
        assert_eq!(
            request["reasoning"],
            serde_json::json!({"effort": SIDECAR_OPENAI_OAUTH_FALLBACK_REASONING})
        );

        let luna_request = build_openai_request(
            SIDECAR_OPENAI_MODEL,
            "system",
            "hello",
            true,
            Some(SIDECAR_OPENAI_REASONING),
        );
        assert_eq!(luna_request["model"], SIDECAR_OPENAI_MODEL);
        assert_eq!(
            luna_request["reasoning"],
            serde_json::json!({"effort": SIDECAR_OPENAI_REASONING})
        );
    }

    #[test]
    fn test_openai_api_key_mode_uses_luna_with_no_reasoning() {
        let (model, reasoning) = resolve_openai_request_model(SIDECAR_OPENAI_MODEL, false);
        assert_eq!(model, SIDECAR_OPENAI_MODEL);
        assert_eq!(reasoning, Some(SIDECAR_OPENAI_REASONING));
    }

    // ---- Provider-backed sidecar (works on ALL providers) -------------------

    /// Minimal provider stub that echoes a fixed reply for `complete`, so the
    /// default `complete_simple` path the sidecar uses can be exercised without
    /// network access. Stands in for any of the 8 real providers.
    struct StubProvider {
        name: &'static str,
        reply: String,
    }

    #[async_trait::async_trait]
    impl crate::provider::Provider for StubProvider {
        async fn complete(
            &self,
            _messages: &[crate::message::Message],
            _tools: &[crate::message::ToolDefinition],
            _system: &str,
            _resume_session_id: Option<&str>,
        ) -> Result<crate::provider::EventStream> {
            let reply = self.reply.clone();
            let stream = futures::stream::once(async move {
                Ok(jcode_message_types::StreamEvent::TextDelta(reply))
            });
            Ok(Box::pin(stream))
        }

        fn name(&self) -> &str {
            self.name
        }

        fn model(&self) -> String {
            format!("{}-model", self.name)
        }

        fn fork(&self) -> std::sync::Arc<dyn crate::provider::Provider> {
            std::sync::Arc::new(StubProvider {
                name: self.name,
                reply: self.reply.clone(),
            })
        }
    }

    /// Stub that records the model it was switched to.
    struct SwitchableProvider(std::sync::Mutex<String>);

    #[async_trait::async_trait]
    impl crate::provider::Provider for SwitchableProvider {
        async fn complete(
            &self,
            _messages: &[crate::message::Message],
            _tools: &[crate::message::ToolDefinition],
            _system: &str,
            _resume_session_id: Option<&str>,
        ) -> Result<crate::provider::EventStream> {
            anyhow::bail!("no network in tests")
        }

        fn name(&self) -> &str {
            "switchable"
        }

        fn model(&self) -> String {
            self.0.lock().unwrap().clone()
        }

        fn set_model(&self, model: &str) -> Result<()> {
            *self.0.lock().unwrap() = model.to_string();
            Ok(())
        }

        fn fork(&self) -> std::sync::Arc<dyn crate::provider::Provider> {
            std::sync::Arc::new(SwitchableProvider(std::sync::Mutex::new(self.model())))
        }
    }

    /// The local TUI end-of-session path builds its sidecar with
    /// `for_session`, so a session's `/agents memory` choice must win over the
    /// global default there too.
    #[test]
    fn session_sidecar_uses_session_memory_model_override() {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::TempDir::new().expect("create temp jcode home");
        let _home = EnvVarGuard::set_path("JCODE_HOME", temp.path());
        std::fs::write(
            temp.path().join("config.toml"),
            "[agents]\nmemory_model = \"global-memory-model\"\n",
        )
        .unwrap();
        crate::provider::set_active_provider(std::sync::Arc::new(SwitchableProvider(
            std::sync::Mutex::new("coordinator-model".into()),
        )));
        let mut session =
            crate::session::Session::create_with_id("sidecar_memory".into(), None, None);
        session.save_prepared().unwrap();
        session
            .set_agent_model_override("memory", Some("session-memory-model".into()))
            .unwrap();
        assert_eq!(
            Sidecar::for_session(&session).model_name(),
            "session-memory-model"
        );
        session.set_agent_model_override("memory", None).unwrap();
        assert_eq!(
            Sidecar::for_session(&session).model_name(),
            "global-memory-model"
        );
    }

    /// With NO OpenAI/Claude credentials, the sidecar must select the live
    /// agent provider (the universal path) instead of failing. This is the core
    /// guarantee that memory features work on every provider, not just two.
    #[test]
    fn sidecar_uses_active_provider_when_no_oauth_creds() {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::TempDir::new().expect("create temp jcode home");
        let _home = EnvVarGuard::set_path("JCODE_HOME", temp.path());
        let _openai = EnvVarGuard::unset("OPENAI_API_KEY");

        // Simulate running on a non-OpenAI/Claude provider (e.g. Gemini).
        crate::provider::set_active_provider(std::sync::Arc::new(StubProvider {
            name: "gemini",
            reply: "[2,1]".to_string(),
        }));

        let sidecar = Sidecar::with_configured_model(None);
        assert_eq!(
            sidecar.backend_name(),
            "provider",
            "with no OAuth creds, the sidecar must route through the active provider"
        );

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let out = rt
            .block_on(sidecar.complete("rank these", "1. a\n2. b"))
            .expect("provider-backed completion should succeed");
        assert_eq!(out, "[2,1]", "sidecar must return the provider's text");
    }

    #[test]
    fn provider_sidecar_keeps_the_route_selected_at_construction() {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::TempDir::new().expect("create temp jcode home");
        let _home = EnvVarGuard::set_path("JCODE_HOME", temp.path());
        let _openai = EnvVarGuard::unset("OPENAI_API_KEY");

        crate::provider::set_active_provider(std::sync::Arc::new(StubProvider {
            name: "configured-profile",
            reply: "configured-profile-response".to_string(),
        }));
        let sidecar = Sidecar::with_configured_model(None);

        // Model switches and catalog refreshes can replace the process-global
        // provider while a background memory request is queued. Dispatch must
        // still use the exact profile fork selected above.
        crate::provider::set_active_provider(std::sync::Arc::new(StubProvider {
            name: "fallback-route",
            reply: "wrong-fallback-response".to_string(),
        }));

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let out = rt
            .block_on(sidecar.complete("extract memories", "conversation"))
            .expect("provider-backed completion should retain its route");

        assert_eq!(sidecar.model_name(), "configured-profile-model");
        assert_eq!(out, "configured-profile-response");
    }

    /// Every provider jcode supports should drive the sidecar end-to-end via the
    /// universal `complete_simple` path. We iterate over each provider label to
    /// make the "works for ALL providers" guarantee explicit and regression-proof.
    #[test]
    fn sidecar_provider_path_works_for_all_providers() {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::TempDir::new().expect("create temp jcode home");
        let _home = EnvVarGuard::set_path("JCODE_HOME", temp.path());
        let _openai = EnvVarGuard::unset("OPENAI_API_KEY");

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        for provider in [
            "claude",
            "openai",
            "copilot",
            "antigravity",
            "gemini",
            "cursor",
            "bedrock",
            "openrouter",
        ] {
            crate::provider::set_active_provider(std::sync::Arc::new(StubProvider {
                name: provider,
                reply: "[1]".to_string(),
            }));
            let sidecar = Sidecar::with_configured_model(None);
            assert_eq!(
                sidecar.backend_name(),
                "provider",
                "{provider}: sidecar should use the provider path with no OAuth creds"
            );
            let out = rt
                .block_on(sidecar.complete("sys", "user"))
                .unwrap_or_else(|e| panic!("{provider}: provider-backed completion failed: {e}"));
            assert_eq!(out, "[1]", "{provider}: sidecar must echo provider output");
        }
    }

    #[test]
    fn test_is_anthropic_oauth_forbidden() {
        // The exact error string the sidecar surfaces from a forbidden OAuth org.
        let forbidden = anyhow::anyhow!(
            "Claude API error (403 Forbidden): {{\"type\":\"error\",\"error\":{{\"type\":\"permission_error\",\"message\":\"OAuth authentication is currently not allowed for this organization.\"}}}}"
        );
        assert!(is_anthropic_oauth_forbidden(&forbidden));

        // Unrelated failures must NOT trigger the API-key fallback.
        assert!(!is_anthropic_oauth_forbidden(&anyhow::anyhow!(
            "Claude API error (401 Unauthorized): bad token"
        )));
        assert!(!is_anthropic_oauth_forbidden(&anyhow::anyhow!(
            "Failed to send request to Claude API"
        )));
        // A 403 from a permission_error (the organization gate) still counts even
        // if the human-readable message phrasing changes slightly.
        assert!(is_anthropic_oauth_forbidden(&anyhow::anyhow!(
            "Claude API error (403 Forbidden): {{\"error\":{{\"type\":\"permission_error\"}}}}"
        )));
    }

    #[test]
    fn claude_serialized_builder_body_survives_request_drop() {
        for oauth in [false, true] {
            for system in ["", "be terse λ"] {
                let request = ClaudeMessagesRequest {
                    model: "test-claude",
                    max_tokens: 42,
                    system: if oauth {
                        build_claude_system_param(system)
                    } else {
                        build_claude_api_key_system_param(system)
                    },
                    messages: vec![ClaudeMessage {
                        role: "user",
                        content: "hello\n\"world\"",
                    }],
                };
                let builder = reqwest::Client::new()
                    .post("http://127.0.0.1/unused")
                    .json(&request);
                drop(request);
                let built = builder.build().unwrap();
                let actual: serde_json::Value =
                    serde_json::from_slice(built.body().unwrap().as_bytes().unwrap()).unwrap();
                let mut expected = serde_json::json!({
                    "model": "test-claude", "max_tokens": 42,
                    "messages": [{"role": "user", "content": "hello\n\"world\""}]
                });
                let mut blocks = Vec::new();
                if oauth {
                    blocks.push(
                        serde_json::json!({"type": "text", "text": CLAUDE_OAUTH_BILLING_BLOCK}),
                    );
                }
                if !system.is_empty() {
                    blocks.push(serde_json::json!({"type": "text", "text": system}));
                }
                if !blocks.is_empty() {
                    expected["system"] = serde_json::json!(blocks);
                }
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn test_build_claude_api_key_system_param_omits_identity_spoof() {
        // API-key path carries no OAuth billing block.
        let none = build_claude_api_key_system_param("");
        assert!(none.is_none(), "empty system => no system param");

        let ClaudeApiSystem::Blocks(blocks) =
            build_claude_api_key_system_param("be terse").expect("system present");
        assert_eq!(blocks.len(), 1, "only the caller's system prompt is sent");
        assert_eq!(blocks[0].text, "be terse");

        // The OAuth builder adds only the billing block, no identity sentence.
        let ClaudeApiSystem::Blocks(oauth_blocks) =
            build_claude_system_param("be terse").expect("oauth system present");
        assert_eq!(oauth_blocks.len(), 2);
        assert_eq!(oauth_blocks[0].text, CLAUDE_OAUTH_BILLING_BLOCK);
        assert_eq!(oauth_blocks[1].text, "be terse");
        assert!(
            !oauth_blocks
                .iter()
                .any(|b| b.text.contains("You are Claude Code") || b.text.contains("Agent SDK")),
            "oauth path must not inject a Claude identity sentence"
        );
    }

    #[test]
    fn test_anthropic_sidecar_prefers_api_key_respects_pinned_mode() {
        // Pinning the runtime to API-key mode must make the sidecar prefer the key.
        let _g =
            EnvVarGuard::set_path("JCODE_RUNTIME_PROVIDER", std::path::Path::new("claude-api"));
        assert!(
            anthropic_sidecar_prefers_api_key(),
            "claude-api runtime => prefer API key"
        );

        // Pinning to OAuth mode must NOT prefer the key.
        let _g2 = EnvVarGuard::set_path("JCODE_RUNTIME_PROVIDER", std::path::Path::new("claude"));
        assert!(
            !anthropic_sidecar_prefers_api_key(),
            "claude (oauth) runtime => do not force API key"
        );
    }

    #[test]
    fn parses_structured_extraction_line() {
        let parsed = parse_extracted_line(
            r#"{"type":"contract","content":"GET /api/task returns tasks","trust":"high","locator":"api.md:12","properties":{"status":200}}"#,
        )
        .expect("structured line");
        assert_eq!(parsed.category, "contract");
        assert_eq!(parsed.trust, "high");
        assert_eq!(parsed.locator.as_deref(), Some("api.md:12"));
        assert_eq!(
            parsed.properties.get("status"),
            Some(&serde_json::json!(200))
        );
    }

    #[test]
    fn parses_legacy_pipe_extraction_line() {
        let parsed =
            parse_extracted_line("process_rule|Always run the formatter|medium").expect("legacy");
        assert_eq!(parsed.category, "process_rule");
        assert_eq!(parsed.content, "Always run the formatter");
        assert_eq!(parsed.trust, "medium");
        assert!(parsed.locator.is_none());
        assert!(parsed.properties.is_empty());
    }

    #[test]
    fn rejects_malformed_extraction_lines() {
        assert!(parse_extracted_line("").is_none());
        assert!(parse_extracted_line("{not json}").is_none());
        assert!(parse_extracted_line("process_rule|missing trust").is_none());
    }

    #[test]
    fn parses_ontology_patch_responses() {
        assert!(parse_ontology_patch_response("").is_none());
        assert!(parse_ontology_patch_response("NONE").is_none());
        let patch = parse_ontology_patch_response(
            r#"{"base_version":3,"rationale":"shorter ttl","evidence":["mem_1"],"ops":[{"op":"update_type","id":"fact","patch":{"ttl_days":45.0}}]}"#,
        )
        .expect("plain patch");
        assert_eq!(patch.base_version, 3);
        assert_eq!(patch.ops.len(), 1);
        let wrapped = parse_ontology_patch_response(
            "Here is my proposal:\n{\"base_version\":3,\"ops\":[]}\nThanks.",
        )
        .expect("wrapped patch");
        assert_eq!(wrapped.base_version, 3);
    }

    #[test]
    fn extraction_catalog_includes_project_types() {
        let mut ontology = jcode_memory_types::ontology::default_ontology();
        ontology.types.insert(
            "acme.flow".to_string(),
            OntologyType::new("acme.flow", "Invoice flow")
                .with_parent("contract")
                .with_description("Invoice\ngeneration and settlement"),
        );
        ontology.types.insert(
            "acme.hidden".to_string(),
            OntologyType {
                present_in_prompt: false,
                ..OntologyType::new("acme.hidden", "Hidden")
            },
        );

        let additional = additional_extraction_types(&ontology);
        assert!(additional.iter().any(|type_def| type_def.id == "acme.flow"));
        assert!(
            !additional
                .iter()
                .any(|type_def| type_def.id == "acme.hidden"),
            "prompt-hidden types stay out of extraction"
        );
        assert!(
            !additional.iter().any(|type_def| type_def.id == "contract"),
            "core types keep their static instructions"
        );
        assert_eq!(
            single_line("Invoice\ngeneration and settlement", 80),
            "Invoice generation and settlement"
        );
    }
}
