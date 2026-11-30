//! Default provider and model definitions

use std::collections::HashMap;

use super::types::{ModelInfo, ProviderApiType, ProviderConfig};

/// Build a `ProviderConfig` with optional base URL and env var
fn provider(
    api_type: ProviderApiType,
    base_url: Option<&str>,
    api_key_env: Option<&str>,
) -> ProviderConfig {
    ProviderConfig {
        api_type,
        base_url: base_url.map(String::from),
        api_key_env: api_key_env.map(String::from),
        api_key: None,
    }
}

/// Get the default provider configurations
#[must_use]
pub fn default_providers() -> HashMap<String, ProviderConfig> {
    HashMap::from([
        (
            "anthropic".into(),
            provider(ProviderApiType::Anthropic, None, Some("ANTHROPIC_API_KEY")),
        ),
        (
            "openai".into(),
            provider(ProviderApiType::OpenAi, None, Some("OPENAI_API_KEY")),
        ),
        (
            "ollama".into(),
            provider(
                ProviderApiType::OpenAi,
                Some("http://localhost:11434/v1"),
                None,
            ),
        ),
        (
            "lmstudio".into(),
            provider(
                ProviderApiType::OpenAi,
                Some("http://localhost:1234/v1"),
                None,
            ),
        ),
        (
            "groq".into(),
            provider(ProviderApiType::Groq, None, Some("GROQ_API_KEY")),
        ),
        (
            "google".into(),
            provider(ProviderApiType::Google, None, Some("GOOGLE_API_KEY")),
        ),
        (
            "mistral".into(),
            provider(ProviderApiType::Mistral, None, Some("MISTRAL_API_KEY")),
        ),
        (
            "openrouter".into(),
            provider(
                ProviderApiType::OpenAi,
                Some("https://openrouter.ai/api/v1"),
                Some("OPENROUTER_API_KEY"),
            ),
        ),
        (
            "together".into(),
            provider(
                ProviderApiType::OpenAi,
                Some("https://api.together.xyz/v1"),
                Some("TOGETHER_API_KEY"),
            ),
        ),
        (
            "kimi".into(),
            provider(
                ProviderApiType::OpenAi,
                Some("https://api.moonshot.cn/v1"),
                Some("MOONSHOT_API_KEY"),
            ),
        ),
        (
            "synapse".into(),
            provider(
                ProviderApiType::Synapse,
                Some("https://gateway.synapse.omni.dev"),
                Some("SYNAPSE_API_KEY"),
            ),
        ),
    ])
}

/// Get the default model definitions
#[must_use]
pub fn default_models() -> Vec<ModelInfo> {
    vec![
        // Anthropic
        ModelInfo {
            id: "claude-sonnet-5-5".to_string(),
            provider: "anthropic".to_string(),
        },
        ModelInfo {
            id: "claude-opus-5-5".to_string(),
            provider: "anthropic".to_string(),
        },
        ModelInfo {
            id: "claude-haiku-5-5".to_string(),
            provider: "anthropic".to_string(),
        },
        // OpenAI
        // gpt-4-turbo and o1 retired 2026-10-23 for gpt-5.6-sol, gpt-3.5-turbo and
        // o1-mini (via o4-mini) for gpt-5.6-terra, see
        // https://developers.openai.com/api/docs/deprecations
        ModelInfo {
            id: "gpt-4o".to_string(),
            provider: "openai".to_string(),
        },
        ModelInfo {
            id: "gpt-5.6-sol".to_string(),
            provider: "openai".to_string(),
        },
        ModelInfo {
            id: "gpt-5.6-terra".to_string(),
            provider: "openai".to_string(),
        },
        // Groq (fast inference)
        ModelInfo {
            id: "llama-3.3-70b-versatile".to_string(),
            provider: "groq".to_string(),
        },
        ModelInfo {
            id: "llama-3.1-8b-instant".to_string(),
            provider: "groq".to_string(),
        },
        ModelInfo {
            id: "mixtral-8x7b-32768".to_string(),
            provider: "groq".to_string(),
        },
        // Google
        // gemini-2.0-flash retired 2026-06-01 for gemini-3.6-flash, gemini-1.5-pro
        // for gemini-3.8-flash, see https://aistudio.google.com/docs/deprecations
        ModelInfo {
            id: "gemini-3.6-flash".to_string(),
            provider: "google".to_string(),
        },
        ModelInfo {
            id: "gemini-3.8-flash".to_string(),
            provider: "google".to_string(),
        },
        // Mistral
        ModelInfo {
            id: "mistral-large-latest".to_string(),
            provider: "mistral".to_string(),
        },
        ModelInfo {
            id: "codestral-latest".to_string(),
            provider: "mistral".to_string(),
        },
        // Together
        ModelInfo {
            id: "meta-llama/Llama-3.3-70B-Instruct-Turbo".to_string(),
            provider: "together".to_string(),
        },
        ModelInfo {
            id: "Qwen/Qwen2.5-Coder-32B-Instruct".to_string(),
            provider: "together".to_string(),
        },
        // Kimi (Moonshot AI)
        ModelInfo {
            id: "kimi-k2.5".to_string(),
            provider: "kimi".to_string(),
        },
        ModelInfo {
            id: "moonshot-v1-128k".to_string(),
            provider: "kimi".to_string(),
        },
        ModelInfo {
            id: "moonshot-v1-32k".to_string(),
            provider: "kimi".to_string(),
        },
    ]
}

/// Detect provider by model ID prefix
///
/// Returns the provider name if the model ID matches a known prefix pattern
#[must_use]
pub fn detect_provider_by_prefix(model_id: &str) -> Option<&'static str> {
    let lower = model_id.to_lowercase();

    if lower.starts_with("claude") {
        Some("anthropic")
    } else if lower.starts_with("gpt") || lower.starts_with("o1") {
        Some("openai")
    } else if lower.starts_with("kimi") || lower.starts_with("moonshot") {
        Some("kimi")
    } else if lower.starts_with("gemini") {
        Some("google")
    } else if lower.starts_with("llama") || lower.starts_with("mixtral") {
        Some("groq")
    } else if lower.starts_with("mistral") || lower.starts_with("codestral") {
        Some("mistral")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_providers_has_expected_count() {
        let providers = default_providers();
        assert_eq!(providers.len(), 11);
    }

    #[test]
    fn default_providers_has_all_entries() {
        let providers = default_providers();
        let expected = [
            "anthropic",
            "openai",
            "ollama",
            "lmstudio",
            "groq",
            "google",
            "mistral",
            "openrouter",
            "together",
            "kimi",
            "synapse",
        ];
        for name in &expected {
            assert!(providers.contains_key(*name), "missing provider: {name}");
        }
    }

    #[test]
    fn default_models_count() {
        let models = default_models();
        assert_eq!(models.len(), 18);
    }

    #[test]
    fn default_anthropic_models_are_current() {
        let anthropic: Vec<String> = default_models()
            .into_iter()
            .filter(|m| m.provider == "anthropic")
            .map(|m| m.id)
            .collect();
        assert_eq!(
            anthropic,
            ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"]
        );
    }

    #[test]
    fn default_models_skip_retired_ids() {
        let retired = [
            "gpt-4",
            "gpt-4-turbo",
            "gpt-3.5-turbo",
            "o1",
            "o1-mini",
            "o1-pro",
            "o3-mini",
            "o4-mini",
            "gemini-2.0-flash",
            "gemini-1.5-pro",
            "gemini-1.5-flash",
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "claude-sonnet-4-20250514",
            "claude-opus-4-20250514",
            "claude-3-5-haiku-20241022",
        ];
        for model in default_models() {
            assert!(
                !retired.contains(&model.id.as_str()),
                "retired model in defaults: {}",
                model.id
            );
        }
    }

    #[test]
    fn default_openai_and_google_models_are_current() {
        let ids = |provider: &str| -> Vec<String> {
            default_models()
                .into_iter()
                .filter(|m| m.provider == provider)
                .map(|m| m.id)
                .collect()
        };
        assert_eq!(ids("openai"), ["gpt-4o", "gpt-5.6-sol", "gpt-5.6-terra"]);
        assert_eq!(ids("google"), ["gemini-3.6-flash", "gemini-3.8-flash"]);
    }

    #[test]
    fn detect_provider_by_prefix_known() {
        assert_eq!(
            detect_provider_by_prefix("claude-sonnet-4"),
            Some("anthropic")
        );
        assert_eq!(detect_provider_by_prefix("gpt-4o"), Some("openai"));
        assert_eq!(detect_provider_by_prefix("gpt-5.6-terra"), Some("openai"));
        assert_eq!(detect_provider_by_prefix("kimi-k2.5"), Some("kimi"));
        assert_eq!(detect_provider_by_prefix("moonshot-v1"), Some("kimi"));
        assert_eq!(
            detect_provider_by_prefix("gemini-3.6-flash"),
            Some("google")
        );
        assert_eq!(detect_provider_by_prefix("llama-3.3-70b"), Some("groq"));
        assert_eq!(detect_provider_by_prefix("mixtral-8x7b"), Some("groq"));
        assert_eq!(detect_provider_by_prefix("mistral-large"), Some("mistral"));
        assert_eq!(
            detect_provider_by_prefix("codestral-latest"),
            Some("mistral")
        );
    }

    #[test]
    fn detect_provider_by_prefix_case_insensitive() {
        assert_eq!(
            detect_provider_by_prefix("CLAUDE-SONNET"),
            Some("anthropic")
        );
        assert_eq!(detect_provider_by_prefix("GPT-4o"), Some("openai"));
        assert_eq!(detect_provider_by_prefix("KIMI-K2.5"), Some("kimi"));
    }

    #[test]
    fn detect_provider_by_prefix_unknown() {
        assert_eq!(detect_provider_by_prefix("unknown-model"), None);
        assert_eq!(detect_provider_by_prefix(""), None);
    }
}
