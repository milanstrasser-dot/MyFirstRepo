use anyhow::{Context, Result};

#[derive(Clone)]
pub struct Config {
    pub api_key: String,
    pub base_url: String,
    pub model: String,
}

impl Config {
    /// Reihenfolge: CLI-Argument > Umgebungsvariable > Default
    pub fn from_args(
        api_key: Option<String>,
        base_url: Option<String>,
        model: Option<String>,
    ) -> Result<Self> {
        let api_key = api_key
            .or_else(|| std::env::var("OPENAI_API_KEY").ok())
            .filter(|s| !s.trim().is_empty())
            .context(
                "Kein API-Key gefunden. Setze die Umgebungsvariable OPENAI_API_KEY \
                 oder übergebe --api-key.",
            )?;

        let base_url = base_url
            .or_else(|| std::env::var("OPENAI_BASE_URL").ok())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "https://api.openai.com/v1".to_string());

        let model = model
            .or_else(|| std::env::var("OPENAI_MODEL").ok())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "gpt-4o-mini".to_string());

        Ok(Self {
            api_key,
            base_url: base_url.trim_end_matches('/').to_string(),
            model,
        })
    }
}