use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::ModelProfile;

/// Ein Content-Teil in einer Nachricht.
/// OpenAI-Format: entweder Text oder ein Bild (data-URL).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageUrl {
    pub url: String,
}

/// Eine Chat-Nachricht im OpenAI-Format.
/// `content` kann ein einfacher String (Text) oder ein Array von ContentParts
/// (Text + Bilder) sein — das OpenAI-Format erlaubt beides.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    /// "system" | "user" | "assistant" | "tool"
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<MessageContent>,
    /// Gefüllt, wenn das Modell ein Tool aufrufen will
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Bei Tool-Nachrichten: welche Anfrage dies beantwortet
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// Entweder ein einfacher Text-String oder ein Array von Content-Teilen.
/// Serialisiert als String oder als Array (OpenAI-Format).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    /// Extrahiert den reinen Text aus dem Content (für die TUI-Anzeige).
    pub fn as_text(&self) -> String {
        match self {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Parts(parts) => parts
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text { text } => Some(text.as_str()),
                    ContentPart::ImageUrl { .. } => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

impl Message {
    pub fn system(text: &str) -> Self {
        Self {
            role: "system".into(),
            content: Some(MessageContent::Text(text.into())),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user(text: &str) -> Self {
        Self {
            role: "user".into(),
            content: Some(MessageContent::Text(text.into())),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// User-Nachricht mit Text + Bild (data-URL). Für Vision-Modelle.
    pub fn user_with_image(text: &str, image_data_url: &str) -> Self {
        Self {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text { text: text.into() },
                ContentPart::ImageUrl {
                    image_url: ImageUrl { url: image_data_url.into() },
                },
            ])),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn tool(call_id: &str, content: String) -> Self {
        Self {
            role: "tool".into(),
            content: Some(MessageContent::Text(content)),
            tool_calls: None,
            tool_call_id: Some(call_id.into()),
        }
    }

    /// Tool-Nachricht mit Text + Bild (data-URL). Für Vision-Modelle.
    pub fn tool_with_image(call_id: &str, text: &str, image_data_url: &str) -> Self {
        Self {
            role: "tool".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text { text: text.into() },
                ContentPart::ImageUrl {
                    image_url: ImageUrl { url: image_data_url.into() },
                },
            ])),
            tool_calls: None,
            tool_call_id: Some(call_id.into()),
        }
    }

    /// Extrahiert den reinen Text aus dem Content (für die TUI-Anzeige).
    pub fn text(&self) -> String {
        self.content.as_ref().map(|c| c.as_text()).unwrap_or_default()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    /// JSON als String, z.B. {"path": "src/main.rs"}
    pub arguments: String,
}

/// Tool-Definition, die dem Modell mitgeschickt wird (JSON-Schema für Argumente).
#[derive(Debug, Serialize)]
pub struct ToolDef {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: ToolFn,
}

#[derive(Debug, Serialize)]
pub struct ToolFn {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [Message],
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [ToolDef]>,
    /// RustingStrata: "off" | "low" | "high" | "xhigh" (nur für Modelle mit Reasoning)
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
    /// Token-Verbrauch dieser Anfrage (vom Server mitgeliefert)
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: Message,
}

/// Token-Verbrauch einer LLM-Anfrage (OpenAI-kompatibles `usage`-Feld).
#[derive(Debug, Clone, Copy, Default, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
}

pub struct LlmClient {
    http: reqwest::Client,
    endpoint: String,
    model: String,
    api_key: String,
}

impl LlmClient {
    pub fn new(base_url: &str, model: &str, api_key: &str) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(600))
            .build()
            .context("HTTP-Client konnte nicht gebaut werden")?;
        let endpoint = format!("{}/chat/completions", base_url.trim_end_matches('/'));
        Ok(Self {
            http,
            endpoint,
            model: model.to_string(),
            api_key: api_key.to_string(),
        })
    }

    pub fn from_profile(profile: &ModelProfile) -> Result<Self> {
        let api_key = resolve_api_key(&profile.api_key);
        Self::new(&profile.url, &profile.model, &api_key)
    }

    /// Ist nach der Auflösung ein API-Key gesetzt? (für /auth, ohne ihn preiszugeben)
    pub fn has_api_key(&self) -> bool {
        !self.api_key.is_empty()
    }

    /// Schickt den Gesprächsverlauf ans Modell und gibt die Antwort-Nachricht
    /// plus den Token-Verbrauch (`usage`) zurück.
    pub async fn chat(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDef]>,
        reasoning_effort: Option<&str>,
    ) -> Result<(Message, Usage)> {
        let request = ChatRequest {
            model: &self.model,
            messages,
            tools,
            reasoning_effort,
        };
        let mut builder = self.http.post(&self.endpoint).json(&request);
        if !self.api_key.is_empty() {
            builder = builder.bearer_auth(&self.api_key);
        }
        let response = builder.send().await.context("LLM-Server nicht erreichbar")?;
        let status = response.status();
        let body = response
            .text()
            .await
            .context("LLM-Antwort konnte nicht gelesen werden")?;
        if !status.is_success() {
            bail!("LLM-Server antwortete mit {status}: {body}");
        }
        let parsed: ChatResponse =
            serde_json::from_str(&body).context("LLM-Antwort ist kein gültiges JSON")?;
        let message = parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message)
            .context("LLM-Antwort enthielt keine choices")?;
        let usage = parsed.usage.unwrap_or_default();
        Ok((message, usage))
    }
}

/// Löst den API-Key auf. Drei Quellen, in dieser Reihenfolge:
/// - `env:VARNAME` → liest die Umgebungsvariable VARNAME (empfohlen für Secrets)
/// - leer → Fallback auf die globale Umgebungsvariable CLAW_API_KEY
/// - sonst → der konfigurierte Wert direkt
fn resolve_api_key(configured: &str) -> String {
    if let Some(var) = configured.strip_prefix("env:") {
        return std::env::var(var).unwrap_or_default();
    }
    if configured.is_empty() {
        return std::env::var("CLAW_API_KEY").unwrap_or_default();
    }
    configured.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_plain_key() {
        assert_eq!(resolve_api_key("sk-123"), "sk-123");
    }

    #[test]
    fn resolves_env_var() {
        unsafe { std::env::set_var("CLAW_TEST_KEY", "aus-der-umgebung") };
        assert_eq!(resolve_api_key("env:CLAW_TEST_KEY"), "aus-der-umgebung");
        unsafe { std::env::remove_var("CLAW_TEST_KEY") };
    }

    #[test]
    fn missing_env_var_is_empty() {
        assert_eq!(resolve_api_key("env:CLAW_DEFINITIV_NICHT_SETZBAR_42"), "");
    }

    #[test]
    fn empty_falls_back_to_global() {
        unsafe { std::env::remove_var("CLAW_API_KEY") };
        assert_eq!(resolve_api_key(""), "");
    }

    #[test]
    fn usage_parses_from_api_response() {
        // Typische OpenAI-kompatible usage-Antwort (inkl. unbekannter Felder,
        // die ignoriert werden)
        let json = r#"{
            "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            "usage": {
                "prompt_tokens": 26,
                "completion_tokens": 10,
                "total_tokens": 36,
                "prompt_tokens_details": {"cached_tokens": 0}
            }
        }"#;
        let parsed: ChatResponse = serde_json::from_str(json).unwrap();
        let usage = parsed.usage.unwrap();
        assert_eq!(usage.prompt_tokens, 26);
        assert_eq!(usage.completion_tokens, 10);
        assert_eq!(usage.total_tokens, 36);
    }

    #[test]
    fn usage_defaults_when_missing() {
        // Server ohne usage-Feld -> Default (0), kein Panic
        let json = r#"{"choices": [{"message": {"role": "assistant", "content": "hi"}}]}"#;
        let parsed: ChatResponse = serde_json::from_str(json).unwrap();
        let usage = parsed.usage.unwrap_or_default();
        assert_eq!(usage.prompt_tokens, 0);
        assert_eq!(usage.completion_tokens, 0);
    }
}