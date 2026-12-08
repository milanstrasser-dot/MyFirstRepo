use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::config::Config;

/// Eine einzelne Nachricht im Konversationsverlauf.
///
/// `role` ist eine der Rollen aus der API: "system", "user", "assistant"
/// (und später "tool"). `content` ist der Text der Nachricht.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Message {
    pub role: String,
    pub content: String,
}

/// Der Request, den wir als JSON an die API schicken.
///
/// Wird nur *serialisiert* (gesendet), nie deserialisiert.
#[derive(Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<Message>,
}

/// Die Antwort der API – nur die Teile, die wir brauchen.
///
/// Wird nur *deserialisiert* (empfangen), nie serialisiert.
#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: Message,
}

/// Der API-Client. Hält die HTTP-Verbindung und die Konfiguration
/// (API-Key, Basis-URL, Modell) zusammen.
pub struct Provider {
    http: reqwest::Client,
    config: Config,
}

impl Provider {
    pub fn new(config: Config) -> Self {
        Self {
            http: reqwest::Client::new(),
            config,
        }
    }

    /// Schickt den bisherigen Konversationsverlauf an die API und gibt
    /// die Antwort des Modells (als Text) zurück.
    ///
    /// # Dein erster Programmierrauftrag! 🛠️
    ///
    /// Implementiere diese Funktion nach dem Muster aus unserer Besprechung:
    ///
    /// 1. Baue einen `ChatRequest { model: self.config.model.clone(), messages: messages.to_vec() }`.
    /// 2. Sende ihn als POST an `"{}/chat/completions"` (mit `self.config.base_url`),
    ///    setze den Key via `.bearer_auth(&self.config.api_key)` und den Body via `.json(&request)`.
    /// 3. Prüfe mit `response.status().is_success()` – falls nicht, lies den Fehlertext
    ///    (`response.text().await?`) und gib ihn mit `anyhow::bail!` zurück.
    /// 4. Deserialisiere die Antwort mit `response.json::<ChatResponse>().await?`
    ///    und gib `choices[0].message.content` zurück.
    ///
    /// Hinweis: `messages` ist ein `&[Message]` (ein Slice). Für `ChatRequest`
    /// brauchst du einen `Vec<Message>` – z. B. via `messages.to_vec()`.
    pub async fn chat(&self, messages: &[Message]) -> Result<String> {
        todo!("implementiere chat() – lies den Kommentar oben")
    }
}