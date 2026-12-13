use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Welches Profil zuerst aktiv ist (per /use wechselbar)
    #[serde(default = "default_model_name")]
    pub default_model: String,
    /// Alle Modell-Profile: brain, coder, gui, ...
    /// BTreeMap statt HashMap, damit beim Speichern die Reihenfolge stabil (alphabetisch) bleibt.
    pub models: BTreeMap<String, ModelProfile>,
    #[serde(default)]
    pub tools: ToolsConfig,
    /// Websuche: welcher Provider + API-Key.
    #[serde(default)]
    pub search: SearchConfig,
    /// Woher die Config geladen wurde — zum Zurückschreiben bei /auth.
    /// Wird nicht in die TOML geschrieben.
    #[serde(skip)]
    pub path: PathBuf,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct ModelProfile {
    /// Basis-URL des OpenAI-kompatiblen Servers
    pub url: String,
    /// Modell-ID auf dem Server
    pub model: String,
    /// Leer lassen für lokale Server
    #[serde(default)]
    pub api_key: String,
    pub system_prompt: String,
    /// Welche Tools dieses Profil nutzen darf (None = alle Tools erlaubt).
    /// Beispiel: ["read_file", "list_dir", "write_file", "run_shell", "fetch_url", "web_search", "ask_user"]
    #[serde(default)]
    pub allowed_tools: Option<Vec<String>>,
    /// Kurze Beschreibung, wofür dieses Profil empfohlen ist (wird im /auth-Menü angezeigt).
    #[serde(default)]
    pub recommended_tasks: Option<String>,
    /// Welche Tools werden für dieses Profil empfohlen (wird im Tool-Auswahl-Menü angezeigt).
    #[serde(default)]
    pub recommended_tools: Option<Vec<String>>,
}

fn default_model_name() -> String {
    "brain".to_string()
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ToolsConfig {
    /// Alle Datei-Tools arbeiten innerhalb dieses Verzeichnisses
    pub workspace: PathBuf,
    /// Vor Shell-Befehlen y/N abfragen
    pub confirm_shell: bool,
    /// Tool-Ausgaben werden bei dieser Anzahl Bytes abgeschnitten
    pub max_output_bytes: usize,
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            workspace: PathBuf::from("."),
            confirm_shell: true,
            max_output_bytes: 20_000,
        }
    }
}

/// Konfiguration der Websuche.
///
/// `provider`:
/// - `"tavily"` — Tavily Search API (Free Tier: 1000 Anfragen/Monat). Braucht `api_key`.
/// - `"auto"` — nur der kostenlose Fallback (DuckDuckGo Instant Answer + Wikipedia).
///
/// `api_key`: entweder der Key direkt oder `"env:VARNAME"` (liest die Umgebungsvariable).
/// Ist kein Key gesetzt, wird automatisch auf den Fallback zurückgefallen.
#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(default, deny_unknown_fields)]
pub struct SearchConfig {
    /// Such-Provider: "tavily" oder "auto"
    pub provider: String,
    /// Tavily API-Key ("env:VARNAME" oder literal)
    pub api_key: String,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            provider: "auto".to_string(),
            api_key: String::new(),
        }
    }
}

impl Config {
    /// Sucht die Config an: explizitem Pfad, ./claw.toml oder ~/.config/claw/config.toml
    pub fn load(explicit: Option<&Path>) -> Result<Config> {
        let candidates: Vec<PathBuf> = match explicit {
            Some(p) => vec![p.to_path_buf()],
            None => {
                let mut v = vec![PathBuf::from("claw.toml")];
                if let Ok(home) = std::env::var("HOME") {
                    v.push(PathBuf::from(home).join(".config/claw/config.toml"));
                }
                v
            }
        };

        for path in &candidates {
            if path.is_file() {
                let text = std::fs::read_to_string(path)
                    .with_context(|| format!("kann {} nicht lesen", path.display()))?;
                let mut cfg: Config = toml::from_str(&text)
                    .with_context(|| format!("Config-Datei {} ist ungültig", path.display()))?;
                cfg.path = path.clone();
                cfg.validate()?;
                return Ok(cfg);
            }
        }
        let looked = candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        bail!("keine Config-Datei gefunden (gesucht in: {looked}) — claw.toml anlegen, Vorlage: claw.toml im Projekt")
    }

    pub fn validate(&self) -> Result<()> {
        if self.models.is_empty() {
            bail!("keine Modelle konfiguriert — mindestens ein [models.*] Profil nötig");
        }
        if !self.models.contains_key(&self.default_model) {
            bail!(
                "default_model '{}' ist nicht in [models.*] definiert (verfügbar: {})",
                self.default_model,
                self.models.keys().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
            );
        }
        if !self.tools.workspace.is_dir() {
            bail!(
                "tools.workspace '{}' ist kein Verzeichnis",
                self.tools.workspace.display()
            );
        }
        Ok(())
    }

    /// Profile alphabetisch sortiert, für deterministische Ausgabe.
    pub fn sorted_profiles(&self) -> Vec<(&String, &ModelProfile)> {
        let mut v: Vec<_> = self.models.iter().collect();
        v.sort_by_key(|(name, _)| name.as_str());
        v
    }

    /// Schreibt die Config zurück in die Datei, aus der sie geladen wurde.
    /// Hinweis: Kommentare in der TOML gehen dabei verloren.
    pub fn save(&self) -> Result<()> {
        let text = toml::to_string_pretty(self)
            .context("Config konnte nicht serialisiert werden")?;
        std::fs::write(&self.path, text)
            .with_context(|| format!("kann {} nicht schreiben", self.path.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multi_model_config() {
        let text = r#"
default_model = "brain"

[models.brain]
url = "http://localhost:11434/v1"
model = "inkling-2-mini"
system_prompt = "Du bist der Brain."

[models.coder]
url = "http://localhost:11434/v1"
model = "qwen4"
system_prompt = "Du bist der Coder."
"#;
        let cfg: Config = toml::from_str(text).unwrap();
        assert_eq!(cfg.default_model, "brain");
        assert_eq!(cfg.models.len(), 2);
        assert_eq!(cfg.models["brain"].model, "inkling-2-mini");
        assert!(cfg.tools.confirm_shell);
    }

    #[test]
    fn rejects_unknown_default_model() {
        let text = r#"
default_model = "nonexistent"

[models.brain]
url = "http://x"
model = "m"
system_prompt = "s"
"#;
        let cfg: Config = toml::from_str(text).unwrap();
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_unknown_keys() {
        let text = r#"
[models.brain]
url = "http://x"
model = "m"
system_prompt = "s"
typo = true
"#;
        assert!(toml::from_str::<Config>(text).is_err());
    }

    #[test]
    fn save_and_reload_roundtrip() {
        let text = r#"
default_model = "brain"

[models.brain]
url = "http://localhost:11434/v1"
model = "inkling-2-mini"
system_prompt = "Du bist der Brain."
"#;
        let mut cfg: Config = toml::from_str(text).unwrap();
        let path = std::env::temp_dir().join("claw_test_roundtrip.toml");
        cfg.path = path.clone();
        // Ein Feld ändern, wie es das /auth-Menü tun würde
        cfg.models.get_mut("brain").unwrap().api_key = "sk-123".to_string();
        cfg.save().unwrap();

        // Zurück laden und prüfen, dass die Änderung überlebt hat
        let loaded = Config::load(Some(&path)).unwrap();
        assert_eq!(loaded.models["brain"].api_key, "sk-123");
        assert_eq!(loaded.models["brain"].model, "inkling-2-mini");
        assert_eq!(loaded.default_model, "brain");

        std::fs::remove_file(&path).ok();
    }
}