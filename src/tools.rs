use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
use serde_json::{json, Value};

use crate::config::{Config, SearchConfig};
use crate::llm::{ToolDef, ToolFn};

/// Gecachter HTTP-Client für Connection Pooling.
/// Wird einmalig gebaut und bei allen Netzwerkaufrufen wiederverwendet,
/// damit wiederholte Requests schneller gehen (Keep-Alive, TCP-Verbindungen
/// werden wiederverwendet).
static HTTP_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();

/// Gibt den gecachten HTTP-Client zurück (baut ihn beim ersten Aufruf).
fn get_http_client() -> Result<&'static reqwest::Client> {
    Ok(HTTP_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(120))
            .build()
            .expect("HTTP-Client konnte nicht gebaut werden")
    }))
}

/// Die Basis-Tools (Datei + Shell), die jedem Profil zur Verfügung stehen.
pub fn base_definitions() -> Vec<ToolDef> {
    vec![
        ToolDef {
            kind: "function",
            function: ToolFn {
                name: "read_file".into(),
                description: "Liest eine Textdatei aus dem Workspace und gibt ihren Inhalt zurück.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Dateipfad, relativ zum Workspace oder absolut innerhalb des Workspace"
                        }
                    },
                    "required": ["path"]
                }),
            },
        },
        ToolDef {
            kind: "function",
            function: ToolFn {
                name: "list_dir".into(),
                description: "Listet den Inhalt eines Verzeichnisses im Workspace. Unterverzeichnisse enden auf '/'.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Verzeichnispfad, relativ zum Workspace oder absolut innerhalb des Workspace"
                        }
                    },
                    "required": ["path"]
                }),
            },
        },
        ToolDef {
            kind: "function",
            function: ToolFn {
                name: "write_file".into(),
                description: "Schreibt Text in eine Datei im Workspace. Legt die Datei an (oder überschreibt sie) und erzeugt fehlende Elternverzeichnisse.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Dateipfad" },
                        "content": { "type": "string", "description": "Der komplette neue Inhalt" }
                    },
                    "required": ["path", "content"]
                }),
            },
        },
        ToolDef {
            kind: "function",
            function: ToolFn {
                name: "run_shell".into(),
                description: "Führt einen Shell-Befehl im Workspace-Verzeichnis aus und gibt stdout und stderr zurück. Der Nutzer wird vor der Ausführung zur Bestätigung gefragt.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "command": { "type": "string", "description": "Der auszuführende Shell-Befehl" }
                    },
                    "required": ["command"]
                }),
            },
        },
        ToolDef {
            kind: "function",
            function: ToolFn {
                name: "fetch_url".into(),
                description: "Lädt den Inhalt einer URL und gibt den Text zurück. HTML wird zu Text konvertiert.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "Die abzurufende URL (http oder https)" }
                    },
                    "required": ["url"]
                }),
            },
        },
        ToolDef {
            kind: "function",
            function: ToolFn {
                name: "web_search".into(),
                description: "Sucht im Internet nach einem Thema und gibt eine Zusammenfassung sowie eine Liste von Treffern (Titel, URL, Kurzbeschreibung) zurück. Nutze das, um Fakten nachzuschlagen oder Informationen im Web zu finden. Für den vollständigen Inhalt einer bestimmten Seite nutze danach fetch_url mit der gefundenen URL.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Die Suchanfrage ( Stichwörter oder Frage )" }
                    },
                    "required": ["query"]
                }),
            },
        },
        ToolDef {
            kind: "function",
            function: ToolFn {
                name: "ask_user".into(),
                description: "Stellt dem Nutzer eine Frage mit Optionen. Der Nutzer wählt eine Option aus. Nutze das, wenn du eine Entscheidung vom Nutzer brauchst.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "question": { "type": "string", "description": "Die Frage, die dem Nutzer gestellt werden soll" },
                        "options": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Liste von Optionen zur Auswahl (2-6 Optionen)"
                        }
                    },
                    "required": ["question", "options"]
                }),
            },
        },
        // --- Phase 3: Computer Use (Screenshot + Maus/Tastatur) ---
        ToolDef {
            kind: "function",
            function: ToolFn {
                name: "screenshot".into(),
                description: "Macht einen Screenshot des gesamten Bildschirms und gibt den Pfad zur gespeicherten PNG-Datei zurück. Nutze das, um zu sehen, was gerade auf dem Bildschirm zu sehen ist.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {},
                    "required": []
                }),
            },
        },
        ToolDef {
            kind: "function",
            function: ToolFn {
                name: "mouse_click".into(),
                description: "Klickt mit der Maus. Wenn x und y angegeben sind, wird die Maus zuerst dorthin bewegt. Standard ist ein Linksklick.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "x": { "type": "integer", "description": "X-Koordinate (optional)" },
                        "y": { "type": "integer", "description": "Y-Koordinate (optional)" },
                        "button": { "type": "string", "description": "left, right oder middle (Standard: left)" },
                        "double": { "type": "boolean", "description": "Doppelklick? (Standard: false)" }
                    },
                    "required": []
                }),
            },
        },
        ToolDef {
            kind: "function",
            function: ToolFn {
                name: "mouse_move".into(),
                description: "Bewegt den Mauszeiger zu den absoluten Koordinaten x, y.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "x": { "type": "integer", "description": "X-Koordinate" },
                        "y": { "type": "integer", "description": "Y-Koordinate" }
                    },
                    "required": ["x", "y"]
                }),
            },
        },
        ToolDef {
            kind: "function",
            function: ToolFn {
                name: "type_text".into(),
                description: "Tippt den übergebenen Text mit der Tastatur ein.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "text": { "type": "string", "description": "Der einzugebende Text" }
                    },
                    "required": ["text"]
                }),
            },
        },
        ToolDef {
            kind: "function",
            function: ToolFn {
                name: "key_press".into(),
                description: "Drückt eine Taste oder Tastenkombination, z.B. 'enter', 'ctrl+c', 'alt+f4' oder 'super'. Mehrere Keys mit + verbinden.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "keys": { "type": "string", "description": "Taste(n), z.B. 'enter' oder 'ctrl+alt+t'" }
                    },
                    "required": ["keys"]
                }),
            },
        },
    ]
}

/// Delegations-Tools: eines pro Profil, die NICHT das aktive ist.
/// Nur das brain-Profil bekommt diese Tools (Auto-Routing).
pub fn delegation_definitions(profiles: &[(&str, &str)]) -> Vec<ToolDef> {
    profiles
        .iter()
        .map(|(name, description)| ToolDef {
            kind: "function",
            function: ToolFn {
                name: format!("delegate_to_{name}"),
                description: format!("Delegiert eine Aufgabe an den Spezialisten '{name}'. {description}"),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "description": "Die Aufgabenbeschreibung für den Spezialisten"
                        }
                    },
                    "required": ["task"]
                }),
            },
        })
        .collect()
}

/// Ergebnis eines Tool-Calls: Text + optionales Bild (data-URL).
/// Das Bild wird als Content-Teil an das Modell geschickt (Vision).
#[derive(Debug, Clone)]
pub struct ToolResult {
    pub text: String,
    /// Optionales Bild als data-URL (z.B. "data:image/png;base64,...")
    pub image: Option<String>,
}

impl ToolResult {
    pub fn text(s: impl Into<String>) -> Self {
        Self { text: s.into(), image: None }
    }

    pub fn with_image(text: impl Into<String>, image_data_url: String) -> Self {
        Self { text: text.into(), image: Some(image_data_url) }
    }
}

/// Führt einen Tool-Call aus. Fehler werden als Result zurückgegeben und
/// vom Agenten als Text ans Modell gegeben, damit es sich selbst korrigieren kann.
///
/// Nimmt die ganze `Config`, damit `web_search` auf die `[search]`-Sektion
/// zugreifen kann. `cfg` wird auf `config.tools` gebundelt, damit der Rest
/// der Tools unverändert bleibt.
pub async fn execute(name: &str, arguments: &str, config: &Config) -> Result<ToolResult> {
    let cfg = &config.tools;
    let args: Value = serde_json::from_str(arguments)
        .with_context(|| format!("Tool-Argumente für '{name}' sind kein gültiges JSON"))?;
    match name {
        "read_file" => {
            let path = arg_str(&args, "path")?;
            let path = resolve_in_workspace(&cfg.workspace, path)?;
            let content = std::fs::read_to_string(&path)
                .with_context(|| format!("kann {} nicht lesen", path.display()))?;
            Ok(ToolResult::text(truncate(&content, cfg.max_output_bytes)))
        }
        "list_dir" => {
            let path = arg_str(&args, "path")?;
            let path = resolve_in_workspace(&cfg.workspace, path)?;
            let mut entries: Vec<String> = std::fs::read_dir(&path)
                .with_context(|| format!("kann Verzeichnis {} nicht öffnen", path.display()))?
                .filter_map(|e| e.ok())
                .map(|e| {
                    let suffix = if e.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                        "/"
                    } else {
                        ""
                    };
                    format!("{}{}", e.file_name().display(), suffix)
                })
                .collect();
            entries.sort();
            if entries.is_empty() {
                return Ok(ToolResult::text("(Verzeichnis ist leer)"));
            }
            Ok(ToolResult::text(truncate(&entries.join("\n"), cfg.max_output_bytes)))
        }
        "write_file" => {
            let path = arg_str(&args, "path")?;
            let content = arg_str(&args, "content")?;
            let path = resolve_in_workspace(&cfg.workspace, path)?;
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("kann Verzeichnis {} nicht anlegen", parent.display()))?;
            }
            std::fs::write(&path, content)
                .with_context(|| format!("kann {} nicht schreiben", path.display()))?;
            Ok(ToolResult::text(format!("{} Bytes nach {} geschrieben", content.len(), path.display())))
        }
        "run_shell" => {
            let command = arg_str(&args, "command")?;
            let output = tokio::process::Command::new("sh")
                .arg("-c")
                .arg(command)
                .current_dir(&cfg.workspace)
                .output()
                .await
                .context("Shell konnte nicht gestartet werden")?;
            let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&output.stderr);
            if !stderr.trim().is_empty() {
                text.push_str("\n--- stderr ---\n");
                text.push_str(stderr.trim_end());
            }
            match output.status.code() {
                Some(0) => {}
                Some(code) => text.push_str(&format!("\n--- Exit-Code: {code} ---")),
                None => text.push_str("\n--- durch Signal beendet ---"),
            }
            if text.trim().is_empty() {
                text = "(keine Ausgabe)".to_string();
            }
            Ok(ToolResult::text(truncate(&text, cfg.max_output_bytes)))
        }
        "fetch_url" => {
            let url = arg_str(&args, "url")?;
            let client = get_http_client()?;
            let response = client
                .get(url)
                .send()
                .await
                .with_context(|| format!("kann {url} nicht laden"))?;
            let status = response.status();
            let content_type = response
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();
            let body = response
                .text()
                .await
                .context("Antwort konnte nicht gelesen werden")?;
            if !status.is_success() {
                bail!("Server antwortete mit {status}");
            }
            // HTML zu Text konvertieren
            let text = if content_type.contains("html") || content_type.contains("htm") {
                let document = scraper::Html::parse_document(&body);
                let mut output = String::new();
                // Titel extrahieren
                if let Ok(title_selector) = scraper::Selector::parse("title") {
                    if let Some(title) = document.select(&title_selector).next() {
                        output.push_str(&format!("# {}\n\n", title.text().collect::<String>()));
                    }
                }
                // Text extrahieren
                if let Ok(text_selector) = scraper::Selector::parse("p, h1, h2, h3, h4, h5, h6, li, td") {
                    for node in document.select(&text_selector) {
                        let text = node.text().collect::<String>();
                        let text = text.trim();
                        if !text.is_empty() {
                            output.push_str(text);
                            output.push('\n');
                        }
                    }
                }
                if output.trim().is_empty() {
                    body
                } else {
                    output
                }
            } else {
                body
            };
            Ok(ToolResult::text(truncate(&text, cfg.max_output_bytes)))
        }
        "web_search" => {
            let query = arg_str(&args, "query")?;
            // Configurierten Provider (z.B. Tavily) versuchen, sonst den
            // kostenlosen Fallback (DuckDuckGo + Wikipedia) nutzen.
            let text = web_search_text(&config.search, &query).await?;
            Ok(ToolResult::text(truncate(&text, cfg.max_output_bytes)))
        }
        "ask_user" => {
            let question = arg_str(&args, "question")?;
            let options = args
                .get("options")
                .and_then(Value::as_array)
                .context("Argument 'options' fehlt oder ist kein Array")?;
            let mut lines = vec![format!("Frage: {question}"), String::new(), "Optionen:".to_string()];
            for (i, opt) in options.iter().enumerate() {
                if let Some(s) = opt.as_str() {
                    lines.push(format!("  {}. {}", i + 1, s));
                }
            }
            lines.push(String::new());
            lines.push("Bitte antworte mit der Nummer oder dem Text der Option.".to_string());
            Ok(ToolResult::text(lines.join("\n")))
        }
        // --- Phase 3: Computer Use (Screenshot + Maus/Tastatur) ---
        "screenshot" => {
            let timestamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let dir = cfg.workspace.join("screenshots");
            std::fs::create_dir_all(&dir)
                .with_context(|| format!("kann Verzeichnis {} nicht anlegen", dir.display()))?;

            // grim ist der Standard-Screenshot-Taker für Wayland/wlroots (Hyprland).
            // -s 0.5 skaliert auf halbe Größe, -t jpeg -q 70 komprimiert als JPEG.
            // Das reduziert die data-URL-Größe erheblich (Vision-Modelle haben
            // Token-Limits). Das Bild wird auch auf Disk gespeichert.
            let path = dir.join(format!("screenshot-{timestamp}.jpg"));
            let output = tokio::process::Command::new("grim")
                .arg("-s")
                .arg("0.5")
                .arg("-t")
                .arg("jpeg")
                .arg("-q")
                .arg("70")
                .arg(&path)
                .output()
                .await
                .context("grim konnte nicht gestartet werden (Wayland-Screenshot-Tool)")?;
            if !output.status.success() {
                bail!(
                    "grim fehlgeschlagen: {}",
                    String::from_utf8_lossy(&output.stderr).trim()
                );
            }

            // Bild als data-URL kodieren, damit es als Vision-Content ans Modell
            // geschickt werden kann.
            let img_bytes = std::fs::read(&path)
                .with_context(|| format!("kann Screenshot {} nicht lesen", path.display()))?;
            let b64 = base64::Engine::encode(
                &base64::engine::general_purpose::STANDARD,
                &img_bytes,
            );
            let data_url = format!("data:image/jpeg;base64,{b64}");

            Ok(ToolResult::with_image(
                format!("Screenshot gespeichert: {}", path.display()),
                data_url,
            ))
        }
        "mouse_move" => {
            let x = args
                .get("x")
                .and_then(Value::as_i64)
                .context("Argument 'x' fehlt oder ist keine Zahl")?;
            let y = args
                .get("y")
                .and_then(Value::as_i64)
                .context("Argument 'y' fehlt oder ist keine Zahl")?;
            let x_str = x.to_string();
            let y_str = y.to_string();
            ydotool(&["mousemove", "-a", "-x", x_str.as_str(), "-y", y_str.as_str()]).await?;
            Ok(ToolResult::text(format!("Maus bewegt nach ({x}, {y}).")))
        }
        "mouse_click" => {
            let x = args.get("x").and_then(Value::as_i64);
            let y = args.get("y").and_then(Value::as_i64);
            let button = args.get("button").and_then(Value::as_str).unwrap_or("left");
            let double = args.get("double").and_then(Value::as_bool).unwrap_or(false);

            // Erst hinbewegen, wenn Koordinaten angegeben sind
            if let (Some(x), Some(y)) = (x, y) {
                let x_str = x.to_string();
                let y_str = y.to_string();
                ydotool(&["mousemove", "-a", "-x", x_str.as_str(), "-y", y_str.as_str()]).await?;
            }

            let button_code = match button {
                "left" => "0x00",
                "right" => "0x01",
                "middle" => "0x02",
                other => bail!("Unbekannter Button: {other} (erlaubt: left, right, middle)"),
            };

            if double {
                ydotool(&["click", "-r", "2", button_code]).await?;
            } else {
                ydotool(&["click", button_code]).await?;
            }

            let desc = if double { "Doppelklick" } else { "Klick" };
            Ok(ToolResult::text(format!("{desc} ({button}) ausgeführt.")))
        }
        "type_text" => {
            let text = arg_str(&args, "text")?;
            ydotool(&["type", text]).await?;
            Ok(ToolResult::text(format!("Text eingegeben ({} Zeichen).", text.chars().count())))
        }
        "key_press" => {
            let keys_str = arg_str(&args, "keys")?;
            let keys: Vec<&str> = keys_str
                .split('+')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();
            if keys.is_empty() {
                bail!("Argument 'keys' ist leer");
            }
            let mut codes = Vec::new();
            for key in &keys {
                let code = key_name_to_code(key)
                    .with_context(|| format!("Unbekannte Taste: '{key}'"))?;
                codes.push(code);
            }
            // Alle Tasten drücken, dann in umgekehrter Reihenfolge loslassen
            let mut seq: Vec<String> = codes.iter().map(|c| format!("{c}:1")).collect();
            seq.extend(codes.iter().rev().map(|c| format!("{c}:0")));
            let seq_str = seq.join(" ");
            ydotool(&["key", seq_str.as_str()]).await?;
            Ok(ToolResult::text(format!("Taste(n) '{keys_str}' gedrückt.")))
        }
        other => bail!("unbekanntes Tool: {other}"),
    }
}

/// Führt `ydotool` mit den gegebenen Argumenten aus und prüft den Exit-Code.
/// ydotool steuert Maus + Tastatur über den ydotoold-Daemon (uinput).
async fn ydotool(args: &[&str]) -> Result<String> {
    let output = tokio::process::Command::new("ydotool")
        .args(args)
        .output()
        .await
        .context("ydotool konnte nicht gestartet werden (läuft ydotoold?)")?;
    if !output.status.success() {
        bail!(
            "ydotool {} fehlgeschlagen: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Mappt einen Tastennamen auf seinen Linux-Keycode (für `ydotool key`).
/// Quellen: linux/input-event-codes.h. Nur die gängigsten Tasten.
fn key_name_to_code(name: &str) -> Option<u32> {
    Some(match name.to_lowercase().as_str() {
        "esc" | "escape" => 1,
        "1" => 2, "2" => 3, "3" => 4, "4" => 5, "5" => 6, "6" => 7, "7" => 8, "8" => 9, "9" => 10, "0" => 11,
        "minus" => 12, "equal" => 13,
        "backspace" => 14,
        "tab" => 15,
        "q" => 16, "w" => 17, "e" => 18, "r" => 19, "t" => 20, "y" => 21, "u" => 22, "i" => 23, "o" => 24, "p" => 25,
        "leftbrace" | "bracket_left" => 26, "rightbrace" | "bracket_right" => 27,
        "enter" | "return" => 28,
        "ctrl" | "control" => 29,
        "a" => 30, "s" => 31, "d" => 32, "f" => 33, "g" => 34, "h" => 35, "j" => 36, "k" => 37, "l" => 38,
        "semicolon" => 39, "quote" | "apostrophe" => 40, "grave" | "backtick" => 41,
        "shift" => 42,
        "backslash" => 43,
        "z" => 44, "x" => 45, "c" => 46, "v" => 47, "b" => 48, "n" => 49, "m" => 50,
        "comma" => 51, "dot" | "period" => 52, "slash" => 53,
        "alt" => 56,
        "space" => 57,
        "capslock" | "caps" => 58,
        "f1" => 59, "f2" => 60, "f3" => 61, "f4" => 62, "f5" => 63, "f6" => 64,
        "f7" => 65, "f8" => 66, "f9" => 67, "f10" => 68, "f11" => 87, "f12" => 88,
        "home" => 102,
        "up" => 103,
        "pageup" | "page_up" => 104,
        "left" => 105,
        "right" => 106,
        "end" => 107,
        "down" => 108,
        "pagedown" | "page_down" => 109,
        "insert" => 110,
        "delete" | "del" => 111,
        "super" | "meta" | "win" | "cmd" => 125,
        _ => return None,
    })
}

fn arg_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .with_context(|| format!("Argument '{key}' fehlt oder ist kein String"))
}

/// Sammelt ein DuckDuckGo-Topic als Zeile. Topics können verschachtelt sein
/// (ein Topic kann mehrere Unter-Topics haben), deshalb rekursiv. `count`
/// begrenzt die Anzahl ausgegebener Zeilen.
fn collect_ddg_topic(topic: &Value, out: &mut String, count: &mut usize) {
    if *count >= 5 {
        return;
    }
    if let Some(sub_topics) = topic.get("Topics").and_then(Value::as_array) {
        for sub in sub_topics {
            collect_ddg_topic(sub, out, count);
            if *count >= 5 {
                return;
            }
        }
    } else if let (Some(text), Some(url)) = (
        topic.get("Text").and_then(Value::as_str),
        topic.get("FirstURL").and_then(Value::as_str),
    ) {
        // Text auf ~90 Zeichen kürzen, damit die Liste kompakt bleibt
        let short: String = text.chars().take(90).collect();
        out.push_str(&format!("- {short} => {url}\n"));
        *count += 1;
    }
}

/// Baut aus einem Wikipedia-Artikeltitel eine URL. Wikipedia nutzt
/// Unterstriche statt Leerzeichen; Sonderzeichen werden percent-codiert.
fn wikipedia_url(title: &str) -> String {
    let encoded = title
        .split('/')
        .map(|segment| percent_encode_path(&segment.replace(' ', "_")))
        .collect::<Vec<_>>()
        .join("/");
    format!("https://en.wikipedia.org/wiki/{encoded}")
}

/// Percent-codiert eine URL-Pfad-Komponente: unreserved-Zeichen bleiben,
/// alles andere wird als %XX (UTF-8-Bytes) ersetzt.
fn percent_encode_path(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'!'
            | b'\'' | b'(' | b')' | b'*' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Entfernt HTML-Tags aus einem String und gibt nur den Text zurück.
/// Wird für Wikipedia-Snippets gebraucht (die `<span class="searchmatch">`-Tags
/// enthalten). Nutzt das schon vorhandene `scraper`-Crate.
fn strip_html(html: &str) -> String {
    let document = scraper::Html::parse_document(html);
    if let Ok(selector) = scraper::Selector::parse("body") {
        if let Some(node) = document.select(&selector).next() {
            return node.text().collect::<String>();
        }
    }
    html.to_string()
}

/// Websuche: erst den configurierten Provider (Tavily), sonst den
/// kostenlosen Fallback (DuckDuckGo Instant Answer + Wikipedia).
///
/// Schlägt der Provider fehl (z.B. kaputter Key, Rate-Limit), wird automatisch
/// auf den Fallback zurückgefallen, damit die Suche nie ganz aussetzt.
async fn web_search_text(search: &SearchConfig, query: &str) -> Result<String> {
    // Provider "tavily" — nur wenn ein API-Key aufgelöst werden konnte.
    if search.provider == "tavily" {
        let api_key = resolve_search_api_key(&search.api_key);
        if !api_key.is_empty() {
            return match tavily_search(&api_key, query).await {
                Ok(text) => Ok(text),
                Err(e) => {
                    // Tavily fehlgeschlagen — Fallback versuchen. Scheitert auch
                    // er, wird der Tavily-Fehler gemeldet.
                    match web_search_fallback(query).await {
                        Ok(fb) => Ok(format!("[Tavily fehlgeschlagen: {e:#}]\n\n{fb}")),
                        Err(_) => Err(e),
                    }
                }
            };
        }
    }
    // Fallback (provider "auto" oder kein Key gesetzt)
    web_search_fallback(query).await
}

/// Löst den Such-API-Key auf: "env:VARNAME" liest die Umgebungsvariable,
/// sonst der literal Wert. (Kein CLAW_API_KEY-Fallback wie bei den LLMs —
/// der Such-Key ist etwas anderes.)
fn resolve_search_api_key(configured: &str) -> String {
    if let Some(var) = configured.strip_prefix("env:") {
        return std::env::var(var).unwrap_or_default();
    }
    configured.to_string()
}

/// Tavily Search API (POST https://api.tavily.com/search).
/// Free Tier: 1000 Anfragen/Monat. Liefert eine LLM-generierte Antwort +
/// eine Liste von Treffern (Titel, URL, Inhalt).
async fn tavily_search(api_key: &str, query: &str) -> Result<String> {
    let client = get_http_client()?;
    let body = json!({
        "query": query,
        "max_results": 5,
        "search_depth": "basic",
        "include_answer": true
    });
    let resp = client
        .post("https://api.tavily.com/search")
        .bearer_auth(api_key)
        .json(&body)
        .send()
        .await
        .context("Tavily ist nicht erreichbar")?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        bail!("Tavily antwortete mit {status}: {}", text.trim());
    }
    let data: Value = resp
        .json()
        .await
        .context("Tavily-Antwort ist kein gültiges JSON")?;

    let mut out = String::new();
    if let Some(answer) = data.get("answer").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        out.push_str(&format!("Zusammenfassung: {answer}\n\n"));
    }
    if let Some(results) = data.get("results").and_then(Value::as_array) {
        if !results.is_empty() {
            out.push_str("Treffs:\n");
            for (i, r) in results.iter().enumerate() {
                let title = r.get("title").and_then(Value::as_str).unwrap_or("");
                let url = r.get("url").and_then(Value::as_str).unwrap_or("");
                let content = r.get("content").and_then(Value::as_str).unwrap_or("");
                out.push_str(&format!("{}. {} — {}\n   {}\n", i + 1, title, url, content));
            }
        }
    }
    if out.trim().is_empty() {
        bail!("Tavily lieferte keine Ergebnisse für '{query}'");
    }
    Ok(out)
}

/// Kostenloser Fallback: DuckDuckGo Instant Answer API + Wikipedia-Suche.
/// Beide brauchen keinen API-Key und sind zuverlässig (kein CAPTCHA).
async fn web_search_fallback(query: &str) -> Result<String> {
    let client = get_http_client()?;

    let mut output = String::new();
    let mut found_any = false;

    // DuckDuckGo und Wikipedia parallel abfragen (statt nacheinander).
    let ddg_url = format!(
        "https://api.duckduckgo.com/?q={}&format=json&no_html=1",
        percent_encode_path(query)
    );
    let wiki_url = format!(
        "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&format=json&srlimit=5",
        percent_encode_path(query)
    );

    let (ddg_res, wiki_res) = tokio::join!(
        client.get(&ddg_url).send(),
        client.get(&wiki_url).send()
    );

    // 1. DuckDuckGo Instant Answer API auswerten.
    if let Ok(resp) = ddg_res {
        if let Ok(json) = resp.json::<Value>().await {
            if let Some(abstract_text) =
                json.get("Abstract").and_then(Value::as_str).filter(|s| !s.is_empty())
            {
                output.push_str(&format!("Zusammenfassung: {abstract_text}\n"));
                if let Some(url) =
                    json.get("AbstractURL").and_then(Value::as_str).filter(|s| !s.is_empty())
                {
                    output.push_str(&format!("Quelle: {url}\n"));
                }
                output.push('\n');
                found_any = true;
            }
            let mut lines = String::new();
            let mut count = 0;
            if let Some(topics) = json.get("RelatedTopics").and_then(Value::as_array) {
                for topic in topics {
                    collect_ddg_topic(topic, &mut lines, &mut count);
                }
            }
            if count > 0 {
                output.push_str("Verwandte Themen:\n");
                output.push_str(&lines);
                output.push('\n');
                found_any = true;
            }
        }
    }

    // 2. Wikipedia-Suche auswerten.
    if let Ok(resp) = wiki_res {
        if let Ok(json) = resp.json::<Value>().await {
            if let Some(results) = json.pointer("/query/search").and_then(Value::as_array) {
                if !results.is_empty() {
                    output.push_str("Wikipedia:\n");
                    for (i, r) in results.iter().enumerate() {
                        let title = r.get("title").and_then(Value::as_str).unwrap_or("");
                        let snippet = r.get("snippet").and_then(Value::as_str).unwrap_or("");
                        let url = wikipedia_url(title);
                        let snippet_clean = strip_html(snippet);
                        output.push_str(&format!(
                            "{}. {} — {}\n   {}\n",
                            i + 1,
                            title,
                            url,
                            snippet_clean
                        ));
                    }
                    output.push('\n');
                    found_any = true;
                }
            }
        }
    }

    if !found_any {
        bail!(
            "Keine Ergebnisse für '{query}' — weder DuckDuckGo noch Wikipedia haben etwas geliefert"
        );
    }
    Ok(output)
}

/// Löst einen Pfad aus einem Tool-Call gegen den Workspace auf und
/// lehnt alles ab, was aus dem Workspace herausführt.
fn resolve_in_workspace(workspace: &Path, raw: &str) -> Result<PathBuf> {
    let workspace = workspace
        .canonicalize()
        .with_context(|| format!("Workspace {} existiert nicht", workspace.display()))?;
    let candidate = workspace.join(raw);
    let resolved = if candidate.exists() {
        candidate
            .canonicalize()
            .with_context(|| format!("kann {} nicht auflösen", candidate.display()))?
    } else {
        normalize_lexical(&candidate)
    };
    if !resolved.starts_with(&workspace) {
        bail!("Pfad '{raw}' führt aus dem Workspace heraus");
    }
    Ok(resolved)
}

/// Entfernt '.'- und '..'-Komponenten ohne Festplatten-Zugriff.
fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn truncate(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let mut end = max_bytes;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!(
        "{}\n... [abgeschnitten: {} von {} Bytes]",
        &text[..end],
        max_bytes,
        text.len()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_workspace() -> PathBuf {
        let path = std::env::temp_dir().join(format!("claw-test-{}", std::process::id()));
        std::fs::create_dir_all(path.join("sub")).unwrap();
        path
    }

    #[test]
    fn allows_paths_inside_workspace() {
        let ws = temp_workspace();
        assert!(resolve_in_workspace(&ws, "sub/a.txt").is_ok());
        assert!(resolve_in_workspace(&ws, "sub/../b.txt").is_ok());
    }

    #[test]
    fn rejects_paths_escaping_workspace() {
        let ws = temp_workspace();
        assert!(resolve_in_workspace(&ws, "../secret").is_err());
        assert!(resolve_in_workspace(&ws, "/etc/shadow").is_err());
        assert!(resolve_in_workspace(&ws, "sub/../../..").is_err());
    }

    #[test]
    fn truncate_respects_char_boundaries() {
        let text = "héllo"; // 'é' belegt 2 Bytes
        let out = truncate(text, 2);
        assert!(out.starts_with('h'));
        assert!(out.contains("abgeschnitten"));
    }

    #[test]
    fn delegation_definitions_have_correct_names() {
        let defs = delegation_definitions(&[("coder", "Coding-Aufgaben"), ("gui", "GUI-Aufgaben")]);
        assert_eq!(defs.len(), 2);
        assert_eq!(defs[0].function.name, "delegate_to_coder");
        assert_eq!(defs[1].function.name, "delegate_to_gui");
    }

    #[test]
    fn web_search_is_a_base_tool() {
        let defs = base_definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.function.name.as_str()).collect();
        assert!(names.contains(&"web_search"));
        assert!(names.contains(&"fetch_url"));
    }

    #[test]
    fn wikipedia_url_encodes_title() {
        // Leerzeichen -> Unterstrich
        assert_eq!(
            wikipedia_url("Rust (programming language)"),
            "https://en.wikipedia.org/wiki/Rust_(programming_language)"
        );
        // Umlaut wird percent-codiert
        assert_eq!(
            wikipedia_url("Björn Borg"),
            "https://en.wikipedia.org/wiki/Bj%C3%B6rn_Borg"
        );
    }

    #[test]
    fn percent_encode_path_keeps_unreserved() {
        assert_eq!(percent_encode_path("a-b_c.d~e"), "a-b_c.d~e");
        assert_eq!(percent_encode_path(" "), "%20");
        assert_eq!(percent_encode_path("&"), "%26");
    }

    #[test]
    fn strip_html_removes_tags() {
        let snippet = "Rust is an <span class=\"searchmatch\">high-level</span> language";
        assert_eq!(strip_html(snippet), "Rust is an high-level language");
    }

    #[test]
    fn resolve_search_api_key_handles_env_prefix() {
        // Literal wird durchgereicht
        assert_eq!(resolve_search_api_key("tvly-abc"), "tvly-abc");
        // "env:VAR" liest die Umgebungsvariable
        unsafe { std::env::set_var("CLAW_TEST_SEARCH_KEY", "aus-der-umgebung") };
        assert_eq!(resolve_search_api_key("env:CLAW_TEST_SEARCH_KEY"), "aus-der-umgebung");
        unsafe { std::env::remove_var("CLAW_TEST_SEARCH_KEY") };
        // Nicht gesetzte Env-Var -> leer
        assert_eq!(resolve_search_api_key("env:CLAW_DEFINITIV_NICHT_SETZBAR_42"), "");
    }

    #[tokio::test]
    async fn web_search_fallback_returns_results() {
        // End-to-End: der Fallback (DDG Instant Answer + Wikipedia) ist zuverlässig.
        // SearchConfig::default() => provider "auto" => nur Fallback, kein Key nötig.
        let search = SearchConfig::default();
        let text = web_search_text(&search, "Rust programming language")
            .await
            .expect("web_search sollte Ergebnisse liefern");
        if std::env::var("CLAW_SHOW_SEARCH").is_ok() {
            println!("\n===== web_search Ausgabe =====\n{text}\n=============================");
        }
        assert!(!text.is_empty());
        // Mindestens eine der beiden Quellen muss etwas geliefert haben
        assert!(
            text.contains("Zusammenfassung") || text.contains("Wikipedia"),
            "Unerwartetes Format: {text}"
        );
    }
}