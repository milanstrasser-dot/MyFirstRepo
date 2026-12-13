use std::collections::HashMap;
use std::io;

use anyhow::Result;
use crossterm::{
    event::{
        self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyModifiers,
        MouseButton, MouseEventKind,
    },
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Color, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Wrap},
    Terminal,
};

use crate::agent::{self, AgentCtx};
use crate::config::Config;
use crate::llm::{LlmClient, Message};
use crate::tools;

pub struct Tui {
    terminal: Terminal<CrosstermBackend<io::Stdout>>,
    active: String,
    conversation: Vec<ConversationEntry>,
    input: String,
    should_quit: bool,
    /// Zeilen vom ANFANG des Inhalts weg (0 = oben, wie in jedem Terminal).
    /// Größer = weiter unten. Wird in draw() an den gültigen Bereich geklemmt.
    scroll_offset: usize,
    /// An die unterste Position " ankleben": neue Inhalte scrollen automatisch
    /// mit. Wird false, wenn der Nutzer hochscrollt, und wieder true, wenn er
    /// nach unten scrollt oder eine neue Nachricht sendet/erhält.
    stick_to_bottom: bool,
    /// Was der Agent gerade tut (für die Status-Bar): "Denkt nach…",
    /// "Führt Tool aus: read_file", etc. None = idle.
    status: Option<String>,
    /// Token-Verbrauch der letzten LLM-Anfrage (Input, Output)
    last_tokens: Option<(u64, u64)>,
    reasoning_effort: Option<String>,
    btw_notes: Vec<String>,
    command_palette: Option<CommandPalette>,
    auth_menu: Option<AuthMenu>,
    /// Text-Selection: Start- und End-Zelle (Terminal-Koordinaten), nur gesetzt
    /// während der Nutzer mit gedrückter Maustaste zieht oder eine Selection hat.
    selection_start: Option<(u16, u16)>,
    selection_end: Option<(u16, u16)>,
    /// True, während die linke Maustaste gedrückt ist (Selection wird aufgebaut)
    is_selecting: bool,
    /// Position, wo der linke Mausklick begann — dient zur Drag-Detektion.
    /// Eine Selection wird erst erstellt, wenn wirklich gezogen wird (Punkt 6).
    click_start: Option<(u16, u16)>,
    /// Scroll-Offset für das Eingabefeld (Zeilen). Wird verwendet, damit der
    /// Cursor sichtbar bleibt, wenn der mehrzeilige Text über den sichtbaren
    /// Bereich hinausgeht (Punkt: Input-Scroll mitlaufen lassen).
    input_scroll_offset: u16,
    /// Status-Message für das Kopieren (z.B. "Kopiert!"), wird nach ~2s gelöscht
    copy_message: Option<String>,
    /// Wann die copy_message gesetzt wurde (zum automatischen Löschen)
    copy_message_time: Option<std::time::Instant>,
}

#[derive(Debug, Clone)]
struct CommandPalette {
    query: String,
    selected_index: usize,
    filtered_commands: Vec<CommandInfo>,
}

#[derive(Debug, Clone)]
struct CommandInfo {
    name: &'static str,
    description: &'static str,
    usage: &'static str,
}

/// Zustand des /auth-Konfigurationsmenüs.
#[derive(Debug, Clone)]
struct AuthMenu {
    /// Index des markierten Profils in der sortierten Liste
    selected_profile: usize,
    /// Some(..) = Bearbeitungsformular für ein Profil offen
    editing: Option<EditProfile>,
}

/// Daten eines Profils im Bearbeitungsformular.
#[derive(Debug, Clone)]
struct EditProfile {
    name: String,
    url: String,
    model: String,
    api_key: String,
    /// Erlaubte Tools als kommagetrennte Liste (Fallback/Info)
    allowed_tools: String,
    /// Empfohlene Aufgabenbeschreibung
    recommended_tasks: String,
    /// Empfohlene Tools für dieses Profil (wird beim Anzeigen markiert)
    recommended_tools: Vec<String>,
    /// Welches Feld gerade markiert ist: 0=url, 1=model, 2=api_key, 3=allowed_tools, 4=recommended_tasks
    selected_field: usize,
    /// Modell-Vorschläge vom Server (nach Enter auf URL-Feld)
    model_suggestions: Vec<String>,
    /// Index des markierten Vorschlags
    selected_model_index: usize,
    /// True = Modell-Auswahl-Liste ist aktiv (statt Formular)
    model_picker_active: bool,
    /// True = interaktive Tool-Auswahl (Ja/Nein pro Tool) ist aktiv
    tool_selection_active: bool,
    /// Liste der Tools mit Ja/Nein-Status
    tool_selection: Vec<(String, bool)>,
    /// Index des aktuell markierten Tools in der Auswahl
    tool_selected_index: usize,
}

const COMMANDS: &[CommandInfo] = &[
    CommandInfo { name: "use", description: "Modell wechseln", usage: "/use <profil>" },
    CommandInfo { name: "effort", description: "Reasoning-Effort setzen", usage: "/effort <off|low|high|xhigh>" },
    CommandInfo { name: "btw", description: "Side-Note ans Modell", usage: "/btw <note>" },
    CommandInfo { name: "compact", description: "Gespräch zusammenfassen", usage: "/compact" },
    CommandInfo { name: "status", description: "Status anzeigen", usage: "/status" },
    CommandInfo { name: "models", description: "Modelle anzeigen", usage: "/models" },
    CommandInfo { name: "tools", description: "Tools anzeigen", usage: "/tools" },
    CommandInfo { name: "retry", description: "Letzte Antwort neu generieren", usage: "/retry" },
    CommandInfo { name: "save", description: "Gespräch speichern", usage: "/save" },
    CommandInfo { name: "auth", description: "KI konfigurieren (URL, Key)", usage: "/auth" },
    CommandInfo { name: "clear", description: "Gespräch zurücksetzen", usage: "/clear" },
    CommandInfo { name: "help", description: "Hilfe anzeigen", usage: "/help" },
    CommandInfo { name: "quit", description: "Beenden", usage: "/quit" },
];

#[derive(Clone)]
enum ConversationEntry {
    User(String),
    Assistant(String),
    ToolCall { name: String, args: String },
    Delegation { target: String, task: String },
    System(String),
}

impl Tui {
    pub fn new(active: String) -> Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
        let backend = CrosstermBackend::new(stdout);
        let terminal = Terminal::new(backend)?;
        Ok(Self {
            terminal,
            active,
            conversation: vec![],
            input: String::new(),
            should_quit: false,
            scroll_offset: 0,
            stick_to_bottom: true,
            status: None,
            last_tokens: None,
            reasoning_effort: None,
            btw_notes: vec![],
            command_palette: None,
            auth_menu: None,
            selection_start: None,
            selection_end: None,
            is_selecting: false,
            click_start: None,
            input_scroll_offset: 0,
            copy_message: None,
            copy_message_time: None,
        })
    }

    /// Zeichnet den aktuellen Stand. Render-Daten werden geklont, damit die
    /// Closure in terminal.draw() nicht self ausleiht.
    fn draw(&mut self, cfg: &Config) -> Result<()> {
        let conversation = self.conversation.clone();
        let input = self.input.clone();
        let active = self.active.clone();
        let palette = self.command_palette.clone();
        let auth_menu = self.auth_menu.clone();

        // scroll_offset = Zeilen vom ANFANG des Inhalts weg (0 = oben, wie in
        // jedem Terminal). Stick-to-Bottom: Solange der Nutzer "unten" ist,
        // bleibt der Blick ans Ende geklebt — neue Inhalte scrollen automatisch
        // mit. Hat der Nutzer hochgescrollt (stick_to_bottom == false), bleibt
        // er dort, wird nicht nach unten befördert.
        let area = self.terminal.size()?;
        let visible_height = area.height.saturating_sub(6) as usize; // 3 Status + 3 Input
        let content_height = conversation_height(&conversation, area.width.saturating_sub(2) as usize);
        let max_offset = content_height.saturating_sub(visible_height);
        if self.stick_to_bottom {
            self.scroll_offset = max_offset;
        }
        // An den gültigen Bereich klemmen (nicht über das Ende scrollen)
        let scroll_offset = self.scroll_offset.min(max_offset);

        let status = self.status.as_deref();
        let last_tokens = self.last_tokens;
        let selection = self.selection_range();
        let copy_message = self.copy_message.clone();

        self.terminal.draw(|f| {
            render_ui(
                f,
                cfg,
                &conversation,
                &input,
                &mut self.input_scroll_offset,
                scroll_offset,
                &active,
                palette.as_ref(),
                auth_menu.as_ref(),
                status,
                last_tokens,
                selection.as_ref(),
                copy_message.as_deref(),
            )
        })?;
        Ok(())
    }

    /// Normalisiert die Selection auf (start, end) in Lesereihenfolge
    /// (oben-links zuerst), unabhängig von der Zugrichtung. None, wenn keine
    /// Selection aktiv ist.
    fn selection_range(&self) -> Option<((u16, u16), (u16, u16))> {
        let start = self.selection_start?;
        let end = self.selection_end.unwrap_or(start);
        // In Lesereihenfolge bringen: erst Zeile, dann Spalte
        if (start.1, start.0) <= (end.1, end.0) {
            Some((start, end))
        } else {
            Some((end, start))
        }
    }

    /// Liest den markierten Text aus dem gerenderten Buffer aus.
    /// Nutzt die Zellen, die ratatui gezeichnet hat — so ist das Selection-
    /// Ergebnis exakt das, was der Nutzer sieht (inkl. Word-Wrapping).
    fn extract_selection(&mut self) -> Option<String> {
        let ((sx, sy), (ex, ey)) = self.selection_range()?;
        let buffer = self.terminal.current_buffer_mut();
        let mut result = String::new();
        for y in sy..=ey {
            let x_start = if y == sy { sx } else { 0 };
            let x_end = if y == ey { ex } else { u16::MAX };
            let mut line = String::new();
            for x in x_start..=x_end.min(buffer.area().width.saturating_sub(1)) {
                let cell = buffer.get(x, y);
                line.push_str(cell.symbol());
            }
            // trailing whitespace abschneiden (Padding der Zellen)
            let trimmed = line.trim_end();
            if !result.is_empty() {
                result.push('\n');
            }
            result.push_str(trimmed);
        }
        if result.trim().is_empty() {
            None
        } else {
            Some(result)
        }
    }

    /// Markierten Text in die System-Clipboard kopieren.
    fn copy_selection(&mut self) {
        if let Some(text) = self.extract_selection() {
            match arboard::Clipboard::new().and_then(|mut cb| cb.set_text(text)) {
                Ok(()) => {
                    self.copy_message = Some("Kopiert!".to_string());
                    self.copy_message_time = Some(std::time::Instant::now());
                }
                Err(e) => {
                    self.copy_message = Some(format!("Kopieren fehlgeschlagen: {e}"));
                    self.copy_message_time = Some(std::time::Instant::now());
                }
            }
        }
    }

    /// Löscht die copy_message nach ~2 Sekunden.
    fn tick_copy_message(&mut self) {
        if let Some(t) = self.copy_message_time {
            if t.elapsed().as_secs() >= 2 {
                self.copy_message = None;
                self.copy_message_time = None;
            }
        }
    }

    /// Setzt `stick_to_bottom` anhand des aktuellen Scroll-Offsets: Ist der
    /// Nutzer (nahe) an der Unterseite, klebt der Blick wieder ans Ende.
    /// Sonst (er schaut noch nach oben) bleibt er oben, wird nicht befördert.
    fn update_stick_to_bottom(&mut self) {
        let area = self.terminal.size().unwrap_or_default();
        let visible_height = area.height.saturating_sub(6) as usize;
        let content_height =
            conversation_height(&self.conversation, area.width.saturating_sub(2) as usize);
        let max_offset = content_height.saturating_sub(visible_height);
        // Nahe genug an der Unterseite (<= 2 Zeilen Puffer) => wieder ankleben
        self.stick_to_bottom = self.scroll_offset + 2 >= max_offset;
    }

    pub async fn run(
        &mut self,
        clients: &mut HashMap<String, LlmClient>,
        cfg: &mut Config,
        history: &mut Vec<Message>,
    ) -> Result<()> {
        while !self.should_quit {
            self.tick_copy_message();
            self.draw(cfg)?;

            if event::poll(std::time::Duration::from_millis(100))? {
                match event::read()? {
                    // Maus: Scrollen + Text-Selection (Klick = Start, Ziehen =
                    // Ende, Loslassen = Selection fixieren).
                    Event::Mouse(mouse) => {
                        match mouse.kind {
                            MouseEventKind::ScrollUp => {
                                self.scroll_offset = self.scroll_offset.saturating_sub(3);
                                self.stick_to_bottom = false;
                            }
                            MouseEventKind::ScrollDown => {
                                self.scroll_offset = self.scroll_offset.saturating_add(3);
                                self.update_stick_to_bottom();
                            }
                            MouseEventKind::Down(MouseButton::Left) => {
                                // Klick-Position merken — Selection wird erst bei
                                // echtem Drag erstellt (kein Kopieren bei einfachem Klick).
                                self.click_start = Some((mouse.column, mouse.row));
                                self.is_selecting = true;
                                // Bestehende Selection bei einfachem Klick löschen
                                self.selection_start = None;
                                self.selection_end = None;
                            }
                            MouseEventKind::Drag(MouseButton::Left) => {
                                // Selection erst beim Ziehen aufbauen
                                if self.is_selecting && self.click_start.is_some() {
                                    self.selection_start = self.click_start;
                                    self.selection_end = Some((mouse.column, mouse.row));
                                }
                            }
                            MouseEventKind::Up(MouseButton::Left) => {
                                self.is_selecting = false;
                                self.click_start = None;
                                // Keine echte Selection (Start == Ende, kein Drag) -> löschen
                                if let (Some(s), Some(e)) = (self.selection_start, self.selection_end) {
                                    if s == e {
                                        self.selection_start = None;
                                        self.selection_end = None;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    Event::Key(key) => {
                        // Auth-Menü offen? Dann navigieren statt normal eingeben
                        if self.auth_menu.is_some() {
                            self.handle_auth_menu_key(key.code, clients, cfg).await?;
                            continue;
                        }

                        // Command Palette offen? Dann navigieren statt normal eingeben
                        if self.command_palette.is_some() {
                            self.handle_palette_key(key.code, clients, cfg, history)
                                .await?;
                            continue;
                        }

                        match key.code {
                            // Ctrl+C: bei aktiver Selection kopieren, sonst beenden
                            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                                if self.selection_start.is_some() {
                                    self.copy_selection();
                                } else {
                                    self.should_quit = true;
                                }
                            }
                            // Esc: Selection löschen
                            KeyCode::Esc => {
                                self.selection_start = None;
                                self.selection_end = None;
                                self.is_selecting = false;
                            }
                            KeyCode::Enter => {
                                if !self.input.trim().is_empty() {
                                    let input = self.input.trim().to_string();
                                    self.input.clear();
                                    self.command_palette = None;
                                    // Neue Nachricht => wieder an die Unterseite kleben
                                    self.stick_to_bottom = true;
                                    // Sofort zeichnen, damit das leere Feld sichtbar ist,
                                    // bevor der (blockierende) Agent-Loop startet
                                    self.draw(cfg)?;
                                    self.handle_input(input, clients, cfg, history).await?;
                                }
                            }
                            KeyCode::Char(c) => {
                                self.input.push(c);
                                if self.input.starts_with('/') {
                                    self.update_command_palette();
                                }
                            }
                            KeyCode::Backspace => {
                                self.input.pop();
                                if self.input.starts_with('/') {
                                    self.update_command_palette();
                                } else {
                                    self.command_palette = None;
                                }
                            }
                            // Pfeiltasten scrollen: Up = höher (Offset kleiner),
                            // Down = tiefer (Offset größer) — wie in jedem Terminal.
                            KeyCode::Up => {
                                self.scroll_offset = self.scroll_offset.saturating_sub(1);
                                self.stick_to_bottom = false;
                            }
                            KeyCode::Down => {
                                self.scroll_offset = self.scroll_offset.saturating_add(1);
                                self.update_stick_to_bottom();
                            }
                            KeyCode::PageUp => {
                                self.scroll_offset = self.scroll_offset.saturating_sub(10);
                                self.stick_to_bottom = false;
                            }
                            KeyCode::PageDown => {
                                self.scroll_offset = self.scroll_offset.saturating_add(10);
                                self.update_stick_to_bottom();
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    async fn handle_input(
        &mut self,
        input: String,
        clients: &HashMap<String, LlmClient>,
        cfg: &Config,
        history: &mut Vec<Message>,
    ) -> Result<()> {
        // Befehle
        if let Some(rest) = input.strip_prefix("/use") {
            let name = rest.trim();
            if cfg.models.contains_key(name) {
                self.active = name.to_string();
                self.conversation.push(ConversationEntry::System(format!(
                    "Gewechselt zu '{name}'"
                )));
            } else {
                self.conversation.push(ConversationEntry::System(format!(
                    "Unbekanntes Profil: {name}"
                )));
            }
            return Ok(());
        }

        if let Some(rest) = input.strip_prefix("/effort") {
            let level = rest.trim();
            match level {
                "off" | "low" | "high" | "xhigh" => {
                    self.reasoning_effort = Some(level.to_string());
                    self.conversation.push(ConversationEntry::System(format!(
                        "Reasoning-Effort gesetzt auf: {level}"
                    )));
                }
                "" => {
                    self.reasoning_effort = None;
                    self.conversation
                        .push(ConversationEntry::System("Reasoning-Effort zurückgesetzt".to_string()));
                }
                _ => {
                    self.conversation.push(ConversationEntry::System(format!(
                        "Ungültiger Effort: {level}. Gültig: off, low, high, xhigh"
                    )));
                }
            }
            return Ok(());
        }

        if let Some(note) = input.strip_prefix("/btw") {
            let note = note.trim();
            if !note.is_empty() {
                self.btw_notes.push(note.to_string());
                self.conversation.push(ConversationEntry::System(format!(
                    "📝 Side-Note gespeichert: {note}"
                )));
            }
            return Ok(());
        }

        match input.as_str() {
            "/quit" | "/exit" => {
                self.should_quit = true;
                return Ok(());
            }
            "/clear" => {
                history.clear();
                self.conversation.clear();
                self.btw_notes.clear();
                self.conversation
                    .push(ConversationEntry::System("Gespräch zurückgesetzt".to_string()));
                return Ok(());
            }
            "/models" => {
                let mut lines = vec!["Verfügbare Modelle:".to_string()];
                for (name, profile) in cfg.sorted_profiles() {
                    let marker = if name == &self.active { " (aktiv)" } else { "" };
                    lines.push(format!("  {name} — {}{marker}", profile.model));
                }
                self.conversation
                    .push(ConversationEntry::System(lines.join("\n")));
                return Ok(());
            }
            "/status" => {
                let profile = &cfg.models[&self.active];
                let effort = self.reasoning_effort.as_deref().unwrap_or("(nicht gesetzt)");
                let lines = vec![
                    format!("Profil: {}", self.active),
                    format!("Modell: {}", profile.model),
                    format!("Reasoning-Effort: {effort}"),
                    format!("Gesprächsnachrichten: {}", history.len()),
                    format!("Side-Notes: {}", self.btw_notes.len()),
                    format!("Workspace: {}", cfg.tools.workspace.display()),
                ];
                self.conversation
                    .push(ConversationEntry::System(lines.join("\n")));
                return Ok(());
            }
            "/help" => {
                let lines = vec![
                    "Verfügbare Befehle:".to_string(),
                    "  /use <profil>     — Modell wechseln".to_string(),
                    "  /effort <level>   — Reasoning-Effort (off|low|high|xhigh)".to_string(),
                    "  /btw <note>       — Side-Note ans Modell".to_string(),
                    "  /compact          — Gespräch zusammenfassen".to_string(),
                    "  /status           — Status anzeigen".to_string(),
                    "  /models           — Modelle anzeigen".to_string(),
                    "  /tools            — Tools anzeigen".to_string(),
                    "  /retry            — Letzte Antwort neu generieren".to_string(),
                    "  /save             — Gespräch speichern".to_string(),
                    "  /auth             — KI konfigurieren (URL, Key)".to_string(),
                    "  /clear            — Gespräch zurücksetzen".to_string(),
                    "  /help             — Diese Hilfe".to_string(),
                    "  /quit             — Beenden".to_string(),
                ];
                self.conversation
                    .push(ConversationEntry::System(lines.join("\n")));
                return Ok(());
            }
            "/tools" => {
                let lines = vec![
                    "Verfügbare Tools:".to_string(),
                    "  read_file    — Datei lesen".to_string(),
                    "  list_dir     — Verzeichnis listen".to_string(),
                    "  write_file   — Datei schreiben".to_string(),
                    "  run_shell    — Shell-Befehl ausführen".to_string(),
                ];
                self.conversation
                    .push(ConversationEntry::System(lines.join("\n")));
                return Ok(());
            }
            "/auth" => {
                // Interaktives Konfigurationsmenü öffnen
                self.auth_menu = Some(AuthMenu {
                    selected_profile: 0,
                    editing: None,
                });
                return Ok(());
            }
            "/compact" => {
                if history.len() < 4 {
                    self.conversation.push(ConversationEntry::System(
                        "Gespräch zu kurz zum Kompaktieren".to_string(),
                    ));
                    return Ok(());
                }
                // Sicheren Split-Punkt finden: letzte Nutzer-Nachricht
                let split = history
                    .iter()
                    .rposition(|m| m.role == "user")
                    .unwrap_or(0);
                if split == 0 {
                    self.conversation.push(ConversationEntry::System(
                        "Kein sicherer Punkt zum Kompaktieren gefunden".to_string(),
                    ));
                    return Ok(());
                }
                // Alte Nachrichten zusammenfassen
                let old_count = history[..split].len();
                let mut transcript = String::new();
                for msg in &history[..split] {
                    let role = &msg.role;
                    let content = msg.text();
                    transcript.push_str(&format!("[{role}]: {content}\n"));
                }
                let client = match clients.get(&self.active) {
                    Some(c) => c,
                    None => {
                        self.conversation.push(ConversationEntry::System(
                            "Kein Client für aktives Profil".to_string(),
                        ));
                        return Ok(());
                    }
                };
                let request = vec![
                    Message::system("Fasse das folgende Gespräch zusammen. Bewahre wichtige Fakten, Entscheidungen und offene Aufgaben. Antworte kompakt auf Deutsch."),
                    Message::user(&transcript),
                ];
                match client.chat(&request, None, None).await {
                    Ok((summary_msg, _usage)) => {
                        let summary_text = summary_msg.text();
                        let summary_text = if summary_text.is_empty() {
                            "(keine Zusammenfassung)".to_string()
                        } else {
                            summary_text
                        };
                        let kept = history[split..].to_vec();
                        let kept_count = kept.len();
                        let summary_msg_text = format!(
                            "[Zusammenfassung des bisherigen Gesprächs]\n{summary_text}"
                        );
                        let mut new_history = vec![Message::user(&summary_msg_text)];
                        new_history.extend(kept);
                        *history = new_history;
                        self.conversation.push(ConversationEntry::System(format!(
                            "Gespräch komprimiert: {} → {} Nachrichten",
                            old_count + kept_count,
                            history.len()
                        )));
                    }
                    Err(e) => {
                        self.conversation.push(ConversationEntry::System(format!(
                            "Fehler beim Kompaktieren: {e:#}"
                        )));
                    }
                }
                return Ok(());
            }
            "/retry" => {
                if history.is_empty() {
                    self.conversation.push(ConversationEntry::System(
                        "Kein Gespräch zum Wiederholen".to_string(),
                    ));
                    return Ok(());
                }
                // Entferne die letzte Assistant-Nachricht
                if let Some(pos) = history.iter().rposition(|m| m.role == "assistant") {
                    history.remove(pos);
                    self.conversation.push(ConversationEntry::System(
                        "Letzte Antwort entfernt — sende die Nachricht erneut".to_string(),
                    ));
                }
                return Ok(());
            }
            "/save" => {
                let timestamp = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let filename = format!("claw-conversation-{timestamp}.json");
                match serde_json::to_string_pretty(history) {
                    Ok(json) => {
                        if let Err(e) = std::fs::write(&filename, json) {
                            self.conversation.push(ConversationEntry::System(format!(
                                "Fehler beim Speichern: {e}"
                            )));
                        } else {
                            self.conversation.push(ConversationEntry::System(format!(
                                "Gespräch gespeichert als: {filename}"
                            )));
                        }
                    }
                    Err(e) => {
                        self.conversation.push(ConversationEntry::System(format!(
                            "Fehler beim Serialisieren: {e}"
                        )));
                    }
                }
                return Ok(());
            }
            _ => {}
        }

        // Normale Nachricht
        self.conversation
            .push(ConversationEntry::User(input.clone()));
        history.push(Message::user(&input));

        // Side-Notes als System-Nachricht einfügen
        if !self.btw_notes.is_empty() {
            let notes = self.btw_notes.join("\n");
            history.push(Message::system(&format!("Side-Notes vom Nutzer:\n{notes}")));
            self.btw_notes.clear();
        }

        // Eigene Nachricht sofort anzeigen, bevor der Agent-Loop (blockiert) startet
        self.draw(cfg)?;

        let active = self.active.clone();
        let effort = self.reasoning_effort.clone();
        let ctx = AgentCtx {
            clients,
            cfg,
            active: &active,
        };

        // Agent läuft — Event-Handler für Tool-Calls, Delegationen, ask_user und
        // den Live-Status (Denkt…/Tool läuft/Token-Stats). Jeder Event wird
        // SOFORT in die Conversation bzw. Status-Bar geschrieben und gezeichnet.
        // Wichtig: Das ask_user-Popup löscht mit Clear den ganzen Screen. Gibt es
        // zurück, ohne neu zu zeichnen, und der Agent-Loop blockiert gleich beim
        // nächsten LLM-Call, dann steht der Popup-Screen eingefroren auf dem
        // Schirm — der Nutzer "steckt fest". Darum nach jedem Event neu zeichnen.
        match agent::run_turn_with_events(
            &ctx,
            history,
            &mut |_prompt: &str| Ok(true), // confirm: auto-approve für jetzt
            &mut |event: agent::AgentEvent| {
                match event {
                    agent::AgentEvent::ToolCall { name, args } => {
                        self.conversation.push(ConversationEntry::ToolCall {
                            name: name.to_string(),
                            args: args.to_string(),
                        });
                        let _ = self.draw(cfg);
                        Ok(agent::AskResponse { selected: String::new() })
                    }
                    agent::AgentEvent::Delegation { target, task } => {
                        self.conversation.push(ConversationEntry::Delegation {
                            target: target.to_string(),
                            task: task.to_string(),
                        });
                        let _ = self.draw(cfg);
                        Ok(agent::AskResponse { selected: String::new() })
                    }
                    agent::AgentEvent::AskUser(request) => {
                        let response = self.ask_user_popup(request, cfg)?;
                        // Frage + Antwort im Chat protokollieren ...
                        self.conversation.push(ConversationEntry::System(format!(
                            "❓ {} → {}",
                            request.question, response.selected
                        )));
                        // ... und das normale UI sofort wieder zeichnen, damit der
                        // Nutzer zurück im Chat ist, auch wenn der Agent-Loop jetzt
                        // (blockierend) den nächsten LLM-Call startet.
                        self.draw(cfg)?;
                        Ok(response)
                    }
                    // --- Live-Status-Events (kein Conversation-Eintrag) ---
                    agent::AgentEvent::Thinking => {
                        self.status = Some("Denkt nach…".to_string());
                        let _ = self.draw(cfg);
                        Ok(agent::AskResponse { selected: String::new() })
                    }
                    agent::AgentEvent::ToolRunning { name } => {
                        self.status = Some(format!("Führt Tool aus: {name}"));
                        let _ = self.draw(cfg);
                        Ok(agent::AskResponse { selected: String::new() })
                    }
                    agent::AgentEvent::Tokens { input, output } => {
                        self.last_tokens = Some((input, output));
                        let _ = self.draw(cfg);
                        Ok(agent::AskResponse { selected: String::new() })
                    }
                }
            },
            effort.as_deref(),
        )
        .await
        {
            Ok(text) => {
                // Finale Antwort des Modells in der Conversation anzeigen
                if !text.trim().is_empty() {
                    self.conversation
                        .push(ConversationEntry::Assistant(text));
                }
            }
            Err(e) => {
                self.conversation
                    .push(ConversationEntry::System(format!("Fehler: {e:#}")));
            }
        }

        // Nach dem Turn: Status zurücksetzen (idle)
        self.status = None;
        self.draw(cfg)?;

        Ok(())
    }

    /// Filtert die Command-Palette anhand der aktuellen Eingabe ("/xxx")
    fn update_command_palette(&mut self) {
        let query = self.input.trim_start_matches('/').to_lowercase();
        let filtered: Vec<CommandInfo> = COMMANDS
            .iter()
            .filter(|c| c.name.starts_with(&query))
            .cloned()
            .collect();
        if filtered.is_empty() {
            self.command_palette = None;
        } else {
            self.command_palette = Some(CommandPalette {
                query,
                selected_index: 0,
                filtered_commands: filtered,
            });
        }
    }

    /// Tastatur-Handling, solange die Command-Palette offen ist
    async fn handle_palette_key(
        &mut self,
        code: KeyCode,
        clients: &HashMap<String, LlmClient>,
        cfg: &Config,
        history: &mut Vec<Message>,
    ) -> Result<()> {
        match code {
            KeyCode::Esc => {
                self.command_palette = None;
            }
            KeyCode::Up => {
                if let Some(ref mut palette) = self.command_palette {
                    palette.selected_index = palette.selected_index.saturating_sub(1);
                }
            }
            KeyCode::Down => {
                if let Some(ref mut palette) = self.command_palette {
                    let max = palette.filtered_commands.len().saturating_sub(1);
                    if palette.selected_index < max {
                        palette.selected_index += 1;
                    }
                }
            }
            KeyCode::Enter => {
                let selected = self
                    .command_palette
                    .as_ref()
                    .and_then(|p| p.filtered_commands.get(p.selected_index))
                    .cloned();
                if let Some(cmd) = selected {
                    self.command_palette = None;
                    if cmd.usage.contains('<') {
                        // Befehl mit Argument: nur einfügen, Nutzer ergänzt sie
                        self.input = format!("/{}", cmd.name);
                        self.input.push(' ');
                    } else {
                        // Befehl ohne Argument: direkt ausführen
                        let input = format!("/{}", cmd.name);
                        self.input.clear();
                        self.handle_input(input, clients, cfg, history).await?;
                    }
                }
            }
            KeyCode::Char(c) => {
                self.input.push(c);
                self.update_command_palette();
            }
            KeyCode::Backspace => {
                self.input.pop();
                if self.input.starts_with('/') {
                    self.update_command_palette();
                } else {
                    self.command_palette = None;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Tastatur-Handling, solange das /auth-Menü offen ist.
    /// Zwei Ebenen: Profilauswahl (Liste) und Bearbeitungsformular.
    async fn handle_auth_menu_key(
        &mut self,
        code: KeyCode,
        clients: &mut HashMap<String, LlmClient>,
        cfg: &mut Config,
    ) -> Result<()> {
        // Menü herausnehmen, damit wir self.auth_menu nicht dauerhaft leihen
        let mut menu = match self.auth_menu.take() {
            Some(m) => m,
            None => return Ok(()),
        };

        let mut messages: Vec<String> = vec![];
        let mut close_menu = false;
        let mut stop_editing = false;

        if let Some(edit) = menu.editing.as_mut() {
            // ---- Modell-Auswahl-Liste (wenn aktiv) ----
            if edit.model_picker_active {
                match code {
                    KeyCode::Esc => {
                        edit.model_picker_active = false;
                        edit.model_suggestions.clear();
                    }
                    KeyCode::Up => {
                        edit.selected_model_index = edit.selected_model_index.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        if edit.selected_model_index + 1 < edit.model_suggestions.len() {
                            edit.selected_model_index += 1;
                        }
                    }
                    KeyCode::Enter => {
                        // Ausgewähltes Modell übernehmen ...
                        if let Some(model) = edit.model_suggestions.get(edit.selected_model_index).cloned() {
                            edit.model = model;
                        }
                        edit.model_picker_active = false;
                        edit.model_suggestions.clear();
                        edit.selected_field = 1;
                        // ... und sofort speichern, damit die Auswahl wirkt.
                        // Werte klonen, damit kein Borrow-Konflikt mit cfg/clients entsteht.
                        let (name, url, model, api_key) = (
                            edit.name.clone(),
                            edit.url.clone(),
                            edit.model.clone(),
                            edit.api_key.clone(),
                        );
                        apply_profile_changes(
                            &name, &url, &model, &api_key,
                            None, None,
                            cfg, clients, &mut messages,
                        );
                        stop_editing = true;
                    }
                    _ => {}
                }
            } else if edit.tool_selection_active {
            // ---- Tool-Auswahl-Modus: Ja/Nein pro Tool ----
            match code {
                KeyCode::Esc => {
                    edit.tool_selection_active = false;
                }
                KeyCode::Up => {
                    edit.tool_selected_index = edit.tool_selected_index.saturating_sub(1);
                }
                KeyCode::Down => {
                    if edit.tool_selected_index + 1 < edit.tool_selection.len() {
                        edit.tool_selected_index += 1;
                    }
                }
                KeyCode::Char(' ') => {
                    // Leertaste: Tool toggeln
                    if let Some((_, active)) = edit
                        .tool_selection
                        .get_mut(edit.tool_selected_index)
                    {
                        *active = !*active;
                    }
                }
                KeyCode::Enter => {
                    // Enter: Tool toggeln (alternative zu Leertaste)
                    if let Some((_, active)) = edit
                        .tool_selection
                        .get_mut(edit.tool_selected_index)
                    {
                        *active = !*active;
                    }
                }
                _ => {}
            }
            } else {
            // ---- Bearbeitungsformular ----
            match code {
                KeyCode::Esc => {
                    stop_editing = true;
                    messages.push("Bearbeitung abgebrochen".to_string());
                }
                KeyCode::Up => {
                    edit.selected_field = edit.selected_field.saturating_sub(1);
                }
                KeyCode::Down => {
                    if edit.selected_field < 4 {
                        edit.selected_field += 1;
                    }
                }
                KeyCode::Char(c) => {
                    match edit.selected_field {
                        0 => edit.url.push(c),
                        1 => edit.model.push(c),
                        2 => edit.api_key.push(c),
                        _ => edit.recommended_tasks.push(c),
                    }
                }
                KeyCode::Backspace => {
                    match edit.selected_field {
                        0 => {
                            edit.url.pop();
                        }
                        1 => {
                            edit.model.pop();
                        }
                        2 => {
                            edit.api_key.pop();
                        }
                        _ => {
                            edit.recommended_tasks.pop();
                        }
                    }
                }
                KeyCode::Enter => {
                    if edit.selected_field == 0 || edit.selected_field == 1 {
                        // Enter auf URL- oder Modell-Feld: Server abfragen und die
                        // dort installierten Modelle vorschlagen.
                        let url = edit.url.clone();
                        let api_key = edit.api_key.clone();
                        match fetch_models(&url, &api_key).await {
                            Ok(models) => {
                                if models.is_empty() {
                                    messages.push(format!(
                                        "Server '{url}' lieferte keine Modelle"
                                    ));
                                } else {
                                    edit.model_suggestions = models;
                                    edit.selected_model_index = 0;
                                    edit.model_picker_active = true;
                                    messages.push(format!(
                                        "{} Modelle von '{url}' gefunden — ↑/↓ wählen, Enter übernehmen",
                                        edit.model_suggestions.len()
                                    ));
                                }
                            }
                            Err(e) => {
                                messages.push(format!(
                                    "Modelle von '{url}' konnten nicht geladen werden: {e:#}"
                                ));
                            }
                        }
                    } else if edit.selected_field == 3 {
                        // Enter auf "Erlaubte Tools": interaktive Tool-Auswahl starten
                        edit.tool_selection_active = true;
                        edit.tool_selected_index = 0;
                    } else if edit.selected_field == 4 {
                        // Enter auf letztes Feld (recommended_tasks): Werte speichern
                        let allowed_tools: Vec<String> = edit
                            .tool_selection
                            .iter()
                            .filter(|(_, active)| *active)
                            .map(|(name, _)| name.clone())
                            .collect();
                        let (name, url, model, api_key, allowed_tools, recommended_tasks) = (
                            edit.name.clone(),
                            edit.url.clone(),
                            edit.model.clone(),
                            edit.api_key.clone(),
                            if allowed_tools.is_empty() {
                                None
                            } else {
                                Some(allowed_tools)
                            },
                            if edit.recommended_tasks.is_empty() {
                                None
                            } else {
                                Some(edit.recommended_tasks.clone())
                            },
                        );
                        apply_profile_changes(
                            &name,
                            &url,
                            &model,
                            &api_key,
                            allowed_tools.as_deref(),
                            recommended_tasks.as_deref(),
                            cfg,
                            clients,
                            &mut messages,
                        );
                        stop_editing = true;
                    }
                }
                _ => {}
            }
            }
        } else {
            // ---- Profil-Liste ----
            let count = cfg.models.len();
            match code {
                KeyCode::Esc => {
                    close_menu = true;
                }
                KeyCode::Up => {
                    menu.selected_profile = menu.selected_profile.saturating_sub(1);
                }
                KeyCode::Down => {
                    if menu.selected_profile + 1 < count {
                        menu.selected_profile += 1;
                    }
                }
                KeyCode::Enter => {
                    // Bearbeitungsformular für das markierte Profil öffnen
                    let names: Vec<String> = cfg
                        .sorted_profiles()
                        .into_iter()
                        .map(|(n, _)| n.clone())
                        .collect();
                    if let Some(name) = names.get(menu.selected_profile) {
                        if let Some(profile) = cfg.models.get(name) {
                            // Tool-Auswahl initialisieren: alle Basis-Tools mit Ja/Nein-Status
                            let all_tool_names: Vec<String> = tools::base_definitions()
                                .iter()
                                .map(|d| d.function.name.clone())
                                .collect();
                            let allowed_set: std::collections::HashSet<String> = profile
                                .allowed_tools
                                .as_ref()
                                .map(|v| v.iter().cloned().collect())
                                .unwrap_or_default();
                            let tool_selection: Vec<(String, bool)> = all_tool_names
                                .iter()
                                .map(|name| (name.clone(), allowed_set.contains(name)))
                                .collect();
                            let allowed_tools_str = profile
                                .allowed_tools
                                .as_ref()
                                .map(|v| v.join(", "))
                                .unwrap_or_default();
                            menu.editing = Some(EditProfile {
                                name: name.clone(),
                                url: profile.url.clone(),
                                model: profile.model.clone(),
                                api_key: profile.api_key.clone(),
                                allowed_tools: allowed_tools_str,
                                recommended_tasks: profile
                                    .recommended_tasks
                                    .clone()
                                    .unwrap_or_default(),
                                recommended_tools: profile
                                    .recommended_tools
                                    .clone()
                                    .unwrap_or_default(),
                                selected_field: 0,
                                model_suggestions: vec![],
                                selected_model_index: 0,
                                model_picker_active: false,
                                tool_selection_active: false,
                                tool_selection,
                                tool_selected_index: 0,
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        if stop_editing {
            menu.editing = None;
        }
        if !close_menu {
            self.auth_menu = Some(menu);
        }

        for msg in messages {
            self.conversation
                .push(ConversationEntry::System(msg));
        }

        Ok(())
    }

    fn confirm(&mut self, _prompt: &str) -> Result<bool> {
        // TODO: In der TUI sollten wir eine Bestätigungs-UI anzeigen
        // Für jetzt: automatisch bestätigen (kann später verbessert werden)
        Ok(true)
    }

    fn ask_user_popup(
        &mut self,
        request: &agent::AskRequest,
        cfg: &Config,
    ) -> Result<agent::AskResponse> {
        use crossterm::event::{self, Event, KeyCode, KeyEvent};

        let mut selected_index = 0;
        let mut custom_input = String::new();
        let mut mode = if request.options.is_empty() { "custom" } else { "options" };

        loop {
            // Render-Daten klonen (wie in draw()), damit die Closure in
            // terminal.draw() self nicht ausleiht.
            let conversation = self.conversation.clone();
            let input = self.input.clone();
            let scroll_offset = self.scroll_offset;
            let active = self.active.clone();

            // Popup über dem normalen Chat zeichnen (kein Clear mehr — so bleibt
            // der Chat sichtbar und der Nutzer "steckt" optisch nie im Popup).
            self.terminal.draw(|f| {
                render_ui(
                    f,
                    cfg,
                    &conversation,
                    &input,
                    &mut self.input_scroll_offset,
                    scroll_offset,
                    &active,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                );

                let area = f.area();

                // Popup-Bereich berechnen
                let popup_width = 60.min(area.width.saturating_sub(4));
                let popup_height = (request.options.len() as u16 + 8).min(area.height.saturating_sub(4));
                let popup_x = (area.width.saturating_sub(popup_width)) / 2;
                let popup_y = (area.height.saturating_sub(popup_height)) / 2;
                let popup_area = ratatui::layout::Rect::new(popup_x, popup_y, popup_width, popup_height);
                
                // Popup-Rahmen
                let block = ratatui::widgets::Block::default()
                    .borders(ratatui::widgets::Borders::ALL)
                    .title(" Frage ")
                    .style(ratatui::style::Style::default().fg(ratatui::style::Color::Cyan));
                f.render_widget(block, popup_area);
                
                // Inhalt zeichnen
                let mut y = popup_y + 1;
                
                // Frage
                let question_text = ratatui::text::Text::from(ratatui::text::Line::from(
                    request.question.clone()
                ));
                let question_widget = ratatui::widgets::Paragraph::new(question_text)
                    .style(ratatui::style::Style::default().fg(ratatui::style::Color::White));
                f.render_widget(
                    question_widget,
                    ratatui::layout::Rect::new(popup_x + 2, y, popup_width.saturating_sub(4), 1)
                );
                y += 2;
                
                // Optionen
                if mode == "options" {
                    for (i, option) in request.options.iter().enumerate() {
                        let prefix = if i == selected_index { "> " } else { "  " };
                        let style = if i == selected_index {
                            ratatui::style::Style::default()
                                .fg(ratatui::style::Color::Yellow)
                                .add_modifier(ratatui::style::Modifier::BOLD)
                        } else {
                            ratatui::style::Style::default()
                        };
                        let option_text = ratatui::text::Text::from(ratatui::text::Line::from(
                            format!("{prefix}{}. {option}", i + 1)
                        ));
                        let option_widget = ratatui::widgets::Paragraph::new(option_text).style(style);
                        f.render_widget(
                            option_widget,
                            ratatui::layout::Rect::new(popup_x + 2, y, popup_width.saturating_sub(4), 1)
                        );
                        y += 1;
                    }
                    y += 1;
                }
                
                // Custom-Input-Feld
                let input_label = if mode == "custom" { "Eingabe: " } else { "Oder eigene Antwort: " };
                let input_text = ratatui::text::Text::from(ratatui::text::Line::from(
                    format!("{input_label}{custom_input}_")
                ));
                let input_widget = ratatui::widgets::Paragraph::new(input_text)
                    .style(ratatui::style::Style::default().fg(ratatui::style::Color::Green));
                f.render_widget(
                    input_widget,
                    ratatui::layout::Rect::new(popup_x + 2, y, popup_width.saturating_sub(4), 1)
                );
                y += 2;
                
                // Hilfe
                let help_text = ratatui::text::Text::from(ratatui::text::Line::from(
                    "↑/↓: Navigieren | Enter: Auswählen | Esc: Abbrechen | Tippen: Eigene Antwort"
                ));
                let help_widget = ratatui::widgets::Paragraph::new(help_text)
                    .style(ratatui::style::Style::default().fg(ratatui::style::Color::DarkGray));
                f.render_widget(
                    help_widget,
                    ratatui::layout::Rect::new(popup_x + 2, y, popup_width.saturating_sub(4), 1)
                );
            })?;
            
            // Eingabe verarbeiten
            if event::poll(std::time::Duration::from_millis(100))? {
                if let Event::Key(KeyEvent { code, .. }) = event::read()? {
                    match code {
                        KeyCode::Esc => {
                            return Ok(agent::AskResponse {
                                selected: "(abgebrochen)".to_string(),
                            });
                        }
                        KeyCode::Up => {
                            if mode == "options" && selected_index > 0 {
                                selected_index -= 1;
                            }
                        }
                        KeyCode::Down => {
                            if mode == "options" && selected_index < request.options.len() - 1 {
                                selected_index += 1;
                            }
                        }
                        KeyCode::Enter => {
                            if mode == "options" {
                                return Ok(agent::AskResponse {
                                    selected: request.options[selected_index].clone(),
                                });
                            } else if !custom_input.trim().is_empty() {
                                return Ok(agent::AskResponse {
                                    selected: custom_input.trim().to_string(),
                                });
                            }
                        }
                        KeyCode::Char(c) => {
                            custom_input.push(c);
                            mode = "custom";
                        }
                        KeyCode::Backspace => {
                            custom_input.pop();
                        }
                        _ => {}
                    }
                }
            }
        }
    }

}

fn render_ui(
    f: &mut ratatui::Frame,
    cfg: &Config,
    conversation: &[ConversationEntry],
    input: &str,
    input_scroll_offset: &mut u16,
    scroll_offset: usize,
    active: &str,
    palette: Option<&CommandPalette>,
    auth_menu: Option<&AuthMenu>,
    status: Option<&str>,
    last_tokens: Option<(u64, u64)>,
    selection: Option<&((u16, u16), (u16, u16))>,
    copy_message: Option<&str>,
) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // Status bar
            Constraint::Min(0),    // Conversation
            Constraint::Length(6), // Input (mehr Zeilen für Umbruch)
        ])
        .split(f.area());

    // Status bar: Profil + Workspace + Live-Status + Token-Stats
    let profile = &cfg.models[active];
    let mut status_text = format!(
        "claw — {active} ({}) | Workspace: {}",
        profile.model,
        cfg.tools.workspace.display()
    );
    // Live-Status (Denkt nach… / Führt Tool aus: …)
    if let Some(s) = status {
        status_text.push_str(&format!("  |  ⏳ {s}"));
    }
    // Token-Stats der letzten LLM-Anfrage
    if let Some((input, output)) = last_tokens {
        status_text.push_str(&format!("  |  Tokens: {input}→{output}"));
    }
    let status_widget = Paragraph::new(status_text)
        .block(Block::default().borders(Borders::ALL))
        .style(Style::default().fg(Color::Cyan));
    f.render_widget(status_widget, chunks[0]);

    // Conversation
    let mut lines = vec![];
    for entry in conversation {
        match entry {
            ConversationEntry::User(text) => {
                lines.push(Line::from(vec![
                    Span::styled("you > ", Style::default().fg(Color::Green)),
                    Span::raw(text),
                ]));
            }
            ConversationEntry::Assistant(text) => {
                lines.push(Line::from(vec![
                    Span::styled("claw > ", Style::default().fg(Color::Blue)),
                    Span::raw(text),
                ]));
            }
            ConversationEntry::ToolCall { name, args } => {
                lines.push(Line::from(vec![
                    Span::styled("  ⚙ ", Style::default().fg(Color::Yellow)),
                    Span::raw(format!("{name} {args}")),
                ]));
            }
            ConversationEntry::Delegation { target, task } => {
                lines.push(Line::from(vec![
                    Span::styled("  ⚡ ", Style::default().fg(Color::Magenta)),
                    Span::raw(format!("delegate_to_{target}: {task}")),
                ]));
            }
            ConversationEntry::System(text) => {
                lines.push(Line::from(vec![
                    Span::styled("  ℹ ", Style::default().fg(Color::Gray)),
                    Span::raw(text),
                ]));
            }
        }
        // 2 Leerzeilen Abstand, damit Nachrichten nicht direkt untereinander stehen
        lines.push(Line::from(""));
        lines.push(Line::from(""));
    }

    let conversation_widget = Paragraph::new(lines)
        .block(Block::default().borders(Borders::ALL).title("Conversation"))
        .wrap(Wrap { trim: false })
        .scroll((scroll_offset as u16, 0));
    f.render_widget(conversation_widget, chunks[1]);

    // Input: Text wird umgebrochen, damit lange Nachrichten nicht am
    // Bildschirmrand verschwinden (Punkt 1).
    // Scroll-Offset anpassen, damit der Cursor (am Ende des Textes) sichtbar bleibt.
    let input_width = chunks[2].width.saturating_sub(2) as usize;
    let total_lines = wrapped_line_count(input, input_width);
    let visible_lines = chunks[2].height.saturating_sub(2) as usize;
    if total_lines > visible_lines {
        *input_scroll_offset = (total_lines - visible_lines) as u16;
    } else {
        *input_scroll_offset = 0;
    }
    let input_widget = Paragraph::new(input)
        .block(Block::default().borders(Borders::ALL).title("Input"))
        .wrap(Wrap { trim: false })
        .scroll((*input_scroll_offset, 0))
        .style(Style::default().fg(Color::White));
    f.render_widget(input_widget, chunks[2]);

    // Cursor im Eingabefeld anzeigen (kleines weißes Kästen wie in OpenCode),
    // und mit dem Scroll-Offset mitlaufen (Punkt 7 + Input-Scroll).
    let cursor_x = chunks[2].x
        + 1
        + (input.chars().count() as u16).min(chunks[2].width.saturating_sub(2));
    let cursor_line = total_lines.saturating_sub(1).saturating_sub(*input_scroll_offset as usize);
    let cursor_y = chunks[2].y + 1 + cursor_line.min(visible_lines.saturating_sub(1)) as u16;
    f.set_cursor_position((cursor_x, cursor_y));

    // Text-Selection überlagern: markierte Zellen hervorheben. Wir lesen die
    // bereits gerenderten Zellen aus dem Buffer und geben ihnen eine
    // Highlight-Farbe — so wird exakt markiert, was der Nutzer sieht.
    if let Some(&((sx, sy), (ex, ey))) = selection {
        let buffer = f.buffer_mut();
        let width = buffer.area().width.saturating_sub(1);
        for y in sy..=ey {
            let x_start = if y == sy { sx } else { 0 };
            let x_end = if y == ey { ex } else { width };
            for x in x_start..=x_end.min(width) {
                if let Some(cell) = buffer.cell_mut((x, y)) {
                    cell.set_style(cell.style().bg(Color::DarkGray));
                }
            }
        }
    }

    // Kopieren-Statusmeldung (unten rechts, über dem Input)
    if let Some(msg) = copy_message {
        let area = f.area();
        let msg_width = (msg.chars().count() + 2) as u16;
        let popup = ratatui::layout::Rect {
            x: area.width.saturating_sub(msg_width + 1),
            y: area.height.saturating_sub(2),
            width: msg_width,
            height: 1,
        };
        f.render_widget(
            Paragraph::new(format!(" {msg} "))
                .style(Style::default().fg(Color::Black).bg(Color::Green)),
            popup,
        );
    }

    // Command-Palette Overlay (über dem Input, im Conversation-Bereich)
    if let Some(palette) = palette {
        if !palette.filtered_commands.is_empty() {
            let popup_height = (palette.filtered_commands.len() as u16 + 2)
                .min(chunks[1].height.saturating_sub(2));
            let popup_area = ratatui::layout::Rect {
                x: chunks[2].x + 1,
                y: chunks[2].y.saturating_sub(popup_height),
                width: 55.min(chunks[2].width.saturating_sub(2)),
                height: popup_height,
            };
            f.render_widget(ratatui::widgets::Clear, popup_area);
            let block = ratatui::widgets::Block::default()
                .borders(ratatui::widgets::Borders::ALL)
                .title(" Befehle — ↑/↓ wählen · Enter · Esc ");
            f.render_widget(block, popup_area);
            for (i, cmd) in palette.filtered_commands.iter().enumerate() {
                let selected = i == palette.selected_index;
                let style = if selected {
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(ratatui::style::Modifier::BOLD)
                } else {
                    Style::default()
                };
                let prefix = if selected { "> " } else { "  " };
                let line = Line::from(vec![
                    Span::styled(format!("{prefix}/{}", cmd.name), style),
                    Span::styled(
                        format!("  {}", cmd.description),
                        Style::default().fg(Color::DarkGray),
                    ),
                ]);
                f.render_widget(
                    Paragraph::new(line),
                    ratatui::layout::Rect {
                        x: popup_area.x + 1,
                        y: popup_area.y + 1 + i as u16,
                        width: popup_area.width.saturating_sub(2),
                        height: 1,
                    },
                );
            }
        }
    }

    // /auth-Menü Overlay (zentriertes Popup)
    if let Some(menu) = auth_menu {
        let area = f.area();
        let mut lines: Vec<Line> = vec![];
        let mut title = " KI konfigurieren ".to_string();

        match &menu.editing {
            None => {
                // Profilauswahl-Liste
                for (i, (name, profile)) in cfg.sorted_profiles().iter().enumerate() {
                    let selected = i == menu.selected_profile;
                    let prefix = if selected { "> " } else { "  " };
                    let style = if selected {
                        Style::default()
                            .fg(Color::Yellow)
                            .add_modifier(ratatui::style::Modifier::BOLD)
                    } else {
                        Style::default()
                    };
                    lines.push(Line::from(vec![
                        Span::styled(format!("{prefix}{name}"), style),
                    ]));
                }
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "↑/↓: wählen · Enter: bearbeiten · Esc: schließen",
                    Style::default().fg(Color::DarkGray),
                )));
            }
            Some(edit) => {
                if edit.model_picker_active {
                    // ---- Modell-Auswahl-Liste ----
                    title = format!(" Modelle von '{}' ", edit.url);
                    for (i, model) in edit.model_suggestions.iter().enumerate() {
                        let selected = i == edit.selected_model_index;
                        let prefix = if selected { "> " } else { "  " };
                        let style = if selected {
                            Style::default()
                                .fg(Color::Yellow)
                                .add_modifier(ratatui::style::Modifier::BOLD)
                        } else {
                            Style::default()
                        };
                        lines.push(Line::from(Span::styled(
                            format!("{prefix}{model}"),
                            style,
                        )));
                    }
                    lines.push(Line::from(""));
                    lines.push(Line::from(Span::styled(
                        "↑/↓: wählen · Enter: übernehmen + speichern · Esc: abbrechen",
                        Style::default().fg(Color::DarkGray),
                    )));
                } else if edit.tool_selection_active {
                    // ---- Tool-Auswahl: Ja/Nein pro Tool ----
                    title = format!(" Erlaubte Tools für '{}' ", edit.name);
                    for (i, (tool_name, active)) in edit.tool_selection.iter().enumerate() {
                        let selected = i == edit.tool_selected_index;
                        let checkbox = if *active { "[x]" } else { "[ ]" };
                        let prefix = if selected { "> " } else { "  " };
                        let empfohlen = if edit.recommended_tools.contains(tool_name) {
                            " (empfohlen)"
                        } else {
                            ""
                        };
                        let style = if selected {
                            Style::default()
                                .fg(Color::Yellow)
                                .add_modifier(ratatui::style::Modifier::BOLD)
                        } else if *active {
                            Style::default().fg(Color::Green)
                        } else {
                            Style::default().fg(Color::DarkGray)
                        };
                        lines.push(Line::from(vec![
                            Span::styled(format!("{prefix}{checkbox}"), style),
                            Span::raw(format!(" {}{}", tool_name, empfohlen)),
                        ]));
                    }
                    lines.push(Line::from(""));
                    lines.push(Line::from(Span::styled(
                        "↑/↓: wählen · Leer/Enter: an/aus · Esc: zurück zum Formular",
                        Style::default().fg(Color::DarkGray),
                    )));
                } else {
                    // ---- Bearbeitungsformular ----
                    title = format!(" Profil '{}' bearbeiten ", edit.name);
                    let fields: Vec<(&str, &str)> = vec![
                        ("URL", edit.url.as_str()),
                        ("Modell", edit.model.as_str()),
                        ("API-Key", edit.api_key.as_str()),
                        ("Erlaubte Tools", edit.allowed_tools.as_str()),
                        ("Empf. Aufgaben", edit.recommended_tasks.as_str()),
                    ];
                    for (i, (label, value)) in fields.iter().enumerate() {
                        let selected = i == edit.selected_field;
                        let prefix = if selected { "> " } else { "  " };
                        let label_style = if selected {
                            Style::default()
                                .fg(Color::Yellow)
                                .add_modifier(ratatui::style::Modifier::BOLD)
                        } else {
                            Style::default().fg(Color::Cyan)
                        };
                        let cursor = if selected { "_" } else { "" };
                        lines.push(Line::from(vec![
                            Span::styled(format!("{prefix}{label}:"), label_style),
                            Span::raw(format!(" {value}{cursor}")),
                        ]));
                    }
                    lines.push(Line::from(""));
                    lines.push(Line::from(Span::styled(
                        "↑/↓: Feld · tippen: ändern · Enter auf URL/Modell: Modelle laden · Enter auf 'Erlaubte Tools': Tool-Auswahl · Enter auf letztes Feld: speichern · Esc: abbrechen",
                        Style::default().fg(Color::DarkGray),
                    )));
                }
            }
        }
        let popup_width = 62.min(area.width.saturating_sub(4));
        let popup_height = (lines.len() as u16 + 4).min(area.height.saturating_sub(4));
        let popup_x = (area.width.saturating_sub(popup_width)) / 2;
        let popup_y = (area.height.saturating_sub(popup_height)) / 2;
        let popup_area = ratatui::layout::Rect::new(popup_x, popup_y, popup_width, popup_height);

        // Nur den Popup-Bereich freiräumen, Conversation drumherum bleibt sichtbar
        f.render_widget(ratatui::widgets::Clear, popup_area);
        let block = Block::default()
            .borders(Borders::ALL)
            .title(title)
            .style(Style::default().fg(Color::Magenta));
        f.render_widget(block, popup_area);

        // Inhalt zeichnen
        for (i, line) in lines.iter().enumerate() {
            f.render_widget(
                Paragraph::new(line.clone()),
                ratatui::layout::Rect::new(
                    popup_x + 2,
                    popup_y + 1 + i as u16,
                    popup_width.saturating_sub(4),
                    1,
                ),
            );
        }
    }
}

/// Baut die Anzeigetexte der Conversation NACH dem Rendering-Format auf:
/// pro Eintrag der Text + 2 Leerzeilen Abstand (wie in render_ui).
fn conversation_display_lines(conversation: &[ConversationEntry]) -> Vec<String> {
    let mut lines = Vec::new();
    for entry in conversation {
        let text = match entry {
            ConversationEntry::User(t) => format!("you > {t}"),
            ConversationEntry::Assistant(t) => format!("claw > {t}"),
            ConversationEntry::ToolCall { name, args } => format!("  ⚙ {name} {args}"),
            ConversationEntry::Delegation { target, task } => {
                format!("  ⚡ delegate_to_{target}: {task}")
            }
            ConversationEntry::System(t) => format!("  ℹ {t}"),
        };
        lines.push(text);
        lines.push(String::new());
        lines.push(String::new());
    }
    lines
}

/// Zählt die Zeilen, die der Inhalt NACH Word-Wrapping in `width` Spalten
/// einnimmt. Wird für Stick-to-Bottom gebraucht, um zu wissen, wie weit unten
/// der Inhalt endet. Nutzt eine eigene Word-Wrap-Logik (ratatuis WordWrapper
/// ist privat), die dem ratatui-Verhalten folgt: Zeilen werden an Wortgrenzen
/// umgebrochen, eine Zeile die nicht in die Breite passt, wird hart geteilt.
fn conversation_height(conversation: &[ConversationEntry], width: usize) -> usize {
    let width = width.max(1);
    conversation_display_lines(conversation)
        .iter()
        .map(|line| wrapped_line_count(line, width))
        .sum()
}

/// Gibt an, wie viele Zeilen `text` in `width` Spalten durch Word-Wrapping
/// entsteht. Entspricht ratatuis WordWrapper-Verhalten.
fn wrapped_line_count(text: &str, width: usize) -> usize {
    if text.is_empty() {
        return 1;
    }
    let mut count = 0;
    let mut current = 0usize;
    for word in text.split_inclusive(' ') {
        let word_len = word.chars().count();
        if current + word_len <= width {
            current += word_len;
        } else {
            // Wort passt nicht mehr in die aktuelle Zeile -> neue Zeile anfangen
            count += 1;
            if word_len > width {
                // Ein einzelnes Wort ist länger als die Breite -> hart umbrechen
                let full_blocks = word_len / width;
                let remainder = word_len % width;
                count += full_blocks.saturating_sub(1);
                current = remainder;
            } else {
                // Wort beginnt eine neue Zeile
                current = word_len;
            }
        }
    }
    count + 1 // letzte Zeile (auch wenn sie leer ist)
}

/// Übernimmt die Formular-Werte in das Profil, speichert die Config und baut
/// den LLM-Client live neu. Wird beim Speichern (Enter auf letztes Feld) UND
/// beim Auto-Save nach der Modellauswahl genutzt.
///
/// `allowed_tools` und `recommended_tasks` sind optional: Nur wenn `Some`,
/// werden sie überschrieben. Bei `None` bleiben die bestehenden Werte erhalten.
fn apply_profile_changes(
    name: &str,
    url: &str,
    model: &str,
    api_key: &str,
    allowed_tools: Option<&[String]>,
    recommended_tasks: Option<&str>,
    cfg: &mut Config,
    clients: &mut HashMap<String, LlmClient>,
    messages: &mut Vec<String>,
) {
    if let Some(profile) = cfg.models.get_mut(name) {
        profile.url = url.to_string();
        profile.model = model.to_string();
        profile.api_key = api_key.to_string();
        if let Some(tools) = allowed_tools {
            if !tools.is_empty() {
                profile.allowed_tools = Some(tools.to_vec());
            }
        }
        if let Some(tasks) = recommended_tasks {
            if !tasks.is_empty() {
                profile.recommended_tasks = Some(tasks.to_string());
            }
        }
    }
    match cfg.save() {
        Ok(()) => messages.push(format!(
            "Profil '{name}' in {} gespeichert",
            cfg.path.display()
        )),
        Err(e) => messages.push(format!("Fehler beim Speichern: {e:#}")),
    }
    // Client live neu bauen, damit die Änderung sofort wirkt
    if let Some(profile) = cfg.models.get(name) {
        match LlmClient::from_profile(profile) {
            Ok(client) => {
                clients.insert(name.to_string(), client);
                messages.push(format!("Client für '{name}' neu gebaut"));
            }
            Err(e) => {
                messages.push(format!("Fehler beim Client-Bau: {e:#}"));
            }
        }
    }
}

/// Fragt einen OpenAI-kompatiblen Server nach seinen installierten Modellen ab.
/// GET {url}/models mit optionalem Bearer-Token. Gibt die Modell-IDs zurück.
async fn fetch_models(base_url: &str, api_key: &str) -> Result<Vec<String>> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()?;
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let mut builder = client.get(&url);
    if !api_key.is_empty() {
        builder = builder.bearer_auth(api_key);
    }
    let response = builder.send().await?;
    let status = response.status();
    let body = response.text().await?;
    if !status.is_success() {
        anyhow::bail!("Server antwortete mit {status}: {body}");
    }
    let parsed: serde_json::Value = serde_json::from_str(&body)?;
    let models = parsed
        .get("data")
        .and_then(|d| d.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.get("id").and_then(|id| id.as_str()))
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();
    Ok(models)
}

impl Drop for Tui {
    fn drop(&mut self) {
        disable_raw_mode().unwrap();
        execute!(
            self.terminal.backend_mut(),
            LeaveAlternateScreen,
            DisableMouseCapture
        )
        .unwrap();
        self.terminal.show_cursor().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapped_line_count_short_text_is_one_line() {
        assert_eq!(wrapped_line_count("hello", 10), 1);
        assert_eq!(wrapped_line_count("", 10), 1);
    }

    #[test]
    fn wrapped_line_count_wraps_at_word_boundary() {
        // "hello world" = 11 Zeichen, bei Breite 10 -> 2 Zeilen
        assert_eq!(wrapped_line_count("hello world", 10), 2);
        // bei Breite 11 -> genau 1 Zeile
        assert_eq!(wrapped_line_count("hello world", 11), 1);
    }

    #[test]
    fn wrapped_line_count_hard_breaks_long_word() {
        // Ein 25-Zeichen-Wort bei Breite 10 -> 3 Zeilen (10+10+5)
        let long = "a".repeat(25);
        assert_eq!(wrapped_line_count(&long, 10), 3);
    }

    #[test]
    fn conversation_height_counts_spacing() {
        // Ein Eintrag = Text + 2 Leerzeilen. Bei kurzem Text (1 Zeile) = 3 Zeilen.
        let conv = vec![ConversationEntry::User("hi".to_string())];
        assert_eq!(conversation_height(&conv, 80), 3);
        // Zwei Einträge = 6 Zeilen
        let conv = vec![
            ConversationEntry::User("hi".to_string()),
            ConversationEntry::Assistant("hello".to_string()),
        ];
        assert_eq!(conversation_height(&conv, 80), 6);
    }

    #[test]
    fn conversation_height_accounts_for_wrapping() {
        // Ein langer Text, der bei Breite 10 in mehrere Zeilen umgebrochen wird.
        // Der Anzeigetext ist "you > hello world foo bar" = 24 Zeichen.
        let conv = vec![ConversationEntry::User("hello world foo bar".to_string())];
        // Word-Wrap bei Breite 10 ergibt 4 Zeilen (siehe wrapped_line_count),
        // plus 2 Leerzeilen Abstand = 6.
        assert_eq!(conversation_height(&conv, 10), 6);
    }
}