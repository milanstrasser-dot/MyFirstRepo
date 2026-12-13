use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::config::Config;
use crate::llm::{LlmClient, Message, ToolCall};
use crate::tools;

/// Sicherheitsnetz: stoppt den Agenten, wenn er nie zu einer Textantwort kommt.
const MAX_STEPS: usize = 25;

/// Maximale Delegationstiefe: brain(0) → coder(1) → gui(2) → ... stoppt hier.
/// Verhindert Endlosschleifen, wenn Modelle sich gegenseitig delegieren.
const MAX_DELEGATION_DEPTH: usize = 3;

/// Alles, was der Agent für einen Turn braucht.
pub struct AgentCtx<'a> {
    pub clients: &'a HashMap<String, LlmClient>,
    pub cfg: &'a Config,
    /// Name des aktiven Profils (z.B. "brain")
    pub active: &'a str,
}

/// Ein Nutzer-Turn: Verlauf ans Modell schicken, Tool-Calls ausführen,
/// wiederholen, bis das Modell reine Textantwort liefert.
///
/// Der System-Prompt wird NICHT im Verlauf gespeichert, sondern bei jedem
/// Request vorangestellt — so kann das Profil gewechselt werden, ohne den
/// Verlauf zu zerreißen.
pub async fn run_turn(
    ctx: &AgentCtx<'_>,
    history: &mut Vec<Message>,
    confirm: &mut dyn FnMut(&str) -> Result<bool>,
) -> Result<String> {
    run_turn_with_events(
        ctx,
        history,
        confirm,
        &mut |_| Ok(AskResponse { selected: String::new() }),
        None,
    )
    .await
}

/// Anfrage für ask_user Tool
#[derive(Debug, Clone)]
pub struct AskRequest {
    pub question: String,
    pub options: Vec<String>,
}

/// Antwort vom Nutzer
#[derive(Debug, Clone)]
pub struct AskResponse {
    pub selected: String,
}

/// Events, die der Agent während eines Turns feuern kann
#[derive(Debug)]
pub enum AgentEvent<'a> {
    ToolCall { name: &'a str, args: &'a str },
    Delegation { target: &'a str, task: &'a str },
    AskUser(&'a AskRequest),
    /// Das Modell "denkt" gerade (LLM-Call läuft) — für den TUI-Status.
    Thinking,
    /// Ein Tool wird gerade ausgeführt — für den TUI-Status.
    ToolRunning { name: &'a str },
    /// Token-Verbrauch einer LLM-Anfrage (Input/Output) — für den TUI-Status.
    Tokens { input: u64, output: u64 },
}

/// Wie run_turn, aber mit Event-Handler für TUI-Integration.
/// Gibt die finale Textantwort zurück, damit die TUI sie anzeigen kann.
pub async fn run_turn_with_events(
    ctx: &AgentCtx<'_>,
    history: &mut Vec<Message>,
    confirm: &mut dyn FnMut(&str) -> Result<bool>,
    on_event: &mut dyn FnMut(AgentEvent) -> Result<AskResponse>,
    reasoning_effort: Option<&str>,
) -> Result<String> {
    // Top-Level: aktives Profil, Tiefe 0, "Eltern" ist es selbst (delegiert nicht zu sich)
    run_agent_loop(
        ctx,
        ctx.active,
        ctx.active,
        history,
        0,
        reasoning_effort,
        confirm,
        on_event,
    )
    .await
}

/// Führt den Agenten-Loop für ein Profil aus und gibt die finale Textantwort zurück.
///
/// `profile_name` ist das Profil, das läuft; `parent` ist das Profil, das es
/// delegiert hat (zum Eltern-Profil wird nicht zurückdelegiert — Loop-Schutz).
/// `depth` zählt die Delegationsebene.
async fn run_agent_loop(
    ctx: &AgentCtx<'_>,
    profile_name: &str,
    parent: &str,
    history: &mut Vec<Message>,
    depth: usize,
    reasoning_effort: Option<&str>,
    confirm: &mut dyn FnMut(&str) -> Result<bool>,
    on_event: &mut dyn FnMut(AgentEvent) -> Result<AskResponse>,
) -> Result<String> {
    let profile = ctx
        .cfg
        .models
        .get(profile_name)
        .with_context(|| format!("Profil '{}' nicht gefunden", profile_name))?;
    let client = ctx
        .clients
        .get(profile_name)
        .with_context(|| format!("Kein Client für Profil '{}'", profile_name))?;

    let tool_defs = build_tool_defs(ctx, profile_name, parent, depth);
    let system_msg = Message::system(&profile.system_prompt);

    for _ in 0..MAX_STEPS {
        // Request bauen: System-Prompt + Verlauf
        let mut request_msgs = vec![system_msg.clone()];
        request_msgs.extend_from_slice(history);

        // Status-Event: Das Modell denkt gerade (LLM-Call läuft).
        let _ = on_event(AgentEvent::Thinking);
        let (message, usage) = client
            .chat(&request_msgs, Some(&tool_defs), reasoning_effort)
            .await?;
        // Token-Verbrauch melden (für den TUI-Status).
        let _ = on_event(AgentEvent::Tokens {
            input: usage.prompt_tokens,
            output: usage.completion_tokens,
        });
        let calls = message.tool_calls.clone().unwrap_or_default();
        if calls.is_empty() {
            let text = message.text();
            history.push(message);
            return Ok(text);
        }
        history.push(message);
        for call in &calls {
            // Status-Event: Ein Tool wird gerade ausgeführt.
            let _ = on_event(AgentEvent::ToolRunning { name: &call.function.name });
            let result = handle_call(
                ctx,
                call,
                history,
                profile_name,
                parent,
                depth,
                reasoning_effort,
                confirm,
                on_event,
            )
            .await;
            // Tool-Result als Message ans Modell schicken. Wenn das Tool ein Bild
            // zurückgegeben hat (z.B. Screenshot), wird es als Vision-Content
            // mitgeschickt — das Modell kann das Bild sehen.
            let tool_msg = match result.image {
                Some(data_url) => Message::tool_with_image(&call.id, &result.text, &data_url),
                None => Message::tool(&call.id, result.text),
            };
            history.push(tool_msg);
        }
    }
    bail!(
        "Agent hat nach {MAX_STEPS} Tool-Schritten keine finale Antwort geliefert"
    )
}

/// Basis-Tools + Delegations-Tools.
///
/// Jedes Profil darf delegieren — außer zu sich selbst und zum Eltern-Profil
/// (Loop-Schutz). Ab MAX_DELEGATION_DEPTH gibt es nur noch Basis-Tools.
///
/// Wenn das Profil `allowed_tools` konfiguriert hat, werden nur diese Tools
/// angeboten (Filterung nach Name).
fn build_tool_defs(
    ctx: &AgentCtx<'_>,
    profile_name: &str,
    parent: &str,
    depth: usize,
) -> Vec<crate::llm::ToolDef> {
    let mut defs = tools::base_definitions();

    // Tool-Filterung basierend auf allowed_tools des Profils
    let allowed = ctx
        .cfg
        .models
        .get(profile_name)
        .and_then(|p| p.allowed_tools.as_ref());
    if let Some(allowed) = allowed {
        defs.retain(|d| allowed.iter().any(|a| a == &d.function.name));
    }

    if depth >= MAX_DELEGATION_DEPTH {
        return defs;
    }
    let others_owned: Vec<(String, String)> = ctx
        .cfg
        .sorted_profiles()
        .into_iter()
        .filter(|(name, _)| name.as_str() != profile_name && name.as_str() != parent)
        .map(|(name, profile)| (name.clone(), format!("Modell: {}", profile.model)))
        .collect();
    let others_ref: Vec<(&str, &str)> = others_owned
        .iter()
        .map(|(n, d)| (n.as_str(), d.as_str()))
        .collect();
    defs.extend(tools::delegation_definitions(&others_ref));
    defs
}

async fn handle_call(
    ctx: &AgentCtx<'_>,
    call: &ToolCall,
    history: &mut Vec<Message>,
    profile_name: &str,
    parent: &str,
    depth: usize,
    reasoning_effort: Option<&str>,
    confirm: &mut dyn FnMut(&str) -> Result<bool>,
    on_event: &mut dyn FnMut(AgentEvent) -> Result<AskResponse>,
) -> tools::ToolResult {
    let name = &call.function.name;

    // Delegation?
    if let Some(target) = name.strip_prefix("delegate_to_") {
        // Loop-Schutz: nicht zu mir selbst oder zum Eltern-Profil delegieren
        if target == profile_name || target == parent {
            return tools::ToolResult::text(format!("Delegation nach '{target}' nicht erlaubt (Loop-Schutz)."));
        }
        if depth + 1 > MAX_DELEGATION_DEPTH {
            return tools::ToolResult::text("Maximale Delegationstiefe erreicht.");
        }
        let task = serde_json::from_str::<Value>(&call.function.arguments)
            .ok()
            .and_then(|v| v.get("task").and_then(Value::as_str).map(String::from))
            .unwrap_or_default();
        if task.is_empty() {
            return tools::ToolResult::text("Argument 'task' fehlt oder ist leer.");
        }
        if ctx.cfg.models.get(target).is_none() {
            return tools::ToolResult::text(format!("Unbekanntes Profil: {target}"));
        }
        if ctx.clients.get(target).is_none() {
            return tools::ToolResult::text(format!("Kein Client für Profil: {target}"));
        }
        let _ = on_event(AgentEvent::Delegation { target, task: &task });

        // Sub-Agent: eigener Verlauf, darf weiterdelegieren (Tiefe+1),
        // Eltern ist das delegierende Profil. Box::pin bricht die unendliche
        // Future-Größe des rekursiven Aufrufs.
        // Verlauf an den Sub-Agenten weitergeben, damit er den Gesprächs-Kenntnisstand kennt.
        let mut sub_history = history.clone();
        sub_history.push(Message::user(&task));
        return match Box::pin(run_agent_loop(
            ctx,
            target,
            profile_name,
            &mut sub_history,
            depth + 1,
            reasoning_effort,
            confirm,
            on_event,
        ))
        .await
        {
            Ok(text) => tools::ToolResult::text(text),
            Err(e) => {
                // Bei strikter Rollentrennung darf brain keine Computer-Use-Tools
                // selbst nutzen, auch nicht wenn gui nicht erreichbar ist.
                let err_msg = format!("{e:#}");
                tools::ToolResult::text(format!(
                    "Delegation an '{target}' fehlgeschlagen: {err_msg}\n\n\
                     Hinweis: Das Ziel-Profil ist nicht erreichbar. Aufgrund der \
                     strikten Rollentrennung darf brain keine Computer-Use-Tools \
                     (screenshot, mouse_click, mouse_move, type_text, key_press) \
                     selbst nutzen. Bitte stelle sicher, dass '{target}' läuft."
                ))
            }
        };
    }

    // ask_user?
    if name == "ask_user" {
        let args = serde_json::from_str::<Value>(&call.function.arguments);
        if let Ok(args) = args {
            let question = args
                .get("question")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let options: Vec<String> = args
                .get("options")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str())
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default();

            if !question.is_empty() && !options.is_empty() {
                let request = AskRequest { question, options };
                match on_event(AgentEvent::AskUser(&request)) {
                    Ok(response) => return tools::ToolResult::text(response.selected),
                    Err(e) => return tools::ToolResult::text(format!("ask_user fehlgeschlagen: {e:#}")),
                }
            }
        }
        return tools::ToolResult::text("ask_user: ungültige Argumente");
    }

    let args_summary = summarize_args(name, &call.function.arguments);
    let _ = on_event(AgentEvent::ToolCall { name, args: &args_summary });

    if name == "run_shell" && ctx.cfg.tools.confirm_shell {
        let display = command_of(&call.function.arguments)
            .unwrap_or_else(|| call.function.arguments.clone());
        match confirm(&display) {
            Ok(true) => {}
            Ok(false) => return tools::ToolResult::text("Der Nutzer hat diesen Befehl abgelehnt."),
            Err(e) => return tools::ToolResult::text(format!("Bestätigung fehlgeschlagen: {e:#}")),
        }
    }

    match tools::execute(name, &call.function.arguments, ctx.cfg).await {
        Ok(result) => result,
        Err(e) => tools::ToolResult::text(format!("Tool-Fehler: {e:#}")),
    }
}

/// Kurze Ein-Zeilen-Anzeige der Argumente fürs Terminal.
fn summarize_args(name: &str, arguments: &str) -> String {
    let Ok(value) = serde_json::from_str::<Value>(arguments) else {
        return arguments.to_string();
    };
    let key = if name.starts_with("delegate_to_") {
        "task"
    } else {
        match name {
            "read_file" | "list_dir" | "write_file" => "path",
            "run_shell" => "command",
            _ => return arguments.to_string(),
        }
    };
    value
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or(arguments)
        .to_string()
}

fn command_of(arguments: &str) -> Option<String> {
    serde_json::from_str::<Value>(arguments)
        .ok()?
        .get("command")
        .and_then(Value::as_str)
        .map(String::from)
}