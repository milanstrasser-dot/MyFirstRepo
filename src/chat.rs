use std::collections::HashMap;

use anyhow::Result;
use rustyline::error::ReadlineError;
use rustyline::DefaultEditor;

use crate::agent::{self, AgentCtx};
use crate::config::Config;
use crate::llm::{LlmClient, Message};
use crate::tools;

pub struct Chat {
    editor: DefaultEditor,
    /// Name des aktiven Modell-Profils
    active: String,
}

impl Chat {
    pub fn new(active: String) -> Result<Chat> {
        Ok(Chat {
            editor: DefaultEditor::new()?,
            active,
        })
    }

    pub async fn run(
        &mut self,
        clients: &HashMap<String, LlmClient>,
        cfg: &Config,
        history: &mut Vec<Message>,
    ) -> Result<()> {
        let profile = &cfg.models[&self.active];
        println!(
            "claw — aktiv: {} (Modell: {}) | Workspace: {}",
            self.active,
            profile.model,
            cfg.tools.workspace.display()
        );
        println!(
            "Befehle: /help /clear /tools /models /use <profil> /exit — Ctrl-D beendet"
        );
        loop {
            let line = match self.editor.readline("you > ") {
                Ok(line) => line,
                Err(ReadlineError::Interrupted) => continue,
                Err(ReadlineError::Eof) => break,
                Err(e) => return Err(e.into()),
            };
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            // Befehle mit Argumenten (/use <profil>)
            if let Some(rest) = line.strip_prefix("/use") {
                let name = rest.trim();
                if name.is_empty() {
                    println!(
                        "Verwendung: /use <profil>. Verfügbar: {}",
                        cfg.models.keys().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
                    );
                    continue;
                }
                if cfg.models.contains_key(name) {
                    self.active = name.to_string();
                    println!("Gewechselt zu '{name}'");
                } else {
                    println!(
                        "Unbekanntes Profil: {name}. Verfügbar: {}",
                        cfg.models.keys().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
                    );
                }
                continue;
            }

            match line {
                "/exit" | "/quit" => break,
                "/help" => println!(
                    "/clear        — Gespräch zurücksetzen\n\
                     /tools        — verfügbare Tools anzeigen\n\
                     /models       — verfügbare Modell-Profile anzeigen\n\
                     /use <profil> — zu einem anderen Profil wechseln\n\
                     /exit         — beenden"
                ),
                "/tools" => {
                    for def in tools::base_definitions() {
                        println!("  {} — {}", def.function.name, def.function.description);
                    }
                    // Delegations-Tools anzeigen (nur wenn nicht das einzige Profil)
                    if cfg.models.len() > 1 {
                        for (name, _) in cfg.sorted_profiles() {
                            if name != &self.active {
                                println!(
                                    "  delegate_to_{name} — delegiert eine Aufgabe an '{name}'"
                                );
                            }
                        }
                    }
                }
                "/models" => {
                    println!("Verfügbare Modelle:");
                    for (name, profile) in cfg.sorted_profiles() {
                        let marker = if name == &self.active { " (aktiv)" } else { "" };
                        println!("  {name} — {}{marker}", profile.model);
                    }
                }
                "/clear" => {
                    history.clear();
                    println!("Gespräch zurückgesetzt");
                }
                other => {
                    history.push(Message::user(other));
                    let active = self.active.clone();
                    let ctx = AgentCtx {
                        clients,
                        cfg,
                        active: &active,
                    };
                    if let Err(e) =
                        agent::run_turn(&ctx, history, &mut |prompt: &str| self.confirm(prompt))
                            .await
                    {
                        eprintln!("Fehler: {e:#}");
                    }
                }
            }
        }
        Ok(())
    }

    /// Fragt den Nutzer mit y/N (wird vor Shell-Befehlen verwendet).
    fn confirm(&mut self, prompt: &str) -> Result<bool> {
        let question = format!("Befehl ausführen '{prompt}'? [y/N] ");
        match self.editor.readline(&question) {
            Ok(answer) => Ok(matches!(
                answer.trim().to_lowercase().as_str(),
                "y" | "yes" | "j" | "ja"
            )),
            Err(_) => Ok(false),
        }
    }
}