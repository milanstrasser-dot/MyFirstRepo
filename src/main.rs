mod agent;
mod config;
mod llm;
mod tools;
mod tui;

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;

use crate::config::Config;
use crate::llm::{LlmClient, Message};

#[derive(Parser)]
#[command(name = "claw", about = "Persönlicher Terminal-Agent mit Tools")]
struct Args {
    /// Pfad zur Config-Datei (Standard: ./claw.toml oder ~/.config/claw/config.toml)
    #[arg(short, long)]
    config: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let mut cfg = Config::load(args.config.as_deref())?;

    // Für jedes Profil einen eigenen Client bauen
    let mut clients = HashMap::new();
    for (name, profile) in &cfg.models {
        let client = LlmClient::from_profile(profile)
            .with_context(|| format!("Client für Profil '{name}' konnte nicht gebaut werden"))?;
        clients.insert(name.clone(), client);
    }

    let mut history: Vec<Message> = vec![];
    let mut tui = tui::Tui::new(cfg.default_model.clone())?;
    // &mut, damit das /auth-Menü Config und Clients live ändern kann
    tui.run(&mut clients, &mut cfg, &mut history).await
}
