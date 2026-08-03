use anyhow::Result;
use clap::Parser;

// Core library modules (formerly poppunk-core)
pub mod boundary;
pub mod plot;
pub mod distances;
pub mod io;
pub mod models;
pub mod network;
pub mod qc;
pub mod sketch;

// CLI and subcommands
mod cli;
mod commands;

fn main() -> Result<()> {
    env_logger::init();
    let cli = cli::Cli::parse();
    match cli.command {
        cli::Command::CreateDb(args) => commands::create_db::run(args),
        cli::Command::QcDb(args) => commands::qc_db::run(args),
        cli::Command::FitModel(args) => commands::fit_model::run(args),
        cli::Command::RefineModel(args) => commands::refine_model::run(args),
        cli::Command::UseModel(args) => commands::use_model::run(args),
        cli::Command::UpdateDb(args) => commands::update_db::run(args),
        cli::Command::Assign(args) => commands::assign::run(args),
        cli::Command::Bundle(args) => commands::bundle::run(args),
        cli::Command::Visualise(args) => commands::visualise::run(args),
    }
}
