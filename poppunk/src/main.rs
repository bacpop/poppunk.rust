use anyhow::Result;
use clap::Parser;
use log::LevelFilter;

// Core library modules (formerly poppunk-core)
pub mod boundary;
pub mod distances;
pub mod io;
pub mod models;
pub mod network;
pub mod plot;
pub mod qc;
pub mod sketch;

// CLI and subcommands
mod cli;
mod commands;

fn main() -> Result<()> {
    let cli = cli::Cli::parse();
    let log_level = if cli.quiet {
        LevelFilter::Error
    } else if cli.verbose {
        LevelFilter::Info
    } else {
        LevelFilter::Warn
    };
    env_logger::Builder::new().filter_level(log_level).init();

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
