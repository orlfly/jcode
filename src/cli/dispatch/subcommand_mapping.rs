//! Conversion from clap commands into runtime command requests.

use super::*;
use crate::cli::args::OntologyCommand;

pub(super) fn map_memory_subcommand(
    subcmd: MemoryCommand,
    provider: super::super::provider_init::ProviderChoice,
    model: Option<String>,
) -> commands::MemorySubcommand {
    match subcmd {
        MemoryCommand::List { scope, tag } => commands::MemorySubcommand::List { scope, tag },
        MemoryCommand::Search { query, semantic } => {
            commands::MemorySubcommand::Search { query, semantic }
        }
        MemoryCommand::Export { output, scope } => {
            commands::MemorySubcommand::Export { output, scope }
        }
        MemoryCommand::Import {
            input,
            scope,
            overwrite,
        } => commands::MemorySubcommand::Import {
            input,
            scope,
            overwrite,
        },
        MemoryCommand::Stats => commands::MemorySubcommand::Stats,
        MemoryCommand::LocatorBackfill { apply, json } => {
            commands::MemorySubcommand::LocatorBackfill { apply, json }
        }
        MemoryCommand::Dedupe { apply, json } => commands::MemorySubcommand::Dedupe { apply, json },
        MemoryCommand::ReExtract {
            sessions,
            manifest,
            tier,
            limit,
            chunk_chars,
            max_chunks,
            apply,
            force,
            json,
        } => commands::MemorySubcommand::ReExtract {
            sessions,
            manifest,
            tier,
            limit,
            chunk_chars,
            max_chunks,
            apply,
            force,
            json,
            provider,
            model,
        },
        MemoryCommand::Review {
            action,
            id,
            status,
            reviewer,
            note,
            json,
            actions,
            new_action,
            max,
            min_confidence,
            min_similarity,
            project,
            apply,
        } => commands::MemorySubcommand::Review {
            action,
            id,
            status,
            reviewer,
            note,
            json,
            actions,
            new_action,
            max,
            min_confidence,
            min_similarity,
            project,
            apply,
        },
        MemoryCommand::Health { json } => commands::MemorySubcommand::Health { json },
        MemoryCommand::Source { action, json } => {
            commands::MemorySubcommand::Source { action, json }
        }
        MemoryCommand::Links {
            action,
            path,
            apply,
            limit,
            json,
        } => commands::MemorySubcommand::Links {
            action,
            path,
            apply,
            limit,
            json,
        },
        MemoryCommand::Storage {
            action,
            apply,
            repair_edges,
            json,
        } => commands::MemorySubcommand::Storage {
            action,
            apply,
            repair_edges,
            json,
        },
        MemoryCommand::Distill { dry_run } => commands::MemorySubcommand::Distill { dry_run },
        MemoryCommand::SkillAccept { draft } => commands::MemorySubcommand::SkillAccept { draft },
        MemoryCommand::Forget { id } => commands::MemorySubcommand::Forget { id },
        MemoryCommand::ClearTest => commands::MemorySubcommand::ClearTest,
        MemoryCommand::Reclassify {
            apply,
            subject_keys,
        } => commands::MemorySubcommand::Reclassify {
            apply,
            subject_keys,
        },
        MemoryCommand::Migrate { apply } => commands::MemorySubcommand::Migrate { apply },
        MemoryCommand::Ontology { action } => match action {
            OntologyCommand::Show { scope, json } => commands::MemorySubcommand::Ontology {
                action: "show".to_string(),
                scope,
                file: None,
                version: None,
                apply: false,
                json,
            },
            OntologyCommand::Validate { file, json } => commands::MemorySubcommand::Ontology {
                action: "validate".to_string(),
                scope: "project".to_string(),
                file: Some(file),
                version: None,
                apply: false,
                json,
            },
            OntologyCommand::Apply {
                file,
                scope,
                apply,
                json,
            } => commands::MemorySubcommand::Ontology {
                action: "apply".to_string(),
                scope,
                file: Some(file),
                version: None,
                apply,
                json,
            },
            OntologyCommand::History { scope, json } => commands::MemorySubcommand::Ontology {
                action: "history".to_string(),
                scope,
                file: None,
                version: None,
                apply: false,
                json,
            },
            OntologyCommand::Rollback { version, scope } => commands::MemorySubcommand::Ontology {
                action: "rollback".to_string(),
                scope,
                file: None,
                version: Some(version),
                apply: true,
                json: false,
            },
        },
    }
}

pub(super) fn map_ambient_subcommand(subcmd: AmbientCommand) -> commands::AmbientSubcommand {
    match subcmd {
        AmbientCommand::Status => commands::AmbientSubcommand::Status,
        AmbientCommand::Log => commands::AmbientSubcommand::Log,
        AmbientCommand::Trigger => commands::AmbientSubcommand::Trigger,
        AmbientCommand::Stop => commands::AmbientSubcommand::Stop,
        AmbientCommand::RunVisible => commands::AmbientSubcommand::RunVisible,
    }
}

pub(super) fn map_cloud_sessions_subcommand(
    action: CloudSessionsCommand,
) -> commands::CloudSessionsSubcommand {
    match action {
        CloudSessionsCommand::Configure {
            api_base,
            api_token,
            api_token_env,
            api_token_id,
            user_id,
            helper,
            clear,
        } => commands::CloudSessionsSubcommand::Configure {
            api_base,
            api_token,
            api_token_env,
            api_token_id,
            user_id,
            helper,
            clear,
        },
        CloudSessionsCommand::Status { json } => commands::CloudSessionsSubcommand::Status { json },
        CloudSessionsCommand::Upload {
            session_file,
            raw,
            jade,
        } => commands::CloudSessionsSubcommand::Upload {
            session_file,
            raw,
            user_id: jade.user_id,
            profile: jade.profile,
            region: jade.region,
            helper: jade.helper,
        },
        CloudSessionsCommand::UploadLatest {
            sessions_dir,
            raw,
            jade,
        } => commands::CloudSessionsSubcommand::UploadLatest {
            sessions_dir,
            raw,
            user_id: jade.user_id,
            profile: jade.profile,
            region: jade.region,
            helper: jade.helper,
        },
        CloudSessionsCommand::Sync {
            sessions_dir,
            since_days,
            all,
            max,
            min_interval_mins,
            raw,
            dry_run,
            force,
            json,
            jade,
        } => commands::CloudSessionsSubcommand::Sync {
            sessions_dir,
            since_days,
            all,
            max,
            min_interval_mins,
            raw,
            dry_run,
            force,
            json,
            user_id: jade.user_id,
            profile: jade.profile,
            region: jade.region,
            helper: jade.helper,
        },
        CloudSessionsCommand::List { limit, json, jade } => {
            commands::CloudSessionsSubcommand::List {
                limit,
                json,
                user_id: jade.user_id,
                profile: jade.profile,
                region: jade.region,
                helper: jade.helper,
            }
        }
        CloudSessionsCommand::Verify { session_id, jade } => {
            commands::CloudSessionsSubcommand::Verify {
                session_id,
                user_id: jade.user_id,
                profile: jade.profile,
                region: jade.region,
                helper: jade.helper,
            }
        }
        CloudSessionsCommand::Dashboard {
            limit,
            output,
            open,
            with_view,
            jade,
        } => commands::CloudSessionsSubcommand::Dashboard {
            limit,
            output,
            open,
            with_view,
            user_id: jade.user_id,
            profile: jade.profile,
            region: jade.region,
            helper: jade.helper,
        },
        CloudSessionsCommand::View {
            session_id,
            format,
            output,
            open,
            jade,
        } => commands::CloudSessionsSubcommand::View {
            session_id,
            format: format.as_arg().to_string(),
            output,
            open,
            user_id: jade.user_id,
            profile: jade.profile,
            region: jade.region,
            helper: jade.helper,
        },
    }
}

pub(super) fn map_transcript_mode(mode: TranscriptModeArg) -> crate::protocol::TranscriptMode {
    match mode {
        TranscriptModeArg::Insert => crate::protocol::TranscriptMode::Insert,
        TranscriptModeArg::Append => crate::protocol::TranscriptMode::Append,
        TranscriptModeArg::Replace => crate::protocol::TranscriptMode::Replace,
        TranscriptModeArg::Send => crate::protocol::TranscriptMode::Send,
    }
}
