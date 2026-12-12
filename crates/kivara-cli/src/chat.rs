//! `kivara chat` — zero-config interactive terminal session over one `.kiv`.
//!
//! Every turn retrieves hybrid + knowledge-graph context, keeps conversational
//! follow-up history (short/anaphoric questions inherit the previous topic),
//! and prints exact `[doc > section | page/line]` citations. Slash commands:
//! `/stats`, `/sources`, `/lang [code|auto]`, `/help`, `/quit`.
//!
//! With `KIVARA_CHAT_ENDPOINT` set, answers are synthesized by any
//! OpenAI-compatible chat endpoint through the same hardened prompt used by
//! `kivara ask`; otherwise Kivara stays fully offline and answers extractively.

use std::io::{self, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use kivara_core::search::{SearchFilter, SearchHit};
use kivara_core::storage::Storage;
use kivara_embed::EmbeddingProvider;

/// One remembered conversational turn.
#[derive(Debug, Clone)]
pub(crate) struct ChatTurn {
    pub question: String,
    pub citations: usize,
}

/// Mutable REPL state, kept separate from I/O so it can be tested directly.
#[derive(Debug, Default)]
pub(crate) struct ChatState {
    pub last_question: Option<String>,
    pub language: Option<String>,
    pub history: Vec<ChatTurn>,
}

/// Parsed slash commands.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ChatCommand {
    Help,
    Stats,
    Sources,
    Lang(Option<String>),
    History,
    Quit,
    Unknown(String),
}

/// Runs the interactive REPL against one bundle, resolving the embedder once
/// so every turn queries through the same model and backend label.
pub(crate) fn run(
    path: PathBuf,
    top_k: usize,
    embedder_choice: Option<&str>,
    password: Option<&str>,
) -> Result<()> {
    crate::vault_cmd::with_bundle(&path, password, false, |storage| {
        let (embedder, backend) = crate::select_embedder(embedder_choice)?;
        println!(
            "Kivara chat · {backend} ({}) · /help for commands",
            embedder.model_name()
        );
        let chat = std::env::var("KIVARA_CHAT_ENDPOINT")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .map(|endpoint| {
                let model =
                    std::env::var("KIVARA_CHAT_MODEL").unwrap_or_else(|_| "llama3.2".to_string());
                (endpoint, model)
            });
        repl(storage, embedder.as_ref(), top_k, chat)
    })
}

fn repl(
    storage: &Storage,
    embedder: &dyn EmbeddingProvider,
    top_k: usize,
    chat: Option<(String, String)>,
) -> Result<()> {
    let stdin = io::stdin();
    let mut state = ChatState::default();
    loop {
        print!("kivara› ");
        io::stdout().flush()?;
        let mut line = String::new();
        let read = stdin.read_line(&mut line).context("read stdin")?;
        if read == 0 {
            println!();
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        let (lines, quit) = process_line(
            storage,
            embedder,
            &mut state,
            input,
            top_k,
            chat.as_ref()
                .map(|(endpoint, model)| (endpoint.as_str(), model.as_str())),
        )?;
        for text in lines {
            println!("{text}");
        }
        if quit {
            break;
        }
    }
    Ok(())
}

/// Handles one input line without touching stdin/stdout (unit-testable).
#[allow(clippy::too_many_arguments)]
fn process_line(
    storage: &Storage,
    embedder: &dyn EmbeddingProvider,
    state: &mut ChatState,
    input: &str,
    top_k: usize,
    chat: Option<(&str, &str)>,
) -> Result<(Vec<String>, bool)> {
    if let Some(command) = input.strip_prefix('/') {
        return Ok((
            handle_command(command, storage, state),
            matches!(parse_command(command), ChatCommand::Quit),
        ));
    }

    let resolved = resolve_followup(input, state.last_question.as_deref());
    let hits = retrieve(
        storage,
        embedder,
        &resolved,
        top_k,
        state.language.as_deref(),
    )?;
    let mut lines = Vec::new();
    if hits.is_empty() {
        lines.push("No relevant context found in this bundle. Try /sources or rephrase.".into());
    } else {
        lines.push(format!("Kivara › {} source(s) for: {input}", hits.len()));
        lines.push(String::new());
        for (index, hit) in hits.iter().enumerate() {
            let flat = hit.content.split_whitespace().collect::<Vec<_>>().join(" ");
            let excerpt: String = flat.chars().take(220).collect();
            lines.push(format!("{} {excerpt}", exact_citation(index + 1, hit)));
        }
        if let Some((endpoint, model)) = chat {
            let prompt = crate::ask::build_secure_prompt(input, &hits, storage)?;
            let api_key = std::env::var("OPENAI_API_KEY").ok();
            match crate::ask::call_chat(endpoint, model, &prompt, api_key.as_deref()) {
                Ok(answer) => {
                    lines.push(String::new());
                    lines.push(format!("Answer ({model}): {answer}"));
                }
                Err(error) => lines.push(format!("(chat endpoint unavailable: {error:#})")),
            }
        } else {
            lines.push(String::new());
            lines.push(
                "(offline extractive mode · set KIVARA_CHAT_ENDPOINT for LLM synthesis)".into(),
            );
        }
    }
    state.history.push(ChatTurn {
        question: input.to_string(),
        citations: hits.len(),
    });
    state.last_question = Some(input.to_string());
    Ok((lines, false))
}

/// Maps slash commands and their bare aliases onto one `ChatCommand`, so the
/// REPL accepts `/stats` and `stats` without duplicating dispatch logic.
pub(crate) fn parse_command(command: &str) -> ChatCommand {
    let mut parts = command.split_whitespace();
    let head = parts.next().unwrap_or("").to_ascii_lowercase();
    let arg = parts.next().map(str::to_string);
    match head.as_str() {
        "/help" | "/?" | "help" => ChatCommand::Help,
        "/stats" | "stats" => ChatCommand::Stats,
        "/sources" | "/docs" | "sources" => ChatCommand::Sources,
        "/lang" | "lang" => ChatCommand::Lang(arg),
        "/history" | "history" => ChatCommand::History,
        "/quit" | "/exit" | "/q" | "quit" | "exit" => ChatCommand::Quit,
        other => ChatCommand::Unknown(other.to_string()),
    }
}

fn handle_command(command: &str, storage: &Storage, state: &mut ChatState) -> Vec<String> {
    match parse_command(command) {
        ChatCommand::Help => vec![
            "Commands:".into(),
            "  /stats             index statistics".into(),
            "  /sources           list indexed documents".into(),
            "  /lang [am|auto]    show/pin retrieval language (auto clears)".into(),
            "  /history           show this session's conversational turns".into(),
            "  /quit              leave the session".into(),
            "  anything else      ask a question (short follow-ups inherit context)".into(),
        ],
        ChatCommand::Stats => match storage.stats() {
            Ok(stats) => vec![format!(
                "documents {} · chunks {} · embeddings {} · entities {} · schema v{}",
                stats.documents,
                stats.chunks,
                stats.embeddings,
                stats.entities,
                stats.schema_version
            )],
            Err(error) => vec![format!("stats unavailable: {error:#}")],
        },
        ChatCommand::Sources => match storage.list_documents() {
            Ok(documents) if documents.is_empty() => vec!["No documents indexed yet.".into()],
            Ok(documents) => {
                let mut lines = vec![format!("{} document(s):", documents.len())];
                for doc in documents.iter().take(50) {
                    lines.push(format!("  {} ({} chunks)", doc.path, doc.chunk_count));
                }
                lines
            }
            Err(error) => vec![format!("sources unavailable: {error:#}")],
        },
        ChatCommand::Lang(arg) => match arg.as_deref() {
            None => {
                let pinned = state.language.as_deref().unwrap_or("auto");
                let detected = state
                    .last_question
                    .as_deref()
                    .map(kivara_core::detect_language)
                    .map_or_else(|| "none".to_string(), |value| value.code);
                vec![format!(
                    "language: {pinned} · last question detected: {detected} · use `/lang am` or `/lang auto`"
                )]
            }
            Some("auto" | "off" | "none") => {
                state.language = None;
                vec!["language preference cleared (auto).".into()]
            }
            Some(code) => {
                state.language = Some(code.to_ascii_lowercase());
                vec![format!(
                    "language pinned to `{}`; Amharic (`am`) adds the built-in Ethiopic lexical pack.",
                    state.language.as_deref().unwrap_or("")
                )]
            }
        },
        ChatCommand::History => {
            if state.history.is_empty() {
                vec!["No turns yet — ask a question to start.".into()]
            } else {
                let mut lines = vec![format!("{} turn(s):", state.history.len())];
                for (index, turn) in state.history.iter().enumerate() {
                    lines.push(format!(
                        "  {}. {} ({} citations)",
                        index + 1,
                        turn.question,
                        turn.citations
                    ));
                }
                lines
            }
        }
        ChatCommand::Quit => vec!["bye.".into()],
        ChatCommand::Unknown(other) => vec![format!("unknown command: {other} (try /help)")],
    }
}

/// Short or anaphoric follow-ups inherit the previous question's terms so
/// "why?" / "and the budget?" stay grounded without an LLM rewrite.
pub(crate) fn resolve_followup(input: &str, last_question: Option<&str>) -> String {
    let lower = input.to_ascii_lowercase();
    let tokens: Vec<&str> = lower.split_whitespace().collect();
    // Only the *leading* token signals an anaphoric follow-up; checking every
    // token would treat any long sentence containing "and" as a follow-up.
    let first = tokens
        .first()
        .map(|token| token.trim_matches(|ch: char| !ch.is_alphanumeric()))
        .unwrap_or("");
    let anaphoric = matches!(
        first,
        "it" | "its"
            | "that"
            | "this"
            | "they"
            | "them"
            | "why"
            | "how"
            | "and"
            | "so"
            | "then"
            | "more"
            | "else"
            | "again"
    );
    let short = tokens.len() <= 3;
    if (short || anaphoric)
        && let Some(previous) = last_question
        && !previous.trim().is_empty()
    {
        return format!("{previous} {input}");
    }
    input.to_string()
}

fn retrieve(
    storage: &Storage,
    embedder: &dyn EmbeddingProvider,
    query: &str,
    top_k: usize,
    language: Option<&str>,
) -> Result<Vec<SearchHit>> {
    let top_k = top_k.clamp(1, 50);
    let mut vectors = embedder.embed(&[query]).context("embed query")?;
    let vector = vectors.pop();
    let filter = SearchFilter {
        embedding_model: Some(embedder.model_name().to_string()),
        ..SearchFilter::default()
    };
    let fetch_k = top_k.saturating_mul(4).max(top_k + 4);
    let mut hits =
        storage.search_hybrid_with_boost(query, vector.as_deref(), fetch_k, Some(&filter), true)?;
    // Language-aware lane: the built-in Ethiopic pack recovers Amharic
    // syllable runs that a plain unicode61 FTS query can miss.
    if language == Some("am") {
        let pack = kivara_core::amharic_starter_pack();
        let extra = storage.search_lexical_lang(query, fetch_k, Some(&pack))?;
        let mut seen: std::collections::HashSet<i64> =
            hits.iter().map(|hit| hit.chunk_id).collect();
        for hit in extra {
            if seen.insert(hit.chunk_id) {
                hits.push(hit);
            }
        }
    }
    hits.truncate(top_k);
    Ok(hits)
}

/// Exact `[n] doc > section | page/line` citation, preferring the direct
/// schema-v8 hit fields and falling back to provenance metadata.
pub(crate) fn exact_citation(index: usize, hit: &SearchHit) -> String {
    let stored = kivara_core::ChunkLocation::from_metadata(&hit.metadata);
    let page = hit.page_number.or(stored.page_number);
    let start = hit.line_start.or(stored.line_start);
    let end = hit.line_end.or(stored.line_end);
    let section = if hit.hierarchy_path.is_empty() {
        "-"
    } else {
        hit.hierarchy_path.as_str()
    };
    let location = match (page, start, end) {
        (Some(page), Some(first), Some(last)) if first == last => {
            format!("p. {page}, line {first}")
        }
        (Some(page), Some(first), Some(last)) => format!("p. {page}, lines {first}-{last}"),
        (Some(page), Some(first), None) => format!("p. {page}, line {first}"),
        (Some(page), None, _) => format!("p. {page}"),
        (None, Some(first), Some(last)) if first == last => format!("line {first}"),
        (None, Some(first), Some(last)) => format!("lines {first}-{last}"),
        (None, Some(first), None) => format!("line {first}"),
        _ => "page/line n/a".to_string(),
    };
    format!(
        "[{index}] {} > {} | {}",
        hit.document_path, section, location
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use kivara_core::{Chunk, DocKind};
    use kivara_embed::HashingEmbedder;
    use serde_json::json;

    fn expect_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("expected success, got: {error:?}"),
        }
    }

    fn fixture() -> (Storage, HashingEmbedder) {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "guide.md",
            DocKind::Markdown,
            "# Guide\nThe retry budget is five attempts.\n",
            &[Chunk {
                seq: 0,
                content: "The retry budget is five attempts.".into(),
                hierarchy_path: vec!["Guide".into(), "Retries".into()],
                heading_level: Some(2),
                char_len: 34,
                token_estimate: 9,
                metadata: json!({}),
            }],
        ));
        let embedder = expect_ok(HashingEmbedder::new(64));
        expect_ok(kivara_core::pipeline::embed_missing(
            &storage,
            &ChatEmbedder(&embedder),
            32,
        ));
        (storage, embedder)
    }

    struct ChatEmbedder<'a>(&'a HashingEmbedder);

    impl kivara_core::pipeline::BatchEmbedder for ChatEmbedder<'_> {
        fn model_name(&self) -> &str {
            self.0.model_name()
        }
        fn embed_batch(&self, inputs: &[&str]) -> kivara_core::Result<Vec<Vec<f32>>> {
            self.0
                .embed(inputs)
                .map_err(|error| kivara_core::KivaraError::External(format!("{error}")))
        }
    }

    fn hit(page: Option<u32>, start: Option<usize>, end: Option<usize>) -> SearchHit {
        SearchHit {
            chunk_id: 1,
            document_id: 1,
            document_path: "guide.md".into(),
            collection: "default".into(),
            seq: 0,
            content: "text".into(),
            hierarchy_path: "Guide / Retries".into(),
            metadata: json!({}),
            score: 0.5,
            source: kivara_core::SearchSource::Hybrid,
            page_number: page,
            line_start: start,
            line_end: end,
        }
    }

    #[test]
    fn slash_commands_parse_and_quit_is_detected() {
        assert_eq!(parse_command("stats"), ChatCommand::Stats);
        assert_eq!(parse_command("/stats"), ChatCommand::Stats);
        assert_eq!(parse_command("/sources"), ChatCommand::Sources);
        assert_eq!(
            parse_command("lang am"),
            ChatCommand::Lang(Some("am".into()))
        );
        assert_eq!(parse_command("/quit"), ChatCommand::Quit);
        assert_eq!(parse_command("/wat"), ChatCommand::Unknown("/wat".into()));
    }

    #[test]
    fn short_followups_inherit_previous_question() {
        assert_eq!(resolve_followup("why?", None), "why?");
        assert_eq!(
            resolve_followup("why?", Some("What is the retry budget")),
            "What is the retry budget why?"
        );
        assert_eq!(
            resolve_followup(
                "A completely fresh and unrelated long question",
                Some("old")
            ),
            "A completely fresh and unrelated long question"
        );
    }

    #[test]
    fn exact_citation_renders_page_and_line_ranges() {
        assert_eq!(
            exact_citation(1, &hit(Some(2), Some(4), Some(9))),
            "[1] guide.md > Guide / Retries | p. 2, lines 4-9"
        );
        assert_eq!(
            exact_citation(2, &hit(None, Some(3), Some(3))),
            "[2] guide.md > Guide / Retries | line 3"
        );
        assert!(exact_citation(3, &hit(None, None, None)).contains("page/line n/a"));
    }

    #[test]
    fn language_command_pins_and_clears() {
        let (storage, _) = fixture();
        let mut state = ChatState::default();
        let lines = handle_command("lang am", &storage, &mut state);
        assert_eq!(state.language.as_deref(), Some("am"));
        assert!(lines[0].contains("pinned"));
        let lines = handle_command("lang auto", &storage, &mut state);
        assert!(state.language.is_none());
        assert!(lines[0].contains("cleared"));
        let lines = handle_command("lang", &storage, &mut state);
        assert!(lines[0].contains("auto"));
    }

    #[test]
    fn stats_and_sources_commands_report_index() {
        let (storage, _) = fixture();
        let mut state = ChatState::default();
        let stats = handle_command("stats", &storage, &mut state);
        assert!(stats[0].contains("documents 1"));
        let sources = handle_command("sources", &storage, &mut state);
        assert!(sources.iter().any(|line| line.contains("guide.md")));
    }

    #[test]
    fn a_question_returns_cited_sources_and_records_history() {
        let (storage, embedder) = fixture();
        let mut state = ChatState::default();
        let (lines, quit) = process_line(
            &storage,
            &embedder,
            &mut state,
            "What is the retry budget?",
            5,
            None,
        )
        .expect("process line");
        assert!(!quit);
        assert_eq!(state.history.len(), 1);
        assert_eq!(
            state.last_question.as_deref(),
            Some("What is the retry budget?")
        );
        assert!(
            lines
                .iter()
                .any(|line| line.contains("[1] guide.md > Guide / Retries | line")),
            "missing exact citation: {lines:?}"
        );
        assert!(
            lines
                .iter()
                .any(|line| line.contains("offline extractive mode"))
        );
    }

    #[test]
    fn quit_command_stops_the_loop() {
        let (storage, embedder) = fixture();
        let mut state = ChatState::default();
        let (lines, quit) =
            process_line(&storage, &embedder, &mut state, "/quit", 5, None).expect("process line");
        assert!(quit);
        assert_eq!(lines, vec!["bye."]);
        assert!(state.history.is_empty());
    }
}
