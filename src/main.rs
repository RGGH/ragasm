//! ragasm: local RAG over Qdrant, answering with llm.asm (Qwen3).
//!
//! Flow for each question:
//!   question (+ recent history) -> embed -> Qdrant top-k -> drop chunks below --min-score
//!     * nothing left  -> stock "not related" message (LLM never runs)
//!     * otherwise     -> history + chunks + question -> asm-llm -> answer + sources
//!
//! `ask` is single-shot. `chat` is an interactive loop that remembers the last
//! `--history` messages (default 3) so follow-ups like "and his deputy?" work.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use qdrant_client::qdrant::{
    CreateCollectionBuilder, Distance, PointStruct, QueryPointsBuilder, UpsertPointsBuilder,
    VectorParamsBuilder,
};
use qdrant_client::{Payload, Qdrant};
use std::fmt;
use std::io::Write;
use std::process::{Command, Stdio};
use uuid::Uuid;

/// bge-small-en-v1.5 output dimension.
const DIM: u64 = 384;

/// bge models retrieve better when *queries* (not documents) carry this prefix.
const QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";

const NOT_RELATED: &str = "Sorry, that doesn't look related to the company documents I have.";

/// Questions this short (in words) are treated as follow-ups: the previous user
/// message is prepended for retrieval. Longer questions are assumed self-contained,
/// so an off-topic question can't borrow relevance from the previous turn.
const FOLLOWUP_MAX_WORDS: usize = 6;

/// Max bytes of each history message shown to the model.
const HISTORY_CLIP: usize = 300;

#[derive(Parser)]
#[command(name = "ragasm", about = "Local RAG: fastembed + Qdrant + llm.asm")]
struct Cli {
    /// Qdrant gRPC endpoint
    #[arg(long, default_value = "http://localhost:6334")]
    qdrant: String,

    /// Qdrant collection name
    #[arg(long, default_value = "docs")]
    collection: String,

    /// Path to the asm-llm binary
    #[arg(long, env = "ASM_LLM", default_value = "./build/asm-llm")]
    bin: String,

    /// Path to the .asmbin model
    #[arg(
        long,
        env = "ASM_MODEL",
        default_value = "models/qwen3-1.7b-q8_0.asmbin"
    )]
    model: String,

    /// Context / KV-cache length passed to asm-llm (-c)
    #[arg(long, default_value_t = 2048)]
    ctx: usize,

    /// Max generated tokens (-n)
    #[arg(long, default_value_t = 256)]
    max_tokens: usize,

    /// Thread count for asm-llm (0 = let it decide)
    #[arg(long, default_value_t = 0)]
    threads: usize,

    /// Chunks scoring below this are discarded; if none remain, the LLM is skipped
    #[arg(long, default_value_t = 0.55)]
    min_score: f32,

    /// Chunk size in bytes when ingesting (~4 bytes per token)
    #[arg(long, default_value_t = 800)]
    chunk_size: usize,

    /// Number of past messages (user + assistant) remembered in `chat` (0 = none)
    #[arg(long, default_value_t = 3)]
    history: usize,

    /// Show scores and asm-llm's stderr (prefill/decode stats)
    #[arg(long, short)]
    verbose: bool,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Chunk, embed and store text/markdown files
    Ingest {
        /// Files to ingest
        #[arg(required = true)]
        files: Vec<String>,
    },
    /// Single-shot: retrieve the top-k chunks and answer with asm-llm
    Ask {
        /// The question
        question: String,
        /// Number of chunks to retrieve
        #[arg(short, long, default_value_t = 3)]
        k: u64,
    },
    /// Interactive chat that remembers the last --history messages
    Chat {
        /// Number of chunks to retrieve per question
        #[arg(short, long, default_value_t = 3)]
        k: u64,
    },
    /// Delete the collection (start over)
    Reset,
}

/// Who wrote a remembered chat message.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    User,
    Assistant,
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Role::User => "User",
            Role::Assistant => "Assistant",
        })
    }
}

/// One remembered chat message.
struct Msg {
    role: Role,
    text: String,
}

/// Trim to at most `max` bytes on a char boundary.
fn clip(s: &str, max: usize) -> String {
    let s = s.trim();
    if s.len() <= max {
        return s.to_string();
    }
    let mut cut = max;
    while !s.is_char_boundary(cut) {
        cut -= 1;
    }
    format!("{}...", &s[..cut])
}

/// Merge paragraphs up to `max` bytes; hard-split oversized paragraphs.
fn chunk(text: &str, max: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();

    for para in text.split("\n\n") {
        let mut rest = para.trim();
        if rest.is_empty() {
            continue;
        }

        // hard-split paragraphs longer than max (on a char boundary)
        while rest.len() > max {
            let mut cut = max;
            while !rest.is_char_boundary(cut) {
                cut -= 1;
            }
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            out.push(rest[..cut].to_string());
            rest = &rest[cut..];
        }
        if rest.is_empty() {
            continue;
        }

        if !cur.is_empty() && cur.len() + rest.len() + 2 > max {
            out.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push_str("\n\n");
        }
        cur.push_str(rest);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

async fn ingest(
    cli: &Cli,
    client: &Qdrant,
    emb: &mut TextEmbedding,
    files: &[String],
) -> Result<()> {
    if !client.collection_exists(&cli.collection).await? {
        client
            .create_collection(
                CreateCollectionBuilder::new(&cli.collection)
                    .vectors_config(VectorParamsBuilder::new(DIM, Distance::Cosine)),
            )
            .await?;
    }

    for path in files {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
        let chunks = chunk(&text, cli.chunk_size);
        if chunks.is_empty() {
            println!("skipped {path}: no text");
            continue;
        }

        // documents are embedded WITHOUT the query prefix
        let vecs = emb.embed(chunks.clone(), None)?;

        let points = chunks
            .iter()
            .zip(vecs)
            .enumerate()
            .map(|(i, (c, v))| {
                // deterministic id => re-ingesting a file overwrites instead of duplicating
                let id = Uuid::new_v5(&Uuid::NAMESPACE_URL, format!("{path}#{i}").as_bytes());
                let payload = Payload::try_from(
                    serde_json::json!({ "text": c, "source": path, "chunk": i }),
                )?;
                Ok(PointStruct::new(id.to_string(), v, payload))
            })
            .collect::<Result<Vec<_>>>()?;

        let n = points.len();
        client
            .upsert_points(UpsertPointsBuilder::new(&cli.collection, points).wait(true))
            .await?;
        println!("ingested {path}: {n} chunks");
    }
    Ok(())
}

/// Qwen3 only emits <think>...</think> when --think is on, but strip it defensively.
fn strip_think(s: &str) -> String {
    match s.find("</think>") {
        Some(i) => s[i + "</think>".len()..].trim().to_string(),
        None => s.trim().to_string(),
    }
}

/// Retrieve, gate on score, and (if relevant) ask the LLM.
/// Returns `Ok(None)` when no chunk clears the threshold.
/// Otherwise returns `(answer, source_lines)`.
async fn answer(
    cli: &Cli,
    client: &Qdrant,
    emb: &mut TextEmbedding,
    q: &str,
    k: u64,
    history: &[Msg],
) -> Result<Option<(String, Vec<String>)>> {
    // 1. retrieval text: short follow-ups borrow the previous user message
    let retrieval = match history.iter().rev().find(|m| m.role == Role::User) {
        Some(prev) if q.split_whitespace().count() <= FOLLOWUP_MAX_WORDS => {
            format!("{} {}", clip(&prev.text, HISTORY_CLIP), q)
        }
        _ => q.to_string(),
    };
    if cli.verbose && retrieval != q {
        eprintln!("[ragasm] follow-up detected, searching for: {retrieval}");
    }

    // 2. embed (with bge query prefix) and search
    let qv = emb
        .embed(vec![format!("{QUERY_PREFIX}{retrieval}")], None)?
        .remove(0);
    let res = client
        .query(
            QueryPointsBuilder::new(&cli.collection)
                .query(qv)
                .limit(k)
                .with_payload(true),
        )
        .await?;

    // 3. keep only chunks above the threshold (results arrive sorted by score)
    let hits: Vec<_> = res
        .result
        .iter()
        .filter(|p| p.score >= cli.min_score)
        .collect();

    if cli.verbose {
        eprintln!(
            "[ragasm] top score {:.3}, {} chunk(s) >= {:.2}",
            res.result.first().map(|p| p.score).unwrap_or(0.0),
            hits.len(),
            cli.min_score
        );
        for p in &res.result {
            eprintln!("[ragasm]   {:.3}", p.score);
        }
    }

    if hits.is_empty() {
        return Ok(None);
    }

    // 4. conversation block (clipped), counted against the token budget
    let hist_text: String = history
        .iter()
        .map(|m| format!("{}: {}\n", m.role, clip(&m.text, HISTORY_CLIP)))
        .collect();
    let hist_section = if hist_text.is_empty() {
        String::new()
    } else {
        format!("Conversation so far (for context only, not a source of facts):\n{hist_text}\n")
    };

    // 5. build excerpts within a rough token budget (~3 chars/token, conservative)
    let budget = cli.ctx.saturating_sub(cli.max_tokens + 200) * 3;
    let reserved = hist_section.len() + q.len() + 350;
    let mut ctx = String::new();
    let mut sources = Vec::new();
    for p in hits.iter() {
        let text = p
            .payload
            .get("text")
            .and_then(|v| v.as_str())
            .map(|s| s.as_str())
            .unwrap_or("");
        let src = p
            .payload
            .get("source")
            .and_then(|v| v.as_str())
            .map(|s| s.as_str())
            .unwrap_or("?");

        let n = sources.len() + 1;
        let block = format!("[{n}] {}\n\n", text.trim());
        if ctx.len() + block.len() + reserved > budget {
            break;
        }
        ctx.push_str(&block);
        sources.push(format!("[{n}] {src} (score {:.3})", p.score));
    }

    if sources.is_empty() {
        anyhow::bail!(
            "retrieved chunks + history do not fit in --ctx {}; raise --ctx, lower --chunk-size or --history",
            cli.ctx
        );
    }

    // 6. prompt: answer from the excerpts, combining them where relevant
    let prompt = format!(
        "You are a company assistant. Using ONLY the excerpts below, answer the latest question. \
         Combine information from several excerpts if relevant and keep the answer concise \
         (2-3 sentences). If the excerpts do not contain the answer, say \"I don't know\". \
         Cite excerpt numbers like [1].\n\n\
         {hist_section}Excerpts:\n{ctx}Latest question: {q}"
    );

    // 7. run asm-llm one-shot (greedy, chat template applied by default)
    let mut cmd = Command::new(&cli.bin);
    cmd.arg("-m")
        .arg(&cli.model)
        .arg("-p")
        .arg(&prompt)
        .arg("-n")
        .arg(cli.max_tokens.to_string())
        .arg("-c")
        .arg(cli.ctx.to_string())
        .arg("--temp")
        .arg("0")
        .arg("--pretok");
    if cli.threads > 0 {
        cmd.arg("-t").arg(cli.threads.to_string());
    }
    cmd.stderr(if cli.verbose {
        Stdio::inherit()
    } else {
        Stdio::null()
    });

    let out = cmd
        .output()
        .with_context(|| format!("failed to run {}", cli.bin))?;
    if !out.status.success() {
        anyhow::bail!("asm-llm exited with {}", out.status);
    }

    Ok(Some((
        strip_think(&String::from_utf8_lossy(&out.stdout)),
        sources,
    )))
}

fn print_answer(text: &str, sources: &[String]) {
    println!("{text}\n");
    println!("Sources:\n  {}\n", sources.join("\n  "));
}

/// Interactive loop with a sliding window of the last `cli.history` messages.
async fn chat(cli: &Cli, client: &Qdrant, emb: &mut TextEmbedding, k: u64) -> Result<()> {
    let mut history: Vec<Msg> = Vec::new();
    println!(
        "ragasm chat (remembering last {} messages; /clear, /quit)\n",
        cli.history
    );
    let stdin = std::io::stdin();

    loop {
        print!("you> ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.read_line(&mut line)? == 0 {
            break; // EOF (Ctrl-D)
        }
        let q = line.trim();
        match q {
            "" => continue,
            "/quit" | "/exit" => break,
            "/clear" => {
                history.clear();
                println!("history cleared\n");
                continue;
            }
            _ => {}
        }

        match answer(cli, client, emb, q, k, &history).await {
            Err(e) => eprintln!("error: {e:#}\n"),
            Ok(None) => println!("\n{NOT_RELATED}\n"),
            Ok(Some((text, sources))) => {
                println!();
                print_answer(&text, &sources);

                // only remember turns that were actually answered from the docs
                if cli.history > 0 {
                    history.push(Msg {
                        role: Role::User,
                        text: q.to_string(),
                    });
                    history.push(Msg {
                        role: Role::Assistant,
                        text,
                    });
                    if history.len() > cli.history {
                        let excess = history.len() - cli.history;
                        history.drain(..excess);
                    }
                }
            }
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let client = Qdrant::from_url(&cli.qdrant).build()?;

    match &cli.cmd {
        Cmd::Reset => {
            client.delete_collection(&cli.collection).await?;
            println!("deleted collection '{}'", cli.collection);
            Ok(())
        }
        cmd => {
            let mut emb = TextEmbedding::try_new(
                TextInitOptions::new(EmbeddingModel::BGESmallENV15)
                    .with_show_download_progress(true),
            )?;
            match cmd {
                Cmd::Ingest { files } => ingest(&cli, &client, &mut emb, files).await,
                Cmd::Ask { question, k } => {
                    match answer(&cli, &client, &mut emb, question, *k, &[]).await? {
                        None => println!("{NOT_RELATED}"),
                        Some((text, sources)) => print_answer(&text, &sources),
                    }
                    Ok(())
                }
                Cmd::Chat { k } => chat(&cli, &client, &mut emb, *k).await,
                Cmd::Reset => unreachable!(),
            }
        }
    }
}
