# ragasm

Local RAG CLI in Rust: **fastembed** (bge-small-en-v1.5) for embeddings, **Qdrant** for vector search, **llm.asm** (Qwen3) for the answer.

<img width="1420" height="867" alt="ragasm" src="https://github.com/user-attachments/assets/855dba83-cb9b-4165-8734-b790da2289e9" />

What problem(s) are we solving?
1. Save token usage - unrelated queries get stock answer, they don't get sent to LLM.
2. No GPU required, response time is ok for basic query and summary of ingested documents
3. Deterministic ID's prevent duplicates - uuid::Uuid::new_v5
4. Using llm.asm for inference, which can run on bare metal https://github.com/alesha-pro/llm.asm#beyond-linux-beyond-cuda-beyond-the-operating-system

## Workflow

```
question -> embed -> Qdrant top-k -> drop chunks < --min-score
              |-- none left -> stock "not related" message (LLM never runs)
              `-- otherwise -> chunks + question -> asm-llm -> answer + sources
```

video : https://youtu.be/7FkGoZDg9Ec

## Setup

```bash
# 1. Qdrant
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 \
  -v qdrant_data:/qdrant/storage qdrant/qdrant

# 2. Put this folder inside (or next to) llm.asm, then build
cd ragasm && cargo build --release

# 3. Ingest your company docs (.txt / .md)
cd ..   # llm.asm root, so ./build/asm-llm and models/ resolve
./ragasm/target/release/ragasm ingest docs/*.md

# 4. Ask (single-shot) ...
./ragasm/target/release/ragasm ask "Who is the company director?" --verbose

# ... or chat, with memory of the last 3 messages
./ragasm/target/release/ragasm chat
```

Outside the `llm.asm` directory, set absolute paths:

```bash
export ASM_LLM="$HOME/Documents/rust/llm.asm/build/asm-llm"
export ASM_MODEL="$HOME/Documents/rust/llm.asm/models/qwen3-1.7b-q8_0.asmbin"
```

The first run downloads the embedding model (~130 MB) to `.fastembed_cache`.

## Commands

| Command | What it does |
|---|---|
| `ingest <files...>` | Chunk, embed, upsert. Re-ingesting a file overwrites its chunks. |
| `ask "<question>" [-k 3]` | Single-shot: retrieve, gate on score, answer with asm-llm. |
| `chat [-k 3]` | Interactive loop that remembers the last `--history` messages. `/clear` resets, `/quit` exits. |
| `reset` | Delete the collection. |

Useful flags: `--min-score 0.55`, `--ctx 2048`, `--max-tokens 256`, `--threads N`, `--chunk-size 800`, `--history 3`, `-v/--verbose`.

## Conversation history (`chat`)

The last `--history` messages (default 3, counting both user and assistant; `0` disables) are used in two ways:

1. **Retrieval:** a short follow-up (6 words or fewer, e.g. "and his deputy?") is searched together with the previous user message, so it still finds the right chunks. Longer questions are searched on their own, so an off-topic question can't borrow relevance from the last turn and slip past the threshold.
2. **Prompt:** the history is included, clipped to 300 bytes per message, as context only. The model is still told to answer from the excerpts.

Only turns that were answered from the docs are remembered; "not related" replies are not. History costs context, so with `--ctx 2048` expect fewer chunks to fit. Use `--verbose` to see when a follow-up is detected.

## Tuning the threshold

Run with `--verbose` on ~10 real questions and ~10 junk ones (e.g. "what is 2+3"), note the top scores, and set `--min-score` between the two groups. With the bge query prefix, relevant chunks usually land around 0.6-0.8 and unrelated ones around 0.3-0.5.

## Checks before you rely on it

1. **Does the 1.7B model load?** The `asm-llm` banner says Qwen3-0.6B. Test:
   `./build/asm-llm -m models/qwen3-1.7b-q8_0.asmbin -p "Capital of France?" -n 32`
   If the output is garbage, the engine has hard-coded 0.6B dimensions; use the 0.6B model or make the engine read dims from the `.asmbin` header.
2. **Is stdout clean?** Run `./build/asm-llm -m ... -p hi -n 16 2>/dev/null`. If the prompt or a banner is echoed, trim it in `ask()` before printing.
3. **Context.** Prompt + answer must fit `--ctx`. Try `--ctx 4096 -k 5` if the engine handles it.

## Known limits

- `ask` is single-shot; only `chat` has history. Follow-up detection is a word-count heuristic (6 words or fewer), so a long, vague follow-up won't be linked to the previous turn, and a short but self-contained question may pick up a little extra context.
- Only plain text / markdown ingestion; convert PDFs first.
- 1.7B is decent at extractive answers but will still stumble on multi-step synthesis.
- Not tool-calling: the Rust code decides when to retrieve, not the model.

## Tip

`is_char_boundary` is a method on `str` in Rust's standard library, so no import is needed.

`s.is_char_boundary(n)` returns `true` if byte position `n` sits at the start of a character (or at the very start or end of the string), and `false` if it lands in the middle of a multi-byte character.

It matters because Rust strings are UTF-8, where characters take 1 to 4 bytes. Plain ASCII is 1 byte each, but something like `é` is 2 bytes and `😀` is 4. Slicing a string at a byte index inside one of those characters makes Rust panic:

```rust
let s = "café";        // bytes: c a f [é = 2 bytes]
&s[..4]                // panic: byte 4 is in the middle of 'é'
&s[..3]                // ok: "caf"
&s[..5]                // ok: "café"
```

In `ragasm` it's used in `chunk()` and `clip()`:

```rust
let mut cut = max;
while !rest.is_char_boundary(cut) {
    cut -= 1;
}
```

The code wants to cut at `max` bytes. If that spot is inside a character, it steps back one byte at a time until it reaches a safe boundary. At most 3 steps are ever needed, since a character is at most 4 bytes. That keeps the splitting from crashing on documents with accented letters, smart quotes, emoji and the like.
