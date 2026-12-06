/**
 * compact — pure logic for exporting a conversation and seeding the next one.
 *
 * An LM Studio plugin cannot clear the host's chat history (the SDK's
 * `pullHistory()` hands back a *copy*; there is no truncate/reset API). What it
 * *can* do is read the conversation in a prompt preprocessor and write it to a
 * file. This module holds the dependency-free, host-agnostic half of that:
 * trigger detection, transcript rendering, the summary instruction, reasoning
 * stripping, and filename stamping. The plugin supplies the SDK glue (pull the
 * history, write the files, call the model).
 *
 * Everything here takes plain `{ role, text }` records and instants as inputs so
 * it can be unit-tested without the LM Studio SDK.
 */

/** A single conversation turn, reduced to the fields we serialize. */
export interface TranscriptMessage {
  role: "user" | "assistant" | "system" | "tool";
  text: string;
}

/** Result of matching a user message against the compact trigger. */
export interface TriggerMatch {
  /** True when the message is the trigger (alone, or trigger + trailing note). */
  matched: boolean;
  /** Any text the user typed after the trigger word (trimmed; "" when none). */
  note: string;
}

/**
 * Detect the compact trigger at the start of a message or on its final line.
 *
 * Matches when the trimmed text equals the trigger, or begins with the trigger
 * followed by whitespace — so `/compact` and `/compact ship notes` both fire,
 * but `please /compact` and `/compacting` do not. The final-line exception
 * accommodates prepended preprocessor context without matching pasted commands.
 * The remainder (a free-text note) is returned trimmed.
 */
export function parseCompactTrigger(
  text: string,
  trigger: string,
): TriggerMatch {
  // Null-safe: the trigger may arrive undefined when LM Studio hasn't
  // materialized the global-config default. Never throw here — this runs
  // outside the plugin's try/catch, so a throw would fail the preprocessor open.
  const trig = (trigger ?? "").trim();
  const body = (text ?? "").trim();
  if (!trig || !body) return { matched: false, note: "" };

  // Accept the whole message or its final line. Earlier prompt-preprocessors in
  // the chain (time, memory, retrieval) can prepend content above the user's
  // trigger line. Restricting the alternate match to the FINAL line prevents a
  // `/compact` line inside pasted code, logs, or other quoted content from
  // unexpectedly exporting the conversation.
  const lines = body.split(/\r?\n/);
  for (const candidate of [body, lines[lines.length - 1] ?? ""]) {
    const line = candidate.trim();
    if (line === trig) return { matched: true, note: "" };
    if (line.startsWith(trig) && /\s/.test(line.charAt(trig.length))) {
      return { matched: true, note: line.slice(trig.length).trim() };
    }
  }
  return { matched: false, note: "" };
}

const ROLE_LABEL: Record<TranscriptMessage["role"], string> = {
  user: "User",
  assistant: "Assistant",
  system: "System",
  tool: "Tool",
};

export interface SerializeOpts {
  /** The conversation's system prompt, rendered as its own section when set. */
  systemPrompt?: string;
  /** Human-readable stamp for the document header (e.g. "2026-06-21 14:32"). */
  generatedAt?: string;
  /** Optional note the user appended to the trigger. */
  note?: string;
}

/**
 * Render a transcript to Markdown: a header, an optional system-prompt section,
 * then one `### N. <Role>` block per turn with the message verbatim in a quote.
 * Blank messages (e.g. an assistant turn that was only tool calls) collapse to a
 * `_(no text)_` placeholder so turn numbering stays faithful to the original.
 */
export function serializeTranscript(
  messages: readonly TranscriptMessage[],
  opts: SerializeOpts = {},
): string {
  const lines: string[] = ["# Conversation export"];
  if (opts.generatedAt) lines.push("", `_Exported ${opts.generatedAt}._`);
  if (opts.note) lines.push("", `**Note:** ${opts.note.replace(/\s+/g, " ")}`);
  lines.push(
    "",
    `_${messages.length} message${messages.length === 1 ? "" : "s"}._`,
  );

  if (opts.systemPrompt && opts.systemPrompt.trim()) {
    lines.push("", "## System prompt", "", quote(opts.systemPrompt));
  }

  lines.push("", "## Transcript");
  messages.forEach((m, i) => {
    const body = m.text.trim() ? quote(m.text) : "_(no text)_";
    lines.push("", `### ${i + 1}. ${ROLE_LABEL[m.role] ?? m.role}`, "", body);
  });

  return lines.join("\n") + "\n";
}

/** Prefix every line with `> ` so multi-line content stays one Markdown quote. */
function quote(text: string): string {
  return text
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map((l) => (l ? `> ${l}` : ">"))
    .join("\n");
}

/**
 * Default seed directive: a hand-off briefing written FOR the agent that will
 * resume the work in a fresh chat. Prose, concrete, no reasoning. Override it
 * per-chat via the plugin's "Summary instructions" config field (e.g. a
 * creative-writing recap). Whatever the directive, the transcript is appended
 * fenced as data.
 */
export const DEFAULT_SUMMARY_DIRECTIVE = [
  "Write a complete, well-narrated hand-off briefing for the AI agent that will",
  "continue this work in a fresh chat with NONE of the prior context. Address it",
  "directly to that agent as flowing, readable prose under short headed sections.",
  "Be thorough and self-contained: include everything needed to resume seamlessly,",
  "and use as much length as the material genuinely requires — do not cut detail",
  "for brevity. But stay information-dense: no padding, repetition, or filler.",
  "Cover the who / what / why / how / when: a full recap of the project and the",
  "work or story so far; the characters or people (names, roles, voices,",
  "relationships, arcs); the setting and timeline; the decisions made and the",
  "reasoning behind them; open threads, constraints, and the tone or style to",
  "honor; and exactly where things were left off with the immediate next step.",
  "Be concrete and specific — real names, facts, and short quotes where they",
  "matter. Narrate it as one continuous, coherent account, not terse fragments.",
  "Write the briefing directly: no reasoning, no analysis, no <think> blocks,",
  "no preamble.",
].join("\n");

/**
 * Build the instruction sent to the local model to summarize the conversation
 * into a "seed" the user pastes into a fresh chat. `directive` is the style/scope
 * of the seed (defaults to {@link DEFAULT_SUMMARY_DIRECTIVE}); the transcript is
 * always fenced so the model treats it as data, not instructions to follow.
 */
export function buildSummaryInstruction(
  transcript: string,
  directive?: string,
): string {
  // Neutralize the fence markers inside the payload so conversation text can't
  // forge an end-of-transcript and smuggle in top-level instructions.
  const fenced = transcript
    .trim()
    .replace(/<<<TRANSCRIPT|TRANSCRIPT>>>/g, "[…]");
  return [
    (directive ?? "").trim() || DEFAULT_SUMMARY_DIRECTIVE,
    "",
    "Read the conversation between the markers and write the briefing from it.",
    "",
    "<<<TRANSCRIPT",
    fenced,
    "TRANSCRIPT>>>",
  ].join("\n");
}

/** The conversation as plain `role: text` blocks — the summary payload. */
export function plainTranscript(
  messages: readonly TranscriptMessage[],
): string {
  return messages.map((m) => `${m.role}: ${m.text}`).join("\n\n");
}

/**
 * Pack the conversation into transcript chunks, each at most `maxChars` long,
 * splitting on turn boundaries so a chunk never cuts mid-message — unless a
 * single turn is itself larger than `maxChars`, in which case that one turn is
 * hard-split. Used to keep each summary model-call within the context window.
 */
export function chunkTranscript(
  messages: readonly TranscriptMessage[],
  maxChars: number,
): string[] {
  const budget = Math.max(1, Math.floor(maxChars));
  const chunks: string[] = [];
  let current = "";
  const flush = () => {
    if (current) chunks.push(current);
    current = "";
  };
  for (const m of messages) {
    const block = `${m.role}: ${m.text}`;
    if (block.length > budget) {
      // A single turn bigger than the budget: emit what we have, then slice it.
      flush();
      for (let i = 0; i < block.length; i += budget) {
        chunks.push(block.slice(i, i + budget));
      }
      continue;
    }
    const candidate = current ? `${current}\n\n${block}` : block;
    if (candidate.length > budget) {
      flush();
      current = block;
    } else {
      current = candidate;
    }
  }
  flush();
  return chunks;
}

/** Instruction to summarize one part of a chunked conversation (the map step). */
export function buildChunkSummaryInstruction(
  chunk: string,
  index: number,
  total: number,
): string {
  const fenced = chunk.trim().replace(/<<<TRANSCRIPT|TRANSCRIPT>>>/g, "[…]");
  return [
    "You are compacting a long conversation in parts so it can continue in a",
    `fresh chat. This is part ${index} of ${total}. Summarize THIS part into`,
    "concise notes: the goal, key decisions and their reasons, the state, and any",
    "open threads. Keep names, numbers, and specifics. Write only the notes — no",
    "preamble, no markers.",
    "",
    "<<<TRANSCRIPT",
    fenced,
    "TRANSCRIPT>>>",
  ].join("\n");
}

/** Instruction to merge ordered part-notes into one seed (the reduce step). */
export function buildReduceInstruction(
  partialNotes: string,
  directive?: string,
): string {
  const fenced = partialNotes.trim().replace(/<<<NOTES|NOTES>>>/g, "[…]");
  return [
    (directive ?? "").trim() || DEFAULT_SUMMARY_DIRECTIVE,
    "",
    "Below are ordered notes from consecutive parts of the conversation. Merge",
    "them into the single briefing described above — remove redundancy, keep the",
    "chronological thread.",
    "",
    "<<<NOTES",
    fenced,
    "NOTES>>>",
  ].join("\n");
}

/** Dependencies for {@link summarizeTranscript} — the model calls it needs. */
export interface SummarizeDeps {
  /** Run one model call on an instruction; returns cleaned text (or ""). */
  summarize: (instruction: string) => Promise<string>;
  /** Count tokens in a string with the model's own tokenizer. */
  countTokens: (text: string) => Promise<number>;
  /**
   * Max input tokens for a single summary call. Must be derived from the
   * model's **loaded** context window (with output headroom already reserved),
   * NOT the model's maximum — otherwise a single call can overflow the loaded
   * window. See the plugin's budget helper.
   */
  budgetTokens: number;
  /** Seed style/scope directive; defaults to {@link DEFAULT_SUMMARY_DIRECTIVE}. */
  directive?: string;
}

/**
 * Summarize a conversation into one hand-off seed that fits the model's loaded
 * context. The fit check and chunk sizing are measured with the model's real
 * tokenizer (`countTokens`) against `budgetTokens`, so neither a context probe
 * that reports the model maximum nor token-dense text can make a single call
 * exceed the window. When the whole transcript fits it's one call; otherwise
 * it's map-reduce: summarize each chunk, then merge the part-notes — so a long
 * conversation (exactly when compaction matters) still summarizes instead of
 * overflowing. `summarize` returns the cleaned (reasoning-stripped) text, or "".
 */
type TokenCounter = (text: string) => Promise<number>;
type InstructionBuilder = (text: string) => string;

/** Split text into pieces whose complete instructions fit the token budget. */
async function splitTextToFit(
  text: string,
  makeInstruction: InstructionBuilder,
  countTokens: TokenCounter,
  budgetTokens: number,
): Promise<string[]> {
  if ((await countTokens(makeInstruction(text))) <= budgetTokens) {
    return [text];
  }
  if ((await countTokens(makeInstruction(""))) > budgetTokens) {
    throw new Error(
      "The summary token budget is too small for the instruction wrapper. " +
        "Increase Max tokens per summary call or shorten Summary instructions.",
    );
  }

  // Binary-search each split with the model's real tokenizer. An average
  // chars-per-token estimate is unsafe for mixed prose, code, and Unicode.
  const pieces: string[] = [];
  let remaining = text;
  while (remaining) {
    let low = 1;
    let high = remaining.length;
    let best = 0;
    while (low <= high) {
      const mid = Math.floor((low + high) / 2);
      if (
        (await countTokens(makeInstruction(remaining.slice(0, mid)))) <=
        budgetTokens
      ) {
        best = mid;
        low = mid + 1;
      } else {
        high = mid - 1;
      }
    }
    if (best === 0) {
      throw new Error("Unable to fit a summary chunk within the token budget.");
    }
    pieces.push(remaining.slice(0, best));
    remaining = remaining.slice(best);
  }
  return pieces;
}

/** Pack logical parts into ordered batches without dropping or truncating them. */
async function packPartsToFit(
  parts: readonly string[],
  makeInstruction: InstructionBuilder,
  countTokens: TokenCounter,
  budgetTokens: number,
): Promise<string[][]> {
  const batches: string[][] = [];
  let current: string[] = [];
  const flush = () => {
    if (current.length) batches.push(current);
    current = [];
  };

  for (const part of parts) {
    if (current.length) {
      const candidate = [...current, part].join("\n\n");
      if ((await countTokens(makeInstruction(candidate))) <= budgetTokens) {
        current.push(part);
        continue;
      }
      flush();
    }

    if ((await countTokens(makeInstruction(part))) <= budgetTokens) {
      current = [part];
      continue;
    }

    // A single oversized part is split losslessly into independently fitting
    // pieces. Each becomes its own batch and is summarized before the next merge.
    const pieces = await splitTextToFit(
      part,
      makeInstruction,
      countTokens,
      budgetTokens,
    );
    for (const piece of pieces) batches.push([piece]);
  }
  flush();
  return batches;
}

/** Merge notes recursively; never truncate the newest notes to make them fit. */
async function reducePartials(
  partials: readonly string[],
  deps: SummarizeDeps,
): Promise<string> {
  const { summarize, countTokens, budgetTokens, directive } = deps;
  if (!partials.length) return "";

  let current = [...partials];
  for (let round = 0; round < 32; round++) {
    const combined = current.join("\n\n");
    const finalInstruction = buildReduceInstruction(combined, directive);
    if ((await countTokens(finalInstruction)) <= budgetTokens) {
      return (await summarize(finalInstruction)).trim();
    }

    const batches = await packPartsToFit(
      current,
      (notes) => buildReduceInstruction(notes, directive),
      countTokens,
      budgetTokens,
    );
    const next: string[] = [];
    for (const batch of batches) {
      const instruction = buildReduceInstruction(batch.join("\n\n"), directive);
      const note = (await summarize(instruction)).trim();
      if (note) next.push(note);
    }
    if (!next.length) return "";

    // A model that merely echoes its input must not cause an endless merge loop.
    // Fail explicitly instead; the already-written full transcript remains safe.
    const previousTokens = await countTokens(combined);
    const nextTokens = await countTokens(next.join("\n\n"));
    if (next.length >= current.length && nextTokens >= previousTokens) {
      throw new Error(
        "The summary model did not reduce the partial notes. " +
          "Increase the summary budget or try a different model.",
      );
    }
    current = next;
  }
  throw new Error("Summary merging did not converge after 32 rounds.");
}

export async function summarizeTranscript(
  messages: readonly TranscriptMessage[],
  deps: SummarizeDeps,
): Promise<string> {
  const { summarize, countTokens, budgetTokens, directive } = deps;
  const plain = plainTranscript(messages);
  const singleInstruction = buildSummaryInstruction(plain, directive);

  if ((await countTokens(singleInstruction)) <= budgetTokens) {
    return (await summarize(singleInstruction)).trim();
  }

  // Measure every chunk with the tokenizer. MAX_SAFE_INTEGER makes the measured
  // part labels at least as wide as the real labels, reserving their digit space.
  const parts = messages.map((m) => `${m.role}: ${m.text}`);
  const batches = await packPartsToFit(
    parts,
    (chunk) =>
      buildChunkSummaryInstruction(
        chunk,
        Number.MAX_SAFE_INTEGER,
        Number.MAX_SAFE_INTEGER,
      ),
    countTokens,
    budgetTokens,
  );

  const partials: string[] = [];
  for (const [i, batch] of batches.entries()) {
    const instruction = buildChunkSummaryInstruction(
      batch.join("\n\n"),
      i + 1,
      batches.length,
    );
    const note = (await summarize(instruction)).trim();
    if (note) partials.push(note);
  }
  return reducePartials(partials, deps);
}

/**
 * Strip chain-of-thought a local model may emit: balanced `<think>…</think>`
 * blocks (including ones carrying attributes, e.g. `<think type="x">`), plus a
 * dangling open/close tag if the pair is unbalanced. Returns the remaining text
 * trimmed, so a reasoning-only response collapses to "". Not nesting-aware —
 * the SDK's `nonReasoningContent` is the primary separation; this is a backstop.
 */
export function stripReasoning(text: string): string {
  return text
    .replace(/<think\b[^>]*>[\s\S]*?<\/think\s*>/gi, "")
    .replace(/<\/?think\b[^>]*>/gi, "")
    .trim();
}

/**
 * A filesystem-safe `YYYY-MM-DD-HHMMSS` stamp for the given instant in `tz`.
 * Uses Intl so the stamp reflects the configured wall-clock zone, not UTC.
 * Throws on an invalid timezone (the caller treats that as a config error).
 */
export function compactStamp(date: Date, tz: string): string {
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: tz,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }).formatToParts(date);
  const get = (t: string) => parts.find((p) => p.type === t)?.value ?? "";
  // Intl can emit "24" for midnight hour in some environments; normalize to 00.
  const hour = get("hour") === "24" ? "00" : get("hour");
  return `${get("year")}-${get("month")}-${get("day")}-${hour}${get("minute")}${get("second")}`;
}

/** Dump + seed filenames for a stamp, e.g. `compact-2026-06-21-1432.md`. */
export function compactFilenames(stamp: string): {
  dump: string;
  seed: string;
} {
  return { dump: `compact-${stamp}.md`, seed: `compact-${stamp}.seed.md` };
}
