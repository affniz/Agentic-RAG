import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import ReactMarkdown, { defaultUrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import { api } from "./api";
import type { ChunkView, Citation, ConversationSummary, Feedback, Health, ModelCall, Step, Turn } from "./types";

// ---------------------------------------------------------------- icons

const svg = (d: ReactNode, cls = "h-4 w-4") => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round"
       strokeLinejoin="round" className={cls} aria-hidden>{d}</svg>
);
export const Icon = {
  search: (c?: string) => svg(<><circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" /></>, c),
  doc: (c?: string) => svg(<><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z" /><path d="M14 3v5h5M9 13h6M9 17h4" /></>, c),
  list: (c?: string) => svg(<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01" />, c),
  check: (c?: string) => svg(<path d="M20 6 9 17l-5-5" />, c),
  x: (c?: string) => svg(<path d="M18 6 6 18M6 6l12 12" />, c),
  alert: (c?: string) => svg(<><circle cx="12" cy="12" r="9" /><path d="M12 8v4M12 16h.01" /></>, c),
  plus: (c?: string) => svg(<path d="M12 5v14M5 12h14" />, c),
  menu: (c?: string) => svg(<path d="M4 6h16M4 12h16M4 18h16" />, c),
  send: (c?: string) => svg(<path d="M5 12h14M13 6l6 6-6 6" />, c),
  chevron: (c?: string) => svg(<path d="m9 6 6 6-6 6" />, c),
  upload: (c?: string) => svg(<path d="M12 16V4M7 9l5-5 5 5M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" />, c),
  refresh: (c?: string) => svg(<path d="M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7" />, c),
  chat: (c?: string) => svg(<path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z" />, c),
  cloud: (c?: string) => svg(<path d="M7 18a4.5 4.5 0 0 1-.6-9 6 6 0 0 1 11.5 1.5A3.8 3.8 0 0 1 17.5 18z" />, c),
  folder: (c?: string) => svg(<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />, c),
  thumbUp: (c?: string) => svg(<path d="M7 10v11H4a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1zm0 0 4-7a2.5 2.5 0 0 1 3 3l-1 4h6a2 2 0 0 1 2 2.3l-1.4 7A2 2 0 0 1 17.6 21H7" />, c),
  thumbDown: (c?: string) => svg(<path d="M17 14V3h3a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1zm0 0-4 7a2.5 2.5 0 0 1-3-3l1-4H5a2 2 0 0 1-2-2.3l1.4-7A2 2 0 0 1 6.4 3H17" />, c),
  chart: (c?: string) => svg(<path d="M4 4v16h16M8 15l4-4 3 3 5-6" />, c),
  gear: (c?: string) => svg(<><circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z" /></>, c),
  scan: (c?: string) => svg(<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3M7 12h10" />, c),
  trash: (c?: string) => svg(<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3" />, c),
  spinner: (c = "h-4 w-4") => (
    <svg viewBox="0 0 24 24" className={`${c} animate-spin`} aria-hidden>
      <circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" strokeWidth="3" opacity=".2" />
      <path d="M21 12a9 9 0 0 0-9-9" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
    </svg>
  ),
};

// ---------------------------------------------------------------- sidebar

function ago(ts: number): string {
  const s = Date.now() / 1000 - ts;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}

export type View = "chat" | "documents" | "evals" | "settings";

const NAV: [View, string, (c?: string) => ReactNode][] = [
  ["chat", "Chat", Icon.chat], ["documents", "Documents", Icon.folder], ["evals", "Evals", Icon.chart], ["settings", "Settings", Icon.gear],
];

export function Sidebar(props: {
  conversations: ConversationSummary[];
  activeId: string | null;
  health: Health | null;
  view: View;
  onNavigate: (v: View) => void;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string) => void;
  onReset: () => void;
  onLogout?: () => void;
}) {
  const { conversations, activeId, health } = props;
  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-2 px-4 pb-3 pt-4">
        <div className="grid h-7 w-7 place-items-center rounded-md bg-indigo-600 text-white">{Icon.search("h-4 w-4")}</div>
        <span className="font-semibold tracking-tight">Agentic RAG</span>
      </div>
      <nav className="space-y-0.5 px-2 pb-3" aria-label="Sections">
        {NAV.map(([id, label, icon]) => (
          <button key={id} onClick={() => props.onNavigate(id)} aria-current={props.view === id ? "page" : undefined}
            className={`flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium ${props.view === id
              ? "bg-zinc-200/70 dark:bg-zinc-800" : "text-zinc-600 hover:bg-zinc-100 dark:text-zinc-400 dark:hover:bg-zinc-900"}`}>
            {icon()} {label}
          </button>
        ))}
      </nav>
      <div className="flex gap-2 px-3">
        <button onClick={props.onNew}
          className="flex flex-1 items-center gap-2 rounded-lg border border-zinc-200 px-3 py-2 text-sm font-medium hover:bg-zinc-100 dark:border-zinc-800 dark:hover:bg-zinc-900">
          {Icon.plus()} New chat
        </button>
        <button onClick={props.onReset} disabled={conversations.length === 0} title="Delete every conversation"
          className="rounded-lg border border-zinc-200 px-3 py-2 text-sm text-zinc-600 hover:bg-zinc-100 disabled:opacity-40 dark:border-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-900">
          Reset
        </button>
      </div>
      <nav className="mt-3 flex-1 overflow-y-auto px-2" aria-label="Conversations">
        {conversations.length === 0 && <p className="px-3 py-2 text-sm text-zinc-500">No conversations yet.</p>}
        {conversations.map((c) => (
          <div key={c.id}
            className={`group flex items-center rounded-lg ${c.id === activeId && props.view === "chat" ? "bg-zinc-200/70 dark:bg-zinc-800" : "hover:bg-zinc-100 dark:hover:bg-zinc-900"}`}>
            <button onClick={() => props.onSelect(c.id)} className="min-w-0 flex-1 px-3 py-2 text-left">
              <div className="truncate text-sm">{c.title}</div>
              <div className="mt-0.5 text-xs text-zinc-500">
                {c.answering ? "Answering…" : <>{ago(c.updated_at)} · ${c.cost_usd.toFixed(c.cost_usd < 0.01 ? 4 : 2)}</>}
              </div>
            </button>
            <button onClick={() => props.onDelete(c.id)} aria-label={`Delete ${c.title}`}
              className="mr-1 rounded p-1.5 text-zinc-400 opacity-0 hover:text-red-600 focus:opacity-100 group-hover:opacity-100">
              {Icon.trash()}
            </button>
          </div>
        ))}
      </nav>
      <div className="border-t border-zinc-200 px-4 py-3 text-xs text-zinc-500 dark:border-zinc-800">
        {health ? (
          <div className="space-y-1">
            <div>{health.documents} documents · {health.chunks} chunks</div>
            <div>Reranker {health.reranker ? "on" : "off"}</div>
            {health.demo_mode && (
              <div className="inline-block rounded bg-amber-100 px-1.5 py-0.5 font-medium text-amber-800 dark:bg-amber-900/40 dark:text-amber-300">
                Demo mode: no model calls
              </div>
            )}
          </div>
        ) : "Connecting…"}
        {props.onLogout && (
          <button onClick={props.onLogout} className="mt-2 font-medium text-zinc-600 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100">
            Log out
          </button>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- steps

function resultCount(s: Step): ReactNode {
  if (s.status !== "done" || s.results == null) return null;
  return <span className="text-zinc-400"> → {s.results} result{s.results === 1 ? "" : "s"}</span>;
}

function stepLabel(s: Step): { icon: ReactNode; text: ReactNode } {
  const a = s.args as Record<string, string | number | null>;
  if (s.name === "search_knowledge_base")
    return { icon: Icon.search(), text: <>Searched <q className="font-medium text-zinc-700 dark:text-zinc-200">{a.query}</q>{a.source ? <> in {a.source}</> : null}{resultCount(s)}</> };
  if (s.name === "read_chunks")
    return { icon: Icon.doc(), text: <>Read <span className="font-medium text-zinc-700 dark:text-zinc-200">{a.source}</span> #{a.start}{a.end !== a.start ? `–${a.end}` : ""}</> };
  if (s.name === "list_documents") return { icon: Icon.list(), text: "Listed documents" };
  return { icon: Icon.list(), text: s.name };
}

const secs = (s: number) => (s < 1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(1)}s`);

function StepRow({ s }: { s: Step }) {
  const { icon, text } = stepLabel(s);
  return (
    <li className="flex items-start gap-2 text-sm text-zinc-500">
      <span className="mt-0.5 shrink-0">{icon}</span>
      <span className="min-w-0 flex-1">{text}</span>
      {s.seconds != null && <span className="mt-0.5 shrink-0 text-xs tabular-nums text-zinc-400">{secs(s.seconds)}</span>}
      <span className="mt-0.5 shrink-0">
        {s.status === "running" ? Icon.spinner("h-3.5 w-3.5")
          : s.status === "error" ? <span className="text-red-500">{Icon.alert("h-3.5 w-3.5")}</span>
          : <span className="text-emerald-600">{Icon.check("h-3.5 w-3.5")}</span>}
      </span>
    </li>
  );
}

/** A model call in the trace: how long it took, and how much of that was waiting for the API to start answering. */
function CallRow({ c }: { c: ModelCall }) {
  const waited = c.wait_seconds >= 1 && c.wait_seconds / Math.max(c.seconds, 0.01) >= 0.3;
  return (
    <li className="flex items-start gap-2 text-xs text-zinc-400">
      <span className="min-w-0 flex-1">
        Model call {c.step}{c.output_tokens != null && <> · {c.output_tokens.toLocaleString()} tokens out</>}
        {waited && <> · waited {secs(c.wait_seconds)} for the API to start</>}
        {!!c.retries && <span className="text-amber-700 dark:text-amber-400"> · retried {c.retries}×</span>}
      </span>
      <span className="shrink-0 tabular-nums">{secs(c.seconds)}</span>
    </li>
  );
}

export function Steps({ steps, timings = [], streaming }: { steps: Step[]; timings?: ModelCall[]; streaming: boolean }) {
  const [open, setOpen] = useState(false);
  if (steps.length === 0) return null;
  // Group tools under the model call that asked for them; answers saved before timings existed have neither.
  const grouped = timings.length > 0 && steps.every((s) => s.step != null);
  const model = timings.reduce((a, c) => a + c.seconds, 0);
  const waiting = timings.reduce((a, c) => a + c.wait_seconds, 0);
  const retries = timings.reduce((a, c) => a + (c.retries ?? 0), 0);
  const tools = new Map<number, number>();  // step -> its slowest tool (they run in parallel)
  steps.forEach((s) => { if (s.step != null) tools.set(s.step, Math.max(tools.get(s.step) ?? 0, s.seconds ?? 0)); });
  const toolTime = [...tools.values()].reduce((a, b) => a + b, 0);
  const running = steps.some((s) => s.status === "running");
  const searches = steps.filter((s) => s.name === "search_knowledge_base").length;
  const reads = steps.filter((s) => s.name === "read_chunks").length;
  const summary = [searches && `${searches} search${searches > 1 ? "es" : ""}`, reads && `${reads} read${reads > 1 ? "s" : ""}`]
    .filter(Boolean).join(", ") || `${steps.length} steps`;
  const expanded = open || streaming;
  return (
    <div className="mb-2">
      <button onClick={() => setOpen(!open)} aria-expanded={expanded}
        className="flex items-center gap-1.5 text-sm text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200">
        {running ? Icon.spinner() : <span className={`transition ${expanded ? "rotate-90" : ""}`}>{Icon.chevron()}</span>}
        {running ? "Researching…" : summary}
      </button>
      {expanded && (
        <ol className="mt-2 space-y-1.5 border-l border-zinc-200 pl-4 dark:border-zinc-800">
          {grouped
            ? timings.map((c) => [
                <CallRow key={`call-${c.step}`} c={c} />,
                ...steps.filter((s) => s.step === c.step).map((s) => <StepRow key={s.id} s={s} />),
              ])
            : steps.map((s) => <StepRow key={s.id} s={s} />)}
        </ol>
      )}
      {expanded && !streaming && timings.length > 0 && (
        <p className="mt-2 pl-4 text-xs text-zinc-400">
          Model {secs(model)}{waiting >= 1 && <> (of which {secs(waiting)} waiting for the API to start)</>}
          {grouped && <> · tools {secs(toolTime)}</>}
          {retries > 0 && <span className="text-amber-700 dark:text-amber-400"> · {retries} automatic retr{retries === 1 ? "y" : "ies"} (rate limit or overload)</span>}
        </p>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- answer + citations

// [source#n], or several in one bracket: [a.md#1, b.md#2]. A source name may contain "#", so the chunk
// number is the last "#<digits>" of each part. It may also contain [brackets], as in "plan [1AbCdefg].md",
// unless they are a citation themselves. Same rules as find_citations() in rag/agent.py.
const CITE = /\[((?:[^[\]\n]|\[(?![^[\]\n]*#\d+\])[^[\]\n]*\])*#\d+)\]/g;
const CITE_PART = /\s*(.+?)#(\d+)\s*(?:[,;]|$)/g;

export type CiteRef = { source: string; index: number };

const citeParts = (inner: string): CiteRef[] =>
  [...inner.matchAll(CITE_PART)].map((m) => ({ source: m[1].trim(), index: Number(m[2]) }));

/** Unique citations in order of first appearance - matches the numbering shown in the text. */
export function citationOrder(text: string): CiteRef[] {
  const out: CiteRef[] = [];
  for (const m of text.matchAll(CITE)) {
    for (const ref of citeParts(m[1])) {
      if (!out.some((r) => r.source === ref.source && r.index === ref.index)) out.push(ref);
    }
  }
  return out;
}

// Parentheses too, which encodeURIComponent keeps: "Policy (2025).md" would otherwise end the link early.
const citeTarget = (s: string) => encodeURIComponent(s).replace(/\(/g, "%28").replace(/\)/g, "%29");

/** Each citation as a `cite:` link, which Answer renders as a numbered button (so the link text isn't shown). */
const linkCitations = (text: string) =>
  text.replace(CITE, (whole, inner: string) => {
    const refs = citeParts(inner);
    return refs.length
      ? refs.map((r) => `[cite](cite:${citeTarget(r.source)}:${r.index})`).join("")
      : whole;
  });

/** Images in model output are never loaded: a document could trick the model into writing an image whose
 *  address carries private text, and the browser would send it with no click. */
export const NoImage = ({ alt }: { alt?: string }) =>
  <span className="text-zinc-500">[image not shown{alt ? `: ${alt}` : ""}]</span>;

export function Answer({ turn, onCite, onFeedback }: {
  turn: Turn;
  onCite: (c: CiteRef) => void;
  onFeedback?: (rating: Feedback["rating"] | null, comment?: string) => Promise<void>;
}) {
  const order = useMemo(() => citationOrder(turn.text), [turn.text]);
  const md = useMemo(() => linkCitations(turn.text), [turn.text]);
  const found = (c: CiteRef): Citation | undefined =>
    turn.citations.find((x) => x.source === c.source && x.index === c.index);

  return (
    <div>
      <div className={`prose-answer text-[15px] ${turn.streaming ? "cursor" : ""} ${turn.stop === "error" ? "text-red-600" : ""}`}>
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          urlTransform={(u) => (u.startsWith("cite:") ? u : defaultUrlTransform(u))}
          components={{
            img: ({ alt }) => <NoImage alt={alt} />,
            a: ({ href, children }) => {
              if (href?.startsWith("cite:")) {
                const [, src, idx] = href.match(/^cite:(.*):(\d+)$/) ?? [];
                const ref = { source: decodeURIComponent(src), index: Number(idx) };
                const n = order.findIndex((r) => r.source === ref.source && r.index === ref.index) + 1;
                const meta = found(ref);
                const missing = meta?.found === false;
                const unseen = !missing && meta?.shown === false;  // exists, but the model never read it
                return (
                  <button onClick={() => onCite(ref)}
                    title={missing ? `${ref.source} #${ref.index} does not exist`
                      : unseen ? `${ref.source} #${ref.index} - the model cited this without having read it`
                      : `${ref.source} #${ref.index}`}
                    className={`mx-0.5 inline-grid h-5 min-w-5 -translate-y-px place-items-center rounded-full px-1 align-middle text-[11px] font-semibold
                      ${missing ? "bg-red-100 text-red-700 dark:bg-red-900/40 dark:text-red-300"
                        : unseen ? "bg-amber-100 text-amber-800 hover:bg-amber-200 dark:bg-amber-900/40 dark:text-amber-300"
                        : "bg-indigo-100 text-indigo-700 hover:bg-indigo-200 dark:bg-indigo-900/50 dark:text-indigo-300 dark:hover:bg-indigo-900"}`}>
                    {n || "?"}
                  </button>
                );
              }
              return <a href={href} target="_blank" rel="noreferrer" className="text-indigo-600 underline">{children}</a>;
            },
          }}
        >
          {md}
        </ReactMarkdown>
      </div>

      {!turn.streaming && order.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5">
          {order.map((c, i) => {
            const meta = found(c);
            return (
              <button key={`${c.source}#${c.index}`} onClick={() => onCite(c)}
                className="flex max-w-full items-center gap-1.5 rounded-md border border-zinc-200 px-2 py-1 text-xs text-zinc-600 hover:border-indigo-300 hover:bg-indigo-50 dark:border-zinc-800 dark:text-zinc-400 dark:hover:border-indigo-800 dark:hover:bg-indigo-950/40">
                <span className="font-semibold text-indigo-600 dark:text-indigo-400">{i + 1}</span>
                <span className="truncate">{c.source}</span>
                {meta?.shown === false && meta.found && <span className="shrink-0 text-amber-700 dark:text-amber-400" title="The model cited this chunk without having read it">not read</span>}
                {meta?.section && <span className="hidden truncate text-zinc-400 sm:inline">· {meta.section.split(" > ").pop()}</span>}
              </button>
            );
          })}
        </div>
      )}

      {!turn.streaming && (turn.usage || onFeedback) && (
        <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1">
          {turn.usage && (
            <div className="text-xs text-zinc-400" title={`${(turn.usage.input_tokens + turn.usage.cache_read_tokens + turn.usage.cache_write_tokens).toLocaleString()} input / ${turn.usage.output_tokens.toLocaleString()} output tokens${turn.model ? ` · ${turn.model}` : ""}`}>
              {turn.cost_usd != null && <>~${turn.cost_usd.toFixed(4)} · </>}
              {turn.usage.api_calls} API call{turn.usage.api_calls === 1 ? "" : "s"}
              {turn.seconds != null && <> · {turn.seconds.toFixed(1)}s</>}
            </div>
          )}
          {(turn.stop === "step_limit" || turn.stop === "cost_limit") && (
            <span className="text-xs text-amber-700 dark:text-amber-400" title="Change the limit on the Settings screen">
              {turn.stop === "step_limit" ? "Stopped early: step limit reached" : "Stopped early: cost limit reached"}
            </span>
          )}
          {onFeedback && turn.stop !== "error" && <FeedbackButtons feedback={turn.feedback ?? null} onChange={onFeedback} />}
        </div>
      )}
    </div>
  );
}

function FeedbackButtons({ feedback, onChange }: {
  feedback: Feedback | null;
  onChange: (rating: Feedback["rating"] | null, comment?: string) => Promise<void>;
}) {
  const [editing, setEditing] = useState(false);
  const [comment, setComment] = useState(feedback?.comment ?? "");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function save(rating: Feedback["rating"] | null, text = "") {
    setSaving(true);
    setError(null);
    try {
      await onChange(rating, text);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSaving(false);
    }
  }

  const click = (rating: Feedback["rating"]) => {
    if (feedback?.rating === rating) {
      setEditing(false);
      return save(null); // clicking the active thumb again removes the feedback
    }
    setComment("");
    setEditing(rating === "down");
    return save(rating);
  };

  const thumb = (rating: Feedback["rating"], icon: ReactNode, label: string) => (
    <button onClick={() => click(rating)} disabled={saving} aria-pressed={feedback?.rating === rating} aria-label={label} title={label}
      className={`rounded p-1 disabled:opacity-50 ${feedback?.rating === rating
        ? "bg-indigo-100 text-indigo-700 dark:bg-indigo-900/50 dark:text-indigo-300"
        : "text-zinc-400 hover:bg-zinc-100 hover:text-zinc-700 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"}`}>
      {icon}
    </button>
  );

  return (
    <>
      <div className="flex items-center gap-0.5">
        {thumb("up", Icon.thumbUp("h-3.5 w-3.5"), "Good answer")}
        {thumb("down", Icon.thumbDown("h-3.5 w-3.5"), "Bad answer")}
        {feedback?.rating === "down" && !editing && (
          <button onClick={() => { setComment(feedback.comment); setEditing(true); }}
            className="ml-1 text-xs text-zinc-400 underline-offset-2 hover:text-zinc-700 hover:underline dark:hover:text-zinc-200">
            {feedback.comment ? "Edit correction" : "Add correction"}
          </button>
        )}
        {error && <span className="ml-1 text-xs text-red-600">{error}</span>}
      </div>
      {editing && (
        <form className="w-full" onSubmit={async (e) => { e.preventDefault(); await save("down", comment.trim()); setEditing(false); }}>
          <label className="mb-1 block text-xs text-zinc-500" htmlFor="fb-comment">
            What should the answer have been? Optional, but a 👎 needs this to become an eval question.
          </label>
          <textarea id="fb-comment" rows={2} value={comment} onChange={(e) => setComment(e.target.value)} autoFocus
            className="w-full rounded-lg border border-zinc-200 bg-transparent px-2.5 py-1.5 text-sm outline-none focus:border-indigo-400 dark:border-zinc-800" />
          <div className="mt-1 flex gap-2">
            <button type="submit" disabled={saving}
              className="rounded-md bg-indigo-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50">Save</button>
            <button type="button" onClick={() => setEditing(false)}
              className="rounded-md px-2.5 py-1 text-xs text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800">Skip</button>
          </div>
        </form>
      )}
    </>
  );
}

// ---------------------------------------------------------------- citation panel

export function CitationPanel({ cite, onClose, onNavigate }: {
  cite: CiteRef;
  onClose: () => void;
  onNavigate: (c: CiteRef) => void;
}) {
  const [view, setView] = useState<ChunkView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const citedRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let live = true;
    setError(null);
    api.chunk(cite.source, cite.index)
      .then((v) => live && setView(v))
      .catch((e) => live && (setView(null), setError(String(e.message ?? e))));
    return () => { live = false; };
  }, [cite.source, cite.index]);

  useEffect(() => {
    // Block body on purpose: scrollIntoView can return a Promise, which React would treat as a cleanup.
    citedRef.current?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [view]);

  const cited = view?.chunks.find((c) => c.cited);
  return (
    <div className="flex h-full flex-col">
      <div className="flex items-start gap-2 border-b border-zinc-200 px-4 py-3 dark:border-zinc-800">
        <div className="mt-0.5 text-zinc-400">{Icon.doc()}</div>
        <div className="min-w-0 flex-1">
          <div className="truncate text-sm font-semibold">{cite.source}</div>
          <div className="truncate text-xs text-zinc-500">
            Chunk {cite.index + 1}{view ? ` of ${view.total_chunks}` : ""}{cited?.section ? ` · ${cited.section}` : ""}
          </div>
        </div>
        <button onClick={onClose} aria-label="Close source panel"
          className="rounded p-1 text-zinc-400 hover:bg-zinc-100 hover:text-zinc-700 dark:hover:bg-zinc-800">{Icon.x()}</button>
      </div>
      <div className="flex-1 space-y-3 overflow-y-auto p-4">
        {error && <p className="text-sm text-red-600">Couldn't load this source: {error}</p>}
        {!view && !error && <p className="text-sm text-zinc-500">Loading…</p>}
        {view?.chunks.map((c) => (
          <div key={c.index} ref={c.cited ? citedRef : undefined}
            className={`rounded-lg p-3 text-sm leading-relaxed ${c.cited
              ? "border border-amber-300 bg-amber-50 dark:border-amber-700/60 dark:bg-amber-950/30"
              : "text-zinc-500"}`}>
            {c.section && <div className="mb-1 text-xs font-medium text-zinc-500">{c.section}</div>}
            <div className="whitespace-pre-wrap">{c.text}</div>
          </div>
        ))}
      </div>
      {view && (
        <div className="flex justify-between border-t border-zinc-200 px-4 py-2 text-sm dark:border-zinc-800">
          <button disabled={cite.index === 0} onClick={() => onNavigate({ ...cite, index: cite.index - 1 })}
            className="rounded px-2 py-1 text-zinc-600 hover:bg-zinc-100 disabled:opacity-30 dark:text-zinc-400 dark:hover:bg-zinc-800">← Earlier</button>
          <button disabled={cite.index >= view.total_chunks - 1} onClick={() => onNavigate({ ...cite, index: cite.index + 1 })}
            className="rounded px-2 py-1 text-zinc-600 hover:bg-zinc-100 disabled:opacity-30 dark:text-zinc-400 dark:hover:bg-zinc-800">Later →</button>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- composer

export function Composer({ disabled, onSend }: { disabled: boolean; onSend: (text: string) => void }) {
  const [text, setText] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [text]);
  const submit = () => {
    const t = text.trim();
    if (!t || disabled) return;
    onSend(t);
    setText("");
  };
  return (
    <div className="flex items-end gap-2 rounded-2xl border border-zinc-300 bg-white p-2 shadow-sm focus-within:border-indigo-400 dark:border-zinc-700 dark:bg-zinc-900">
      <textarea ref={ref} rows={1} value={text} onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); submit(); } }}
        placeholder="Ask about your documents…" aria-label="Message"
        className="max-h-[200px] flex-1 resize-none bg-transparent px-2 py-1.5 text-[15px] outline-none placeholder:text-zinc-400" />
      <button onClick={submit} disabled={disabled || !text.trim()} aria-label="Send"
        className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-indigo-600 text-white hover:bg-indigo-700 disabled:bg-zinc-300 dark:disabled:bg-zinc-700">
        {disabled ? Icon.spinner() : Icon.send()}
      </button>
    </div>
  );
}
