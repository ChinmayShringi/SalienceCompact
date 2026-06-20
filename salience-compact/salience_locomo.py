"""
SalienceCompact vs baselines on the LOCOMO benchmark.

Compares three compaction strategies on long conversations, then measures:
  1. evidence-survival  (model-free, instant): of the dialog turns each question
     NEEDS, what fraction survive compaction?  This is the objective kill-shot.
  2. QA accuracy (F1 + exact match): ask the question on the compacted context,
     score with LOCOMO's own metric.

Both are split by question category, so multi-hop (cat 1) vs single-hop (cat 4)
can be compared directly -- the regime SalienceCompact is meant to win.

Everything runs against a local model via ollama (Gemma on the H100).

Usage:
  ollama serve &
  ollama pull gemma3:4b
  python salience_locomo.py --budgets 1000,2000 --categories 1,4 --run-qa

Env:
  OLLAMA_URL    default http://localhost:11434
  SCORER_MODEL  default gemma3:4b   (salience scoring + naive summary)
  QA_MODEL      default gemma3:4b   (answering questions on compacted context)
"""

import argparse
import json
import os
import re
import string
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
SCORER_MODEL = os.environ.get("SCORER_MODEL", "gemma3:4b")
QA_MODEL = os.environ.get("QA_MODEL", "gemma3:4b")

CATEGORY_NAMES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}

# Rough token estimate (chars/4), consistent across all methods so the budget
# is a fair, relative comparison. Avoids a tokenizer dependency.
def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# LOCOMO QA scoring (SQuAD-style F1 + exact match), inlined to avoid pulling in
# bert_score/torch from the repo's evaluation.py.
# ---------------------------------------------------------------------------
def normalize_answer(s: str) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# ollama calls
# ---------------------------------------------------------------------------
def ollama_generate(model: str, prompt: str, json_format: bool = False, num_predict: int = 256, temperature: float = 0.0) -> str:
    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": num_predict},
    }
    if json_format:
        body["format"] = "json"
    # Retry transient failures (overload/timeout) so they don't silently become
    # empty answers -- this is what corrupted the first iterative run.
    last_err = None
    for attempt in range(3):
        try:
            r = requests.post(f"{OLLAMA_URL}/api/generate", json=body, timeout=300)
            r.raise_for_status()
            return r.json()["response"]
        except Exception as e:
            last_err = e
    raise last_err


# ---------------------------------------------------------------------------
# Load + flatten LOCOMO conversations
# ---------------------------------------------------------------------------
def flatten_turns(conv: dict) -> list[dict]:
    """Return ordered list of {dia_id, speaker, text, session} across all sessions.
    Accepts either the full sample or its inner 'conversation' dict."""
    conv = conv.get("conversation", conv)
    turns = []
    session_idx = 1
    while f"session_{session_idx}" in conv:
        for t in conv[f"session_{session_idx}"]:
            turns.append(
                {
                    "dia_id": t["dia_id"],
                    "speaker": t["speaker"],
                    "text": t["text"],
                    "session": session_idx,
                }
            )
        session_idx += 1
    return turns


def turn_line(t: dict) -> str:
    return f"[{t['dia_id']}] {t['speaker']}: {t['text']}"


# ---------------------------------------------------------------------------
# Salience scoring: score every turn once per conversation, cache the result.
# ---------------------------------------------------------------------------
def score_turns(turns: list[dict], workers: int) -> tuple[dict[str, float], dict]:
    """Return ({dia_id: importance 0-1}, stats). Scored independent of any single
    QA -- the scorer judges how 'load-bearing' a turn is for answering later
    questions about the conversation in general.

    stats carries scorer-health signals so a bad try-1 is diagnosable:
      failures  = calls that errored or returned unparseable JSON (-> neutral 0.5)
    """

    def score_one(t: dict) -> tuple[str, float, bool]:
        prompt = (
            "You score how important one line of a long conversation is for later "
            "answering factual questions about it. Use the FULL 0.0-1.0 range. "
            "Return JSON only.\n\n"
            "Use this scale:\n"
            "  0.9 = a concrete fact a question would target (a date, name, place, "
            "event, decision, plan, or stated preference)\n"
            "  0.6 = some useful context, but not the key fact itself\n"
            "  0.3 = minor/background chatter\n"
            "  0.1 = pure filler: greetings, 'lol', acknowledgements, small talk\n\n"
            "Examples:\n"
            '  "I started my new job at Google on May 3rd" -> {"importance": 0.9}\n'
            '  "Work has been keeping me really busy lately" -> {"importance": 0.5}\n'
            '  "Haha yeah totally, good to hear!" -> {"importance": 0.1}\n\n'
            f"Line:\n{turn_line(t)}\n\n"
            'Return JSON like {"importance": 0.7} with your score:'
        )
        try:
            resp = ollama_generate(SCORER_MODEL, prompt, json_format=True, num_predict=32)
            val = float(json.loads(resp).get("importance", 0.5))
            return t["dia_id"], max(0.0, min(1.0, val)), False
        except Exception:
            return t["dia_id"], 0.5, True  # neutral on failure, flagged

    scores: dict[str, float] = {}
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(score_one, t) for t in turns]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="scoring turns", leave=False):
            dia_id, val, failed = fut.result()
            scores[dia_id] = val
            failures += int(failed)
    return scores, {"failures": failures, "n": len(turns)}


# ---------------------------------------------------------------------------
# Compaction strategies.
# Each returns (context_string, preserved_dia_ids:set).
# preserved_dia_ids are the turns kept VERBATIM (used for evidence-survival).
# ---------------------------------------------------------------------------
def compact_recency(turns: list[dict], budget: int) -> tuple[str, set]:
    """Keep most-recent turns verbatim until the budget is full."""
    kept = []
    used = 0
    for t in reversed(turns):
        line = turn_line(t)
        tok = est_tokens(line)
        if used + tok > budget:
            break
        kept.append(t)
        used += tok
    kept.reverse()
    ctx = "\n".join(turn_line(t) for t in kept)
    return ctx, {t["dia_id"] for t in kept}


def compact_naive(turns: list[dict], budget: int) -> tuple[str, set]:
    """Uniform single-pass summary of the WHOLE conversation to ~budget tokens."""
    full = "\n".join(turn_line(t) for t in turns)
    target_words = max(50, int(budget * 0.7))  # ~0.7 words per token
    prompt = (
        "Summarize this conversation, preserving as many concrete facts, names, "
        "dates, events, and preferences as possible. Be dense and factual.\n"
        f"Target length: about {target_words} words.\n\n"
        f"{full}\n\nSummary:"
    )
    try:
        summary = ollama_generate(SCORER_MODEL, prompt, num_predict=int(budget * 1.2))
    except Exception:
        summary = full[: budget * 4]  # fallback: hard truncate
    return summary, set()  # abstractive: no verbatim turns survive


def compact_uniform(turns: list[dict], budget: int) -> tuple[str, set]:
    """CONTROL: keep evenly-spaced turns across the whole conversation to fill the
    budget. This is salience with flat scores -- it captures the *structural*
    advantage of sampling the full timeline, with NO smart scoring. Salience must
    beat THIS to prove the scorer adds value (not just whole-timeline coverage)."""
    if not turns:
        return "", set()
    avg_tok = max(1, sum(est_tokens(turn_line(t)) for t in turns) // len(turns))
    keep_count = max(1, min(len(turns), budget // avg_tok))
    stride = max(1, len(turns) // keep_count)
    kept = turns[::stride]
    # trim to budget
    out, used = [], 0
    for t in kept:
        tok = est_tokens(turn_line(t))
        if used + tok > budget:
            break
        out.append(t)
        used += tok
    ctx = "\n".join(turn_line(t) for t in out)
    return ctx, {t["dia_id"] for t in out}


def compact_salience(turns: list[dict], budget: int, scores: dict[str, float]) -> tuple[str, set]:
    """Keep highest-importance turns verbatim until budget; reassemble in order."""
    ranked = sorted(turns, key=lambda t: scores.get(t["dia_id"], 0.5), reverse=True)
    keep_ids = set()
    used = 0
    for t in ranked:
        tok = est_tokens(turn_line(t))
        if used + tok > budget:
            continue  # skip and keep trying smaller turns
        keep_ids.add(t["dia_id"])
        used += tok
    kept = [t for t in turns if t["dia_id"] in keep_ids]  # chronological order
    ctx = "\n".join(turn_line(t) for t in kept)
    return ctx, keep_ids


# ---------------------------------------------------------------------------
# QA on a compacted context
# ---------------------------------------------------------------------------
def answer_question(context: str, question: str) -> str:
    prompt = (
        "Answer the question using ONLY the conversation context below. "
        "Give the shortest possible answer (a name, date, or short phrase). "
        "If the answer is not in the context, reply exactly: Not mentioned.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\nAnswer:"
    )
    try:
        return ollama_generate(QA_MODEL, prompt, num_predict=64).strip()
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def evidence_survival(evidence: list, preserved: set) -> float | None:
    """Fraction of a question's evidence turns kept verbatim. None for abstractive
    methods (preserved empty) where literal survival is undefined."""
    if not preserved:
        return None
    ev = [e for e in evidence if isinstance(e, str)]
    if not ev:
        return None
    return sum(1 for e in ev if e in preserved) / len(ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-file", default="data/locomo10.json")
    ap.add_argument("--budgets", default="2000", help="comma-separated token budgets")
    ap.add_argument("--categories", default="1,2,3,4,5", help="comma-separated QA categories")
    ap.add_argument("--max-qa-per-conv", type=int, default=0, help="0 = all")
    ap.add_argument("--max-convs", type=int, default=0, help="0 = all 10")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--run-qa", action="store_true", help="also run QA accuracy (slower)")
    ap.add_argument("--diagnose", action="store_true", help="print scorer health, compaction sanity, dump sample QAs")
    ap.add_argument("--diagnose-samples", type=int, default=12, help="how many QA examples to dump when --diagnose")
    ap.add_argument("--out", default="salience_results.json")
    ap.add_argument("--scores-file", default="", help="precomputed importance scores {sample_id:{dia_id:score}} (e.g. from anthropic_score.py); skips local scorer")
    args = ap.parse_args()

    budgets = [int(b) for b in args.budgets.split(",")]
    categories = {int(c) for c in args.categories.split(",")}
    data = json.load(open(args.data_file))
    if args.max_convs:
        data = data[: args.max_convs]

    # Optional: load precomputed scores (e.g. Anthropic-scored on the Mac) so the
    # pod never needs the scorer model or the API key.
    preloaded_scores = json.load(open(args.scores_file)) if args.scores_file else {}

    modes = ["naive", "recency", "uniform", "salience"]
    # accumulators: results[budget][mode][category] -> dict of metric lists
    results = {b: {m: defaultdict(lambda: {"survival": [], "f1": [], "em": [], "tokens": []}) for m in modes} for b in budgets}

    # Diagnostics accumulators
    all_scores: list[float] = []
    scorer_failures = 0
    scorer_total = 0
    compaction_sanity: dict = {b: {m: {"turns_kept": [], "tokens": []} for m in modes} for b in budgets}
    sample_dumps: list[dict] = []

    for conv in tqdm(data, desc="conversations"):
        turns = flatten_turns(conv)
        qas = [q for q in conv.get("qa", []) if q.get("category") in categories and "question" in q]
        if args.max_qa_per_conv:
            qas = qas[: args.max_qa_per_conv]
        if not qas:
            continue

        # Score turns once (reused across all budgets). Prefer precomputed scores.
        sid = str(conv.get("sample_id"))
        if sid in preloaded_scores:
            sd = preloaded_scores[sid]
            scores = {t["dia_id"]: float(sd.get(t["dia_id"], 0.5)) for t in turns}
            sstats = {"failures": 0, "n": len(turns)}
        else:
            scores, sstats = score_turns(turns, args.workers)
        all_scores.extend(scores.values())
        scorer_failures += sstats["failures"]
        scorer_total += sstats["n"]

        for budget in budgets:
            contexts = {
                "naive": compact_naive(turns, budget),
                "recency": compact_recency(turns, budget),
                "uniform": compact_uniform(turns, budget),
                "salience": compact_salience(turns, budget, scores),
            }
            # Per-question sample rows for this budget (for --diagnose dump)
            want_samples = args.diagnose and len(sample_dumps) < args.diagnose_samples
            sample_rows = {q["question"]: {
                "sample_id": conv.get("sample_id"),
                "budget": budget,
                "category": q["category"],
                "question": q["question"],
                "gold": str(q.get("answer", "")),
                "evidence": q.get("evidence", []),
                "modes": {},
            } for q in qas} if want_samples else {}

            for mode, (ctx, preserved) in contexts.items():
                ctx_tokens = est_tokens(ctx)
                compaction_sanity[budget][mode]["turns_kept"].append(len(preserved))
                compaction_sanity[budget][mode]["tokens"].append(ctx_tokens)

                # Evidence-survival (model-free) for every QA
                for q in qas:
                    cat = q["category"]
                    surv = evidence_survival(q.get("evidence", []), preserved)
                    if surv is not None:
                        results[budget][mode][cat]["survival"].append(surv)
                    results[budget][mode][cat]["tokens"].append(ctx_tokens)
                    if want_samples:
                        sample_rows[q["question"]]["modes"].setdefault(mode, {})["survival"] = surv

                # QA accuracy (optional, parallel)
                if args.run_qa:
                    def run_qa(q):
                        pred = answer_question(ctx, q["question"])
                        gold = str(q.get("answer", ""))
                        return q, pred, f1(pred, gold), exact_match(pred, gold)

                    with ThreadPoolExecutor(max_workers=args.workers) as ex:
                        for q, pred, f1v, emv in tqdm(
                            ex.map(run_qa, qas), total=len(qas), desc=f"qa {mode} b={budget}", leave=False
                        ):
                            results[budget][mode][q["category"]]["f1"].append(f1v)
                            results[budget][mode][q["category"]]["em"].append(emv)
                            if want_samples:
                                sample_rows[q["question"]]["modes"].setdefault(mode, {})["prediction"] = pred

            if want_samples:
                for row in sample_rows.values():
                    if len(sample_dumps) < args.diagnose_samples:
                        sample_dumps.append(row)

    # ---- Report ----
    def avg(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    # ---- Diagnostics: read these FIRST if try-1 looks bad ----
    if args.diagnose:
        print("\n" + "#" * 78)
        print("# DIAGNOSTICS  (sanity-check try 1 before trusting any result)")
        print("#" * 78)

        # 1. Scorer health: if scores are all ~0.5 or failures are high, the
        #    scorer is broken and 'salience' is really just 'uniform'.
        fail_rate = scorer_failures / scorer_total if scorer_total else 0
        print(f"\n[scorer health]  failures={scorer_failures}/{scorer_total} ({fail_rate:.1%})")
        if all_scores:
            bins = [0, 0, 0, 0, 0]  # [0-.2)(.2-.4)(.4-.6)(.6-.8)(.8-1]
            for s in all_scores:
                bins[min(4, int(s * 5))] += 1
            tot = len(all_scores)
            labels = ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]
            print("  score distribution:")
            for lab, c in zip(labels, bins):
                bar = "#" * int(40 * c / tot)
                print(f"    {lab}: {c:>5} {bar}")
            spread = max(all_scores) - min(all_scores)
            if fail_rate > 0.1:
                print("  >> WARNING: high scorer failure rate -> check ollama / JSON format. "
                      "'salience' is falling back to neutral 0.5 and degrading to ~uniform.")
            if spread < 0.2 or (bins[2] / tot) > 0.7:
                print("  >> WARNING: scores barely vary -> scorer not discriminating. "
                      "Expect salience ~= uniform. Fix the scorer prompt/model.")

        # 2. Compaction sanity: did compaction actually happen?
        print("\n[compaction sanity]  turns kept / context tokens per mode")
        for budget in budgets:
            print(f"  budget={budget}:")
            for mode in modes:
                cs = compaction_sanity[budget][mode]
                tk = avg(cs["turns_kept"])
                tok = avg(cs["tokens"])
                note = ""
                if mode != "naive" and tok < budget * 0.4:
                    note = "  << far under budget (little to keep?)"
                if mode != "naive" and tok > budget * 1.1:
                    note = "  << OVER budget (bug)"
                print(f"    {mode:<9} turns_kept~{tk:6.1f}  tokens~{tok:7.1f}{note}")
        print("  (If recency/uniform/salience keep nearly ALL turns, the budget is too "
              "large and no method is actually compacting -> lower --budgets.)")

        # 3. Sample dump for eyeballing
        if sample_dumps:
            json.dump(sample_dumps, open("diagnose_samples.json", "w"), indent=2)
            print(f"\n[samples]  dumped {len(sample_dumps)} QA examples -> diagnose_samples.json")
            print("  Eyeball these: does salience preserve evidence that recency drops?")
            print("  If --run-qa, do predictions look reasonable, or is the QA model just weak?")

        # 4. What to suspect, by symptom
        print("\n[if results look bad, suspect:]")
        print("  - salience == uniform           -> scorer not discriminating (see score dist above)")
        print("  - ALL modes low QA, high surviv -> QA model too weak / bad prompt (see samples)")
        print("  - ALL modes ~equal             -> budget too large, nothing compacted (see sanity)")
        print("  - salience worst on single-hop -> EXPECTED (your known result); check multi-hop")
        print("#" * 78)

    summary = {}
    print("\n" + "=" * 78)
    print("RESULTS  (survival = evidence-turn survival; F1/EM = QA accuracy)")
    print("=" * 78)
    for budget in budgets:
        print(f"\n### Budget = {budget} tokens")
        header = f"{'category':<14}{'mode':<10}{'n':>5}{'survival':>10}{'F1':>8}{'EM':>8}"
        print(header)
        print("-" * len(header))
        summary[budget] = {}
        for cat in sorted(categories):
            summary[budget][cat] = {}
            for mode in modes:
                d = results[budget][mode][cat]
                n = len(d["tokens"])
                if n == 0:
                    continue
                row = {
                    "n": n,
                    "survival": avg(d["survival"]),
                    "f1": avg(d["f1"]),
                    "em": avg(d["em"]),
                    "avg_tokens": avg(d["tokens"]),
                }
                summary[budget][cat][mode] = row
                surv_s = f"{row['survival']:.3f}" if d["survival"] else "  -  "
                f1_s = f"{row['f1']:.3f}" if d["f1"] else "  -  "
                em_s = f"{row['em']:.3f}" if d["em"] else "  -  "
                cat_label = f"{cat}:{CATEGORY_NAMES.get(cat, '?')}"
                print(f"{cat_label:<14}{mode:<10}{n:>5}{surv_s:>10}{f1_s:>8}{em_s:>8}")

    json.dump(summary, open(args.out, "w"), indent=2)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
