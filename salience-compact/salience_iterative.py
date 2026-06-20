"""
Iterative SalienceCompact vs baselines on LOCOMO -- replicates the protocol of
the Parallel Context Compaction paper (Cim et al., 2026):

  feed the conversation turn-by-turn (history accumulates) -> whenever it exceeds
  a threshold, compact it down -> CONTINUE adding turns -> compact again -> ...

This is the realistic agentic loop: compaction fires REPEATEDLY and each
compaction operates on the OUTPUT of the previous one (compounding loss). That
is the difference from the one-shot harness (salience_locomo.py).

Two things this measures that one-shot can't:
  1. Accuracy under compounding compaction (the real loop).
  2. Run-to-run STABILITY (--repeats): summarization drifts run to run (paper's
     Takeaway #4); extractive selection is far more stable. We expect salience to
     win on stability, a result the paper does not report for a selection method.

Reuses all compaction/scoring/QA logic from salience_locomo.py -- only the outer
loop is new.

Usage:
  python salience_iterative.py --budgets 2000 --categories 1,4 \
    --trigger-factor 1.5 --repeats 3 --gen-temp 0.7 --run-qa --out iter.json
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

import salience_locomo as S  # reuse everything


# ---------------------------------------------------------------------------
# Iterative simulation: accumulate turns, compact when over threshold, repeat.
# Returns (final_context_str, surviving_real_dia_ids:set, num_compactions).
# ---------------------------------------------------------------------------
SUMMARY_PREFIX = "__summary__"


def _is_summary(item: dict) -> bool:
    return item["dia_id"].startswith(SUMMARY_PREFIX)


def _items_text(items: list[dict]) -> str:
    return "\n".join(S.turn_line(it) for it in items)


def _items_tokens(items: list[dict]) -> int:
    return S.est_tokens(_items_text(items))


def simulate_iterative(
    turns: list[dict],
    budget: int,
    mode: str,
    scores: dict[str, float],
    trigger: int,
    gen_temp: float,
) -> tuple[str, set, int]:
    """Replay the conversation, compacting whenever working set exceeds `trigger`.

    Extractive modes (recency/uniform/salience) prune real turns -- working stays
    a list of real turns. `naive` summarizes the working set into one summary item
    (abstractive); subsequent turns append to that summary, and the next compaction
    re-summarizes summary+new turns (compounding)."""
    working: list[dict] = []
    n_compactions = 0
    summary_counter = 0

    def compact_working() -> list[dict]:
        nonlocal summary_counter
        if mode == "naive":
            # Summarize EVERYTHING currently in the working set into one item.
            full = _items_text(working)
            # Cap summary length: dense summary in <= budget tokens. Capping
            # generation length keeps the repeated-summary loop tractable.
            gen_tokens = min(budget, 700)
            target_words = max(50, int(gen_tokens * 0.7))
            prompt = (
                "Summarize this conversation so far, preserving as many concrete "
                "facts, names, dates, events, and preferences as possible. Be dense "
                f"and factual. Target length: about {target_words} words.\n\n"
                f"{full}\n\nSummary:"
            )
            try:
                summary = S.ollama_generate(
                    S.SCORER_MODEL, prompt, num_predict=gen_tokens, temperature=gen_temp
                )
            except Exception:
                summary = full[: budget * 4]
            summary_counter += 1
            return [{"dia_id": f"{SUMMARY_PREFIX}{summary_counter}", "speaker": "[summary]", "text": summary}]

        # Extractive modes: pick which real turns to keep within budget.
        real = working  # extractive never creates summary items
        if mode == "recency":
            _, keep_ids = S.compact_recency(real, budget)
        elif mode == "uniform":
            _, keep_ids = S.compact_uniform(real, budget)
        elif mode == "salience":
            _, keep_ids = S.compact_salience(real, budget, scores)
        else:
            raise ValueError(mode)
        return [t for t in real if t["dia_id"] in keep_ids]

    for t in turns:
        working.append(t)
        if _items_tokens(working) > trigger:
            working = compact_working()
            n_compactions += 1

    final_text = _items_text(working)
    surviving = {it["dia_id"] for it in working if not _is_summary(it)}
    return final_text, surviving, n_compactions


# ---------------------------------------------------------------------------
# One full pass over the dataset (one "repeat")
# ---------------------------------------------------------------------------
def run_pass(data, categories, budgets, modes, trigger_factor, gen_temp, workers, run_qa, max_qa, scores_cache, health):
    # results[budget][mode][cat] -> metric lists
    results = {b: {m: defaultdict(lambda: {"survival": [], "f1": [], "em": [], "compactions": []}) for m in modes} for b in budgets}

    for conv in tqdm(data, desc="conversations", leave=False):
        turns = S.flatten_turns(conv)
        qas = [q for q in conv.get("qa", []) if q.get("category") in categories and "question" in q]
        if max_qa:
            qas = qas[:max_qa]
        if not qas:
            continue

        # Scores are deterministic (temp 0) -> compute once per conv, reuse across repeats.
        sid = conv.get("sample_id", id(conv))
        if sid not in scores_cache:
            scores_cache[sid], _ = S.score_turns(turns, workers)
        scores = scores_cache[sid]

        for budget in budgets:
            trigger = int(budget * trigger_factor)
            for mode in modes:
                ctx, surviving, n_comp = simulate_iterative(turns, budget, mode, scores, trigger, gen_temp)

                for q in qas:
                    cat = q["category"]
                    surv = S.evidence_survival(q.get("evidence", []), surviving)
                    if surv is not None:
                        results[budget][mode][cat]["survival"].append(surv)
                    results[budget][mode][cat]["compactions"].append(n_comp)

                if run_qa:
                    def do_qa(q):
                        pred = S.answer_question(ctx, q["question"])
                        gold = str(q.get("answer", ""))
                        return q["category"], S.f1(pred, gold), S.exact_match(pred, gold), (pred.strip() == "")

                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        for cat, f1v, emv, empty in ex.map(do_qa, qas):
                            results[budget][mode][cat]["f1"].append(f1v)
                            results[budget][mode][cat]["em"].append(emv)
                            health["total"] += 1
                            health["empty"] += int(empty)
    return results


def avg(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def std(xs):
    if len(xs) < 2:
        return 0.0
    m = avg(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-file", default="data/locomo10.json")
    ap.add_argument("--budgets", default="2000")
    ap.add_argument("--categories", default="1,4")
    ap.add_argument("--trigger-factor", type=float, default=1.5,
                    help="compact when working set exceeds budget*factor")
    ap.add_argument("--repeats", type=int, default=1, help="run the whole eval N times for stability")
    ap.add_argument("--gen-temp", type=float, default=0.7,
                    help="temperature for summarization (paper shows summaries drift run-to-run)")
    ap.add_argument("--max-qa-per-conv", type=int, default=0)
    ap.add_argument("--max-convs", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--run-qa", action="store_true")
    ap.add_argument("--out", default="iter_results.json")
    args = ap.parse_args()

    budgets = [int(b) for b in args.budgets.split(",")]
    categories = {int(c) for c in args.categories.split(",")}
    data = json.load(open(args.data_file))
    if args.max_convs:
        data = data[: args.max_convs]
    modes = ["naive", "recency", "uniform", "salience"]

    # Run --repeats full passes; collect per-pass aggregate F1/survival so we can
    # measure run-to-run stability (coefficient of variation).
    per_repeat = []  # per_repeat[r][budget][cat][mode] = {f1, survival, em}
    scores_cache = {}  # sample_id -> turn scores, reused across repeats
    health = {"total": 0, "empty": 0}  # detect silent model failures (ollama down)
    for r in range(args.repeats):
        if args.repeats > 1:
            print(f"\n===== repeat {r + 1}/{args.repeats} =====")
        res = run_pass(data, categories, budgets, modes, args.trigger_factor,
                       args.gen_temp, args.workers, args.run_qa, args.max_qa_per_conv, scores_cache, health)
        snap = {}
        for b in budgets:
            snap[b] = {}
            for cat in sorted(categories):
                snap[b][cat] = {}
                for m in modes:
                    d = res[b][m][cat]
                    snap[b][cat][m] = {
                        "f1": avg(d["f1"]),
                        "survival": avg(d["survival"]),
                        "em": avg(d["em"]),
                        "compactions": avg(d["compactions"]),
                        "n": len(d["compactions"]),
                    }
        per_repeat.append(snap)

    # ---- Health check: catch silent model failures before trusting any number ----
    if args.run_qa and health["total"]:
        empty_rate = health["empty"] / health["total"]
        print(f"\n[health] empty answers: {health['empty']}/{health['total']} ({empty_rate:.1%})")
        if empty_rate > 0.05:
            print("  *** WARNING: high empty-answer rate -> the model server likely went DOWN mid-run.")
            print("  *** These F1/accuracy numbers are NOT trustworthy. Restart ollama and re-run. ***")
        else:
            print("  OK -- model answered throughout; numbers are trustworthy.")

    # ---- Report ----
    print("\n" + "=" * 90)
    print("ITERATIVE RESULTS  (compaction fires repeatedly; survival/F1/EM as before)")
    if args.repeats > 1:
        print(f"Stability over {args.repeats} repeats: value = mean,  CV% = run-to-run coefficient of variation")
        print("Lower CV% = more stable. Expect salience << naive on CV (extractive vs summarization).")
    print("=" * 90)

    summary = {}
    for b in budgets:
        print(f"\n### Budget = {b} tokens   (trigger at {int(b * args.trigger_factor)}, gen-temp {args.gen_temp})")
        if args.repeats > 1:
            hdr = f"{'category':<14}{'mode':<10}{'#compact':>9}{'survival':>20}{'F1':>20}"
        else:
            hdr = f"{'category':<14}{'mode':<10}{'#compact':>9}{'survival':>10}{'F1':>9}{'EM':>9}"
        print(hdr)
        print("-" * len(hdr))
        summary[b] = {}
        for cat in sorted(categories):
            summary[b][cat] = {}
            for m in modes:
                f1s = [pr[b][cat][m]["f1"] for pr in per_repeat]
                survs = [pr[b][cat][m]["survival"] for pr in per_repeat]
                ncomp = avg([pr[b][cat][m]["compactions"] for pr in per_repeat])
                f1_mean, f1_std = avg(f1s), std(f1s)
                surv_mean = avg(survs)
                f1_cv = (100 * f1_std / f1_mean) if f1_mean else 0.0
                cat_label = f"{cat}:{S.CATEGORY_NAMES.get(cat, '?')}"
                summary[b][cat][m] = {
                    "f1_mean": f1_mean, "f1_cv_pct": f1_cv,
                    "survival_mean": surv_mean, "compactions": ncomp,
                    "n_repeats": args.repeats,
                }
                surv_s = f"{surv_mean:.3f}" if survs and surv_mean == surv_mean else "  -  "
                if args.repeats > 1:
                    print(f"{cat_label:<14}{m:<10}{ncomp:>9.1f}{surv_s:>20}{f'{f1_mean:.3f} (CV {f1_cv:.0f}%)':>20}")
                else:
                    em_mean = avg([pr[b][cat][m]["em"] for pr in per_repeat])
                    f1_s = f"{f1_mean:.3f}" if any(f1s) else "  -  "
                    em_s = f"{em_mean:.3f}" if em_mean == em_mean else "  -  "
                    print(f"{cat_label:<14}{m:<10}{ncomp:>9.1f}{surv_s:>10}{f1_s:>9}{em_s:>9}")

    json.dump(summary, open(args.out, "w"), indent=2)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
