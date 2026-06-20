"""Score LoCoMo conversation turns by importance using the Anthropic API (Claude).
Runs on the Mac (key stays local). Outputs scores.json: {sample_id: {dia_id: score}}.
The pod harness loads this file via --scores-file, so the Anthropic key never touches the pod.

Usage:
  python anthropic_score.py --max-convs 1 --out scores_smoke.json   # smoke
  python anthropic_score.py --out scores.json                       # full
Key: reads ANTHROPIC_API_KEY env, or /tmp/akey if the env var is unset.
"""
import argparse
import json
import os
import re
import statistics
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm
import anthropic

MODEL = os.environ.get("ANTHROPIC_SCORER_MODEL", "claude-haiku-4-5")


def load_key():
    k = os.environ.get("ANTHROPIC_API_KEY")
    if not k and os.path.exists("/tmp/akey"):
        k = open("/tmp/akey").read().strip()
    if not k:
        raise SystemExit("No ANTHROPIC_API_KEY (env or /tmp/akey)")
    return k


client = anthropic.Anthropic(api_key=load_key())

PROMPT = (
    "You score how important one line of a long conversation is for later "
    "answering factual questions about it. Use the full 0.0-1.0 range.\n"
    "0.9 = a concrete fact a question could target (date, name, place, event, decision, plan, preference)\n"
    "0.5 = some useful context, not the key fact itself\n"
    "0.1 = filler: greetings, small talk, acknowledgements\n\n"
    "Line:\n{line}\n\n"
    "Reply with ONLY a number between 0.0 and 1.0."
)


def flatten_turns(conv):
    conv = conv.get("conversation", conv)
    turns, i = [], 1
    while f"session_{i}" in conv:
        for t in conv[f"session_{i}"]:
            turns.append({"dia_id": t["dia_id"], "speaker": t["speaker"], "text": t["text"]})
        i += 1
    return turns


def score_line(line):
    for _ in range(3):
        try:
            r = client.messages.create(
                model=MODEL, max_tokens=10,
                messages=[{"role": "user", "content": PROMPT.format(line=line)}],
            )
            txt = "".join(b.text for b in r.content if b.type == "text")
            m = re.search(r"[01](?:\.\d+)?", txt)
            return max(0.0, min(1.0, float(m.group()))) if m else 0.5
        except Exception:
            continue
    return 0.5  # neutral fallback after retries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-file", default="data/locomo10.json")
    ap.add_argument("--max-convs", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="scores.json")
    args = ap.parse_args()

    data = json.load(open(args.data_file))
    if args.max_convs:
        data = data[: args.max_convs]

    out = {}
    for conv in tqdm(data, desc="conversations"):
        sid = str(conv.get("sample_id"))
        turns = flatten_turns(conv)

        def work(t):
            return t["dia_id"], score_line(f"[{t['dia_id']}] {t['speaker']}: {t['text']}")

        scores = {}
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for dia, sc in tqdm(ex.map(work, turns), total=len(turns), leave=False, desc=f"scoring {sid}"):
                scores[dia] = sc
        out[sid] = scores

    json.dump(out, open(args.out, "w"))
    allv = [v for s in out.values() for v in s.values()]
    bins = [0] * 5
    for v in allv:
        bins[min(4, int(v * 5))] += 1
    print(f"\nscored {len(allv)} turns | min={min(allv):.2f} max={max(allv):.2f} mean={statistics.mean(allv):.2f}")
    print("distribution [0-.2)(.2-.4)(.4-.6)(.6-.8)(.8-1]:", bins)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
