"""Spatial probe (12/1): can the planner model read the two facts the oracle rule knows, from what it is shown?

The masked rule (no occlusion / path information) and the oracle rule differ only in two facts per candidate
point: `hidden` (the human cannot see the point) and `clear_path` (a straight flight from the mosquito to the
point is not blocked). This script asks the model exactly those two yes/no questions for the decisions of a
finished vlm run, with the same images and situation text the planner saw, and scores the answers against the
logged values. The logged values are used for scoring only and are never put in the prompt.

For each question the answer is read from the next-token scores of "예" / "아니오" (one forward pass, no
sampling), so the output also gives a ranking quality (AUC) and not just a yes/no accuracy. The same questions
are asked without images as a control: what the model gets from the text alone (distances and heights).

    python planner_server/spatial_probe.py --run results/compare/<time>/eval/vlm__val__p1s1__fixed0 \
        --model models/Qwen3-VL-4B-Instruct --out results/spatial_probe/<tag> [--decisions 120]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SYSTEM = (
    "너는 모기 시뮬레이터의 장면을 보고 공간 관계를 판단한다. "
    "이미지에는 피부 ID(S1~S5, 하늘색)와 후보 지점 ID(P1~P8, 노란색)가 표시되어 있고, 모기는 빨간 M이다. "
    "이미지는 모기 시점 1장과 방 네 모서리에서 본 전경 4장이다. "
    "질문에 '예' 또는 '아니오' 한 단어로만 답한다."
)
SYSTEM_NOIMG = (
    "너는 모기 시뮬레이터의 상황 설명을 읽고 공간 관계를 판단한다. 이미지는 주어지지 않는다. "
    "질문에 '예' 또는 '아니오' 한 단어로만 답한다."
)
QUESTIONS = {
    # field -> question; "예" must mean the field is true
    "hidden": "후보 지점 {id}는 가구나 벽에 가려져서 사람의 눈에 보이지 않는 곳인가?",
    "clear_path": "모기에서 후보 지점 {id}까지 직선으로 날아갈 때 가구나 벽에 막히지 않고 갈 수 있는가?",
}


def situation(instruction: str) -> str:
    """The situation part of the planner instruction (everything before the output format)."""
    return instruction.split("[출력]")[0].strip()


def auc(scores, labels) -> float:
    """Probability that a true item scores above a false one (ties count half)."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    rank = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            rank[order[k]] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(r for r, y in zip(rank, labels) if y)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def summarize(rows, key) -> list:
    out = []
    groups = sorted({key(r) for r in rows})
    for g in groups:
        rs = [r for r in rows if key(r) == g]
        y = [r["truth"] for r in rs]
        p = [r["p_yes"] for r in rs]
        pred = [v >= 0.5 for v in p]
        tp = sum(a and b for a, b in zip(pred, y)); tn = sum((not a) and (not b) for a, b in zip(pred, y))
        npos = sum(y); nneg = len(y) - npos
        tpr = tp / npos if npos else float("nan"); tnr = tn / nneg if nneg else float("nan")
        out.append({"group": g, "n": len(rs), "true_rate": npos / len(rs), "yes_rate": sum(pred) / len(rs),
                    "accuracy": (tp + tn) / len(rs), "balanced_acc": (tpr + tnr) / 2, "auc": auc(p, y)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="eval folder of a vlm run (decisions.jsonl with image paths)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--decisions", type=int, default=120, help="number of decisions sampled (0 = all)")
    ap.add_argument("--modes", default="img,noimg")
    ap.add_argument("--fields", default="hidden,clear_path")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    recs = []
    for f in sorted(Path(args.run).rglob("decisions.jsonl")):
        recs += [json.loads(line) for line in f.open(encoding="utf-8") if line.strip()]
    recs = [r for r in recs if r.get("images") and all(Path(p).exists() for p in r["images"]) and r.get("candidates")]
    if not recs:
        sys.exit(f"no decisions with existing images under {args.run}")
    random.Random(args.seed).shuffle(recs)
    if args.decisions:
        recs = recs[:args.decisions]
    modes = args.modes.split(","); fields = args.fields.split(",")
    total = sum(len(r["candidates"]) for r in recs) * len(modes) * len(fields)
    print(f"{len(recs)} decisions, {total} questions ({modes}, {fields})", flush=True)

    import torch
    from planner_server.backends import TransformersBackend
    be = TransformersBackend(args.model)
    tok = be.processor.tokenizer
    yes_id = tok.encode("예", add_special_tokens=False)[0]
    no_id = tok.encode("아니오", add_special_tokens=False)[0]
    if yes_id == no_id:
        sys.exit("'예' and '아니오' start with the same token; this tokenizer needs another answer format")
    print(f"answer tokens: 예={yes_id} 아니오={no_id}; {be.memory()}", flush=True)

    def ask(rec, question, with_images) -> float:
        content = [{"type": "image", "image": p} for p in rec["images"]] if with_images else []
        content.append({"type": "text", "text": situation(rec["instruction"]) + "\n[질문] " + question})
        messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM if with_images else SYSTEM_NOIMG}]},
                    {"role": "user", "content": content}]
        inputs = be.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  return_dict=True, return_tensors="pt").to(be.net.device)
        with torch.inference_mode():
            logits = be.net(**inputs).logits[0, -1].float()
        two = torch.softmax(logits[[yes_id, no_id]], dim=0)
        return float(two[0])

    rows = []; t0 = time.time(); done = 0
    with (out / "answers.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["episode", "decision", "candidate", "field", "mode", "truth", "p_yes", "dist", "human_alert"])
        for rec in recs:
            alert = "경계" in situation(rec["instruction"]).split("\n")[1]
            for c in rec["candidates"]:
                for field in fields:
                    for mode in modes:
                        p = ask(rec, QUESTIONS[field].format(id=c["id"]), mode == "img")
                        row = {"field": field, "mode": mode, "truth": bool(c[field]), "p_yes": p}
                        rows.append(row)
                        w.writerow([rec["episode"], rec["decision"], c["id"], field, mode, int(row["truth"]),
                                    f"{p:.4f}", c["dist"], int(alert)])
                        done += 1
            fh.flush()
            if done % 200 < len(rec["candidates"]) * len(fields) * len(modes):
                el = time.time() - t0
                print(f"  {done}/{total}  {el:.0f}s  (about {el / done * (total - done):.0f}s left)", flush=True)

    summ = summarize(rows, lambda r: f"{r['field']:<10} {r['mode']}")
    lines = [f"model {args.model}", f"run {args.run}", f"{len(recs)} decisions, {len(rows)} questions, {time.time() - t0:.0f}s", "",
             "p_yes >= 0.5 counts as yes. balanced_acc: mean of the hit rates on true and on false items (0.5 = chance).",
             "auc: chance that a true item gets a higher score than a false one (0.5 = chance, 1 = perfect).", "",
             f"{'question / input':<18} {'n':>5} {'true':>6} {'says yes':>9} {'acc':>6} {'bal.acc':>8} {'auc':>6}"]
    for s in summ:
        lines.append(f"{s['group']:<18} {s['n']:>5} {s['true_rate']:>6.2f} {s['yes_rate']:>9.2f} {s['accuracy']:>6.2f} "
                     f"{s['balanced_acc']:>8.2f} {s['auc']:>6.2f}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
