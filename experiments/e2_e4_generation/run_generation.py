"""E2 / E4: end-to-end generation and single-factor ablations.

Runs M1, M2, M3, M4 (E2) and the 2x2 ablations B / C plus G_OFF / NO_DIV (E4)
on the 272 test questions. Every run is resumable: a question-method pair
already present in the output file is skipped.

M1+ (whole-pool single pass) was run in the original E2 batch but its
per-question records were not retained in the released prediction file; the
M1+ row of Table 3 is therefore a reference value (see README section 5).

Backends
--------
zhipu   hosted chat API (default generation glm-4-flash, judge glm-4.5-flash);
        requires RAG_API_KEY.
ollama  local server at OLLAMA_BASE_URL (default http://127.0.0.1:11434).

Outputs (results/e2 or --out): per_question_<tag>.jsonl, summary_<tag>.jsonl,
run_meta_<tag>.json
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))

import common  # noqa: E402
import config  # noqa: E402
import exp_common  # noqa: E402
import llm  # noqa: E402
import pipeline  # noqa: E402

MODEL = config.GEN_MODEL
JUDGE = config.JUDGE_MODEL
BACKEND = "ollama"  # default when imported by the X-series runners
OUT = os.path.join(common.RESULTS, "e2")
CACHE = os.path.join(common.CACHE, "gen")
os.makedirs(CACHE, exist_ok=True)

_LAST = [0.0]

# Judging protocol (kept in the original working language of the annotation
# team; an English translation is in docs/JUDGING_PROTOCOL.md).
_JUDGE_PROMPT = (
    "你是严格的评审。给定【金标主张】【必须保留的限定词】【金额】与【模型回答】，判断回答是否正确。"
    "正确=主体、期间、方向、金额与金标一致，且未添加金标之外的断言；缺失关键要素、换算错币种、"
    "主体错位、把预计写成已完成，都算错误。只输出 JSON：{\"correct\": true/false, \"reason\": \"不超过20字\"}")


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------
def _post(base, path, body, timeout=600):
    req = urllib.request.Request(base.rstrip("/") + path,
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _cache_path(model, messages, kw):
    key = hashlib.sha256(json.dumps({"m": model, "msg": messages, "kw": kw},
                                    ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return os.path.join(CACHE, key + ".json")


def ollama_chat(model, messages, max_tokens=2048, temperature=0.1, use_cache=True, meta=None):
    kw = {"max_tokens": max_tokens, "temperature": temperature}
    cp = _cache_path(model, messages, kw)
    if use_cache and os.path.exists(cp):
        return json.load(open(cp, encoding="utf-8"))["text"]
    tail = max(0.3 - (time.time() - _LAST[0]), 0)
    if tail:
        time.sleep(tail)
    _LAST[0] = time.time()
    for attempt in range(4):
        try:
            r = _post(config.OLLAMA_URL, "/api/chat",
                      {"model": model, "messages": messages, "stream": False,
                       "think": False,
                       "options": {"temperature": temperature,
                                   "num_predict": max_tokens, "seed": 101}})
            text = (r.get("message") or {}).get("content") or ""
            json.dump({"text": text}, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
            return text
        except Exception as e:
            if attempt == 3:
                raise RuntimeError("ollama request failed: %s" % e)
            time.sleep(3 * (attempt + 1))
    return ""


def install_backend(model, backend=None, judge=None):
    """Wire the chosen backend into ``llm`` and this module."""
    global MODEL, JUDGE, BACKEND
    MODEL = model
    if judge:
        JUDGE = judge
    if backend:
        BACKEND = backend
    if BACKEND == "ollama":
        llm.chat = ollama_chat
        llm.gen_model = lambda: MODEL
        llm.judge_model = lambda: JUDGE
    else:
        llm.gen_model = lambda: MODEL
        llm.judge_model = lambda: JUDGE


# --------------------------------------------------------------------------
# Judging
# --------------------------------------------------------------------------
def _norm(s):
    return re.sub(r"[\s，,。；;：:（）()【】\[\]“”\"'、]", "", str(s or ""))


def _amount_hit(amount, answer):
    a = _norm(amount)
    if a and a in _norm(answer):
        return True
    nums = re.findall(r"\d+(?:\.\d+)?", str(amount))
    if not nums:
        return False
    return all(n in _norm(answer) for n in nums)


def rule_gate(gold, answer):
    hits = [q for q in (gold.get("required_qualifiers") or []) if q and _norm(q) in _norm(answer)]
    miss = [q for q in (gold.get("required_qualifiers") or []) if q and _norm(q) not in _norm(answer)]
    amt_ok = all(_amount_hit(a, answer) for a in (gold.get("amounts") or []))
    return amt_ok, miss, hits


def llm_judge(gold, question, answer):
    body = [{"role": "system", "content": _JUDGE_PROMPT},
            {"role": "user", "content": "【金标主张】%s\n【限定词】%s\n【金额】%s\n【问题】%s\n【模型回答】%s"
             % (gold.get("claim", ""), "、".join(gold.get("required_qualifiers") or []) or "无",
                "、".join(gold.get("amounts") or []) or "无", question, (answer or "")[:1500])}]
    try:
        j = llm.extract_json(llm.chat(JUDGE, body, max_tokens=200, temperature=0.0))
        if isinstance(j, list):
            j = j[0] if j else {}
        return bool(j.get("correct")), str(j.get("reason", ""))[:40]
    except Exception:
        return None, "judge-failed"


def judge(gold, question, row):
    ans = row.get("answer") or ""
    if gold.get("answerability") == "insufficient":
        ins = row.get("insufficient") or ("证据不足" in ans)
        return (1 if ins else 0), ("declared insufficient" if ins else "missed abstention")
    if row.get("insufficient") or not (row.get("findings") or []):
        return 0, "abstained"
    amt_ok, miss, _ = rule_gate(gold, ans)
    if not amt_ok:
        return 0, "amount-miss"
    ok, why = llm_judge(gold, question, ans)
    if ok is None:
        return 0, "judge-failed"
    return (1 if ok else 0), why


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="E2/E4 end-to-end generation")
    ap.add_argument("--backend", choices=["zhipu", "ollama"], default="zhipu")
    ap.add_argument("--model", default=config.GEN_MODEL)
    ap.add_argument("--judge", default=config.JUDGE_MODEL)
    ap.add_argument("--methods", nargs="+",
                    default=["M1", "M2", "M3", "M4"])
    ap.add_argument("--limit", type=int, default=0, help="cap questions per method (0 = all)")
    ap.add_argument("--companies", nargs="*", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    install_backend(args.model, backend=args.backend, judge=args.judge)
    os.makedirs(args.out, exist_ok=True)

    D = exp_common.load_all()
    by_id, gold_by_q = D["by_id"], D["gold_by_q"]
    qs = [q for q in D["d03"] if q.get("split") == "test"]
    if args.companies:
        qs = [q for q in qs if q["company_id"] in args.companies]
    if args.limit:
        qs = qs[:args.limit]
    tag = args.tag or args.model.replace(":", "_").replace("/", "_")
    pq_path = os.path.join(args.out, "per_question_%s.jsonl" % tag)
    done = set()
    if os.path.exists(pq_path):
        for line in open(pq_path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done.add((r["question_id"], r["method"]))
    common.log("questions=%d methods=%s existing=%d" % (len(qs), args.methods, len(done)))

    by_company = defaultdict(list)
    for q in qs:
        by_company[q["company_id"]].append(q)

    with open(pq_path, "a", encoding="utf-8") as f:
        for cid, qlist in by_company.items():
            init = exp_common.build_retrievers(cid, D["d02"], D["pools"], D["meta_by_doc"], index="initial")
            supp = exp_common.build_retrievers(cid, D["d02"], D["pools"], D["meta_by_doc"], index="supplement")
            common.log("company %s: %d questions" % (cid, len(qlist)))
            for q in qlist:
                gold = gold_by_q.get(q["question_id"], {})
                for m in args.methods:
                    if (q["question_id"], m) in done:
                        continue
                    t0 = time.time()
                    try:
                        row = pipeline.run_question(q["question"], init, by_id,
                                                    supplement_pool=supp["fused"], method=m,
                                                    temperature=0.1)
                    except Exception as e:
                        row = {"question": q["question"], "method": m, "answer": "",
                               "findings": [], "rejected": [], "insufficient": True,
                               "trace": {"error": "%s: %s" % (type(e).__name__, str(e)[:120])}}
                    acc, why = judge(gold, q["question"], row)
                    rec = {"question_id": q["question_id"], "company_id": cid, "method": m,
                           "answerability": gold.get("answerability") or q.get("answerability"),
                           "task_type": q.get("task_type"),
                           "answer": row.get("answer", ""), "insufficient": row.get("insufficient"),
                           "n_findings": len(row.get("findings") or []),
                           "n_rejected": len(row.get("rejected") or []),
                           "reject_reasons": [r.get("reject_reason") for r in (row.get("rejected") or [])][:5],
                           "cited_pids": sorted({p for fd in (row.get("findings") or [])
                                                 for e in (fd.get("evidence") or [])
                                                 for p in [row.get("idx2pid", {}).get(str(e))] if p}),
                           "calls": (row.get("trace") or {}).get("calls", 1),
                           "rounds": (row.get("trace") or {}).get("rounds", []),
                           "stop_reason": (row.get("trace") or {}).get("stop_reason", ""),
                           "fallback": (row.get("trace") or {}).get("fallback", ""),
                           "error": (row.get("trace") or {}).get("error", ""),
                           "eacc": acc, "judge_reason": why,
                           "latency_s": round(time.time() - t0, 1), "model": args.model}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    common.log("  %s %s EAcc=%d (%s) %.1fs"
                               % (q["question_id"], m, acc, why, time.time() - t0))

    rows = [json.loads(l) for l in open(pq_path, encoding="utf-8") if l.strip()]
    agg = defaultdict(lambda: [0, 0, 0, 0.0])
    for r in rows:
        key = (r["method"], r["answerability"])
        a = agg[key]
        a[0] += r["eacc"]; a[1] += 1; a[2] += r.get("calls", 0); a[3] += r.get("latency_s", 0)
    summ = []
    for (m, layer), (ok, n, calls, lat) in sorted(agg.items()):
        summ.append({"method": m, "layer": layer, "n": n, "eacc": round(ok / max(1, n), 4),
                     "mean_calls": round(calls / max(1, n), 2), "mean_latency_s": round(lat / max(1, n), 1)})
    for m in args.methods:
        tot = [s for s in summ if s["method"] == m]
        n = sum(s["n"] for s in tot)
        if n:
            summ.append({"method": m, "layer": "ALL", "n": n,
                         "eacc": round(sum(s["eacc"] * s["n"] for s in tot) / n, 4),
                         "mean_calls": round(sum(s["mean_calls"] * s["n"] for s in tot) / n, 2),
                         "mean_latency_s": round(sum(s["mean_latency_s"] * s["n"] for s in tot) / n, 1)})
    with open(os.path.join(args.out, "summary_%s.jsonl" % tag), "w", encoding="utf-8") as g:
        for s in summ:
            g.write(json.dumps(s, ensure_ascii=False) + "\n")
    meta = {"model": args.model, "judge": args.judge, "backend": args.backend,
            "methods": args.methods, "n_questions": len(qs),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(os.path.join(args.out, "run_meta_%s.json" % tag), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    for s in summ:
        print(s)


if __name__ == "__main__":
    main()
