import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grounded_rag.agent import answer_query
from grounded_rag.store import build_store

HERE = Path(__file__).resolve().parent


def score_case(case, response):
    checks = {}
    expected_status = case["expected_status"]
    if expected_status == "insufficient_context":
        checks["status"] = response.status in ("insufficient_context", "needs_human_review")
    else:
        checks["status"] = response.status == expected_status
    cited_docs = {c.doc_id for c in response.citations}
    if case["expected_docs"]:
        checks["citation"] = bool(cited_docs & set(case["expected_docs"]))
    if case["expected_keywords"]:
        answer = response.answer.lower()
        checks["keywords"] = all(k.lower() in answer for k in case["expected_keywords"])
    if case.get("expected_tool"):
        checks["tool"] = any(t.name == case["expected_tool"] for t in response.tool_calls)
    if expected_status == "insufficient_context":
        checks["no_confident_answer"] = not (response.status == "answered" and response.confidence >= 0.6)
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--only", help="Run only the case with this id")
    args = parser.parse_args()

    cases = json.loads((HERE / "eval_set.json").read_text())
    if args.only:
        cases = [c for c in cases if c["id"] == args.only]
    store = build_store()
    results = []
    started = time.time()
    for case in cases:
        response = answer_query(case["question"], store, prompt_version=args.prompt_version)
        checks = score_case(case, response)
        passed = all(checks.values())
        results.append({"id": case["id"], "passed": passed, "checks": checks, "response": response.model_dump()})
        flag = "PASS" if passed else "FAIL"
        failed = ",".join(k for k, v in checks.items() if not v)
        print(f"{flag}  {case['id']:36} status={response.status:21} conf={response.confidence:.2f} "
              f"tools={len(response.tool_calls)} {response.usage.get('wall_time_ms', 0) / 1000:5.1f}s  {failed}")

    total = len(results)
    passed = sum(r["passed"] for r in results)
    tokens = sum(r["response"]["usage"].get("prompt_tokens", 0) + r["response"]["usage"].get("completion_tokens", 0) for r in results)
    summary = {
        "prompt_version": args.prompt_version,
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / total, 2) if total else 0,
        "total_tokens": tokens,
        "wall_time_s": round(time.time() - started, 1),
    }
    print(json.dumps(summary))
    out = HERE / f"results_{args.prompt_version}.json"
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
