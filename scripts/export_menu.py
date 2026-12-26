"""Export a self-contained report, only after replaying the controlled suite."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import benchmark_menu as benchmark


def payload(directory):
    report, traces = benchmark.verify(directory)
    if set(traces) != {"rule", *benchmark.ARMS}:
        raise ValueError("The viewer requires all six paired confirmation arms")
    config = benchmark.parse((directory / "manifest.json").read_text())["protocol"]
    calls = {}
    for line in (directory / "calls.jsonl").read_text(encoding="utf-8").splitlines():
        item = benchmark.parse(line)
        calls[item["key"]] = item["record"]
    # The compact score reports intentionally omit proof details. Re-materialize
    # them for inspection and require the same per-step digest before exporting.
    tape = benchmark.Tape(config, calls=calls)
    cases = benchmark.build_cases()
    contexts, data, answers = [], {}, {}
    for arm, rows in traces.items():
        options = {} if arm == "rule" else {
            "policy": tape.policy(arm), "policy_identity": benchmark.ref.digest([config, arm])}
        replay = benchmark.ref.run_view(cases, config["session"], "reference", **options)
        if benchmark.ref.digest(benchmark.session_rows(replay)) != report["arms"][arm]["trace_sha256"]:
            raise ValueError("Inspection trace differs from the verified report")
        data[arm] = []
        for row, record in zip(rows, replay["records"]):
            result = record["result"]
            if arm == "rule":
                contexts.append({"query": ", ".join(result["query"]["requirements"]),
                                 "as_of": result["query"]["as_of"],
                                 "published": record["event"]["publication_ready"],
                                 "python": result["steps"][0]["state"]["python"],
                                 "revision": result["snapshot_revision"]})
            steps = []
            for step, original in zip(row["steps"], result["steps"]):
                receipt = original["receipt"]
                source = receipt.get("origin_receipt", receipt)
                observation = original["state"]["observation"] or {}
                # Final text only. Token IDs and stop/error details stay in the
                # original evidence, along with the unabridged raw generations.
                raw = source["raw"].rpartition("</think>")[-1].strip() if "raw" in source else None
                fields = ("observation", "expired", "hidden", "decision", "expected", "accepted",
                          "cache_hit", "logits")
                steps.append({**{k: step[k] for k in fields}, "raw": raw,
                              "computed": observation.get("computed_at"),
                              "validated": observation.get("validated_at"),
                              "handle": observation.get("selection", {}).get("answer_ref")})
            answer = None
            if result["answer"] and result["answer"]["action"] == "answer":
                answer = row["answer_sha256"]
                answers[answer] = result["answer"]["arguments"]
            fields = ("case", "event", "passed", "expected", "citations")
            data[arm].append({**{k: row[k] for k in fields}, "steps": steps, "answer": answer})
    return {"scores": report["arms"], "rows": data, "contexts": contexts, "answers": answers,
            "names": benchmark.NAMES, "evidence": benchmark.model.file_hash(directory / "checksums.json")}


def render(data):
    template = Path(__file__).with_name("menu_report.html").read_text(encoding="utf-8")
    embedded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # This is a JSON data block, never executable code. A model can still emit
    # a closing HTML tag, so escape HTML-sensitive characters before embedding.
    encoded = embedded.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    return template.replace("__MENU_DATA__", encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    html = render(payload(args.directory))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(html)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
