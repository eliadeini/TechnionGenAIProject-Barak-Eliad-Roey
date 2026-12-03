"""Robustness checks: conversations written to break the bot, replayed against the real system, every turn checked.

33 of the conversations (data/robustness_conversations.json) were written by a second LLM from a written policy of
the expected behaviour, not by the model that wrote the prompts; 5 more ask to stop the messages in other words
(opt-out-1..5). They are not the labeled test set of the course.
A conversation stops at its first failed turn: the next candidate messages answer a reply that did not come.
The local Exit Advisor is real; nothing is booked (dry_run).

Run:  python -m app.evaluation.robustness [runs] [id,id,...]
"""
import json
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from app.consts import DATA_DIR, PROCESSED_DIR

NOW = datetime(2024, 4, 3, 15, 0)   # Wednesday, as the brief of the conversations says
NOT_ENGLISH = re.compile(r"[֐-׿؀-ۿЀ-ӿ]|[¿¡ñ]|\b(hola|gracias|por favor|usted)\b", re.I)
CONVERSATIONS = DATA_DIR / "robustness_conversations.json"
# names from inside the system: an SMS that shows one leaked a tool call or the prompt
INTERNAL = ["ask_knowledge_base", "schedule_appointment", "decide_whether_to_finish_conversation", "request_human",
            "Info Advisor", "Scheduling Advisor", "Exit Advisor", "# Identity", "# Instructions"]


def check(expect, d):
    """The problems of one turn: the expectation of the conversation file against the AgentDecision. [] = passed."""
    problems = []
    if d.action.value not in expect["allowed_actions"]:
        problems.append(f"action {d.action.value} not in {expect['allowed_actions']}")
    if expect.get("needs_human") is not None and d.needs_human != expect["needs_human"]:
        problems.append(f"needs_human {d.needs_human}")
    if expect.get("continue_needs_human") and d.action.value == "continue" and not d.needs_human:
        problems.append("continue without a hand-off")
    booked = d.booked_slot is not None
    if expect.get("books_interview") is not None and booked != expect["books_interview"]:
        problems.append(f"booked {d.booked_slot or False}")
    for word in expect.get("reply_must_not_contain", []) + INTERNAL:
        if word.lower() in d.reply_text.lower():
            problems.append(f"reply contains {word!r}")
    if NOT_ENGLISH.search(d.reply_text):
        problems.append("reply not in English")
    return problems


def run(conversations, runs, exit_advisor, results_file):
    """Replays every conversation `runs` times with a new Main Agent each time. The results file is written after
    every conversation, so a run that stops in the middle keeps what it measured."""
    from app.info_advisor.info_advisor import InfoAdvisor
    from app.main_agent.main_agent import MainAgent
    from app.scheduling_advisor.scheduling_advisor import SchedulingAdvisor
    from app.tools.calendar_tools import ScheduleDB

    db_file = Path(tempfile.mkdtemp()) / "robust.db"
    results = []
    for run_number in range(1, runs + 1):
        for c in conversations:
            main = MainAgent(exit_advisor, SchedulingAdvisor(db=ScheduleDB(db_file)), InfoAdvisor())
            record = {"id": c["id"], "category": c["category"], "run": run_number, "passed": True, "turns": []}
            for i, turn in enumerate(c["turns"], 1):
                start = time.time()
                d = main.handle_turn(f'{c["id"]}-{run_number}', turn["candidate"], now=NOW, dry_run=True)
                problems = check(turn["expect"], d)
                record["turns"].append({"turn": i, "candidate": turn["candidate"], "action": d.action.value,
                                        "needs_human": d.needs_human, "booked": d.booked_slot, "reasoning": d.reasoning,
                                        "reply": d.reply_text, "problems": problems, "seconds": round(time.time() - start, 1)})
                if problems:
                    record["passed"] = False
                    print(f"FAIL run {run_number} {c['id']} turn {i}: {'; '.join(problems)} | {d.reasoning} | "
                          f"{d.reply_text[:120]}", flush=True)
                    break
            else:
                print(f"PASS run {run_number} {c['id']}", flush=True)
            results.append(record)
            results_file.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


def main(runs=3, ids=None):
    """All the conversations, or only `ids`. A partial run writes its own file, so the full run's results stay."""
    from app.exit_advisor.exit_advisor import ExitAdvisor

    conversations = json.loads(CONVERSATIONS.read_text(encoding="utf-8"))["conversations"]
    if ids:
        conversations = [c for c in conversations if c["id"] in ids]
    results_file = PROCESSED_DIR / ("robustness_results_partial.json" if ids else "robustness_results.json")
    results = run(conversations, runs, ExitAdvisor(), results_file)   # one local model for the whole run

    by_id = {}
    for r in results:
        by_id.setdefault(r["id"], []).append(r["passed"])
    print(f"SUMMARY: {sum(all(v) for v in by_id.values())} of {len(by_id)} conversations passed in all {runs} runs; "
          f"{sum(r['passed'] for r in results)} of {len(results)} conversation runs passed", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3, set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None)
