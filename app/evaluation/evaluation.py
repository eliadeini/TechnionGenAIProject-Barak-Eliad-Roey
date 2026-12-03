"""Evaluation of the whole system against the human recruiters in sms_conversations.json.

Every time a recruiter answered a candidate is a decision point with a human label (continue / schedule / end).
The system answers the same message after the same history, and we compare the actions:
accuracy and a confusion matrix (as in the ML course), next to a majority-label benchmark.
Run:  python -m app.evaluation.evaluation          (needs OPENAI_API_KEY and the local Exit model)
"""
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix

from app.consts import CONVERSATIONS_FILE, DATA_DIR, PROCESSED_DIR

ACTIONS = ["continue", "schedule", "end"]
EVAL_DB = DATA_DIR / "tech_eval.db"


def load_conversations():
    with open(CONVERSATIONS_FILE, encoding="utf-8") as f:
        return json.load(f)


def decision_points(conversation):
    """Every moment the recruiter answered a candidate: the history so far and the human label."""
    points = []
    turns = conversation["turns"]
    for i, turn in enumerate(turns):
        if turn["speaker"] == "recruiter" and i > 0:
            points.append({
                "conversation_id": conversation["conversation_id"],
                "turn_id": turn["turn_id"],
                "now": turns[i - 1]["timestamp_utc"],
                "history": turns[:i],
                "last_message": turns[i - 1]["text"],
                "label": turn["label"],
                "recruiter_text": turn["text"],
            })
    return points


def load_points():
    """All the decision points, marked as train / test by conversation (the split of the fine-tuning)."""
    split = json.loads((PROCESSED_DIR / "split.json").read_text(encoding="utf-8"))
    return [{**p, "set": "train" if p["conversation_id"] in split["train"] else "test"}
            for conversation in load_conversations() for p in decision_points(conversation)]


def benchmark_label(labels):
    """The most common label in the train set."""
    return Counter(labels).most_common(1)[0][0]


def build_eval_calendar(db_file=EVAL_DB):
    """A calendar where every hour of every day is free. The human recruiters never said that a time was taken,
    so this calendar agrees with every label without being built from the labels; the evaluation measures the
    decisions, not the luck of a random calendar. The Scheduling Advisor's own 22 cases use it too."""
    from app.tools.calendar_tools import ScheduleDB

    db = ScheduleDB(db_file)
    db.create(closed_days=(), all_free=True)
    return db


def build_eval_agent(exit_advisor=None):
    """The system of app.main, with the evaluation calendar. exit_advisor: reuse a loaded local model."""
    from app.exit_advisor.exit_advisor import ExitAdvisor
    from app.info_advisor.info_advisor import InfoAdvisor
    from app.main_agent.main_agent import MainAgent
    from app.scheduling_advisor.scheduling_advisor import SchedulingAdvisor

    return MainAgent(exit_advisor or ExitAdvisor(), SchedulingAdvisor(db=build_eval_calendar()), InfoAdvisor())


def normalize_action(text):
    for action in ACTIONS:
        if action in text.lower():
            return action
    return text.strip()


def run_single_prompt(points, prompt_name, llm=None):
    """One prompt, no advisors: prompt | llm | parser. Measures what the advisors add."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    from app.base_agent.base_agent import chat_model
    from app.memory import format_history

    llm = llm or chat_model()
    system_prompt = (Path(__file__).parent / f"{prompt_name}.txt").read_text(encoding="utf-8")
    chain = ChatPromptTemplate.from_messages([("system", system_prompt), ("user", "{input}")]) | llm | StrOutputParser()
    return [normalize_action(chain.invoke({"input": format_history(p["history"]),
                                           "now": f'{datetime.fromisoformat(p["now"].rstrip("Z")):%A %Y-%m-%d %H:%M}'}))
            for p in points]


def run_system(main_agent, points, save="system_eval.json"):
    """Replays every decision point: the human history goes into the memory, the system answers the last message.
    save: the results file in data/processed (False = not saved). Nothing is booked (dry_run)."""
    results = []
    for p in points:
        session_id = f'{p["conversation_id"]}-{p["turn_id"]}'
        main_agent.load_conversation(session_id, p["history"][:-1])
        now = datetime.fromisoformat(p["now"].rstrip("Z"))
        decision = main_agent.handle_turn(session_id, p["last_message"], now, dry_run=True)
        results.append({"conversation_id": p["conversation_id"], "turn_id": p["turn_id"], "set": p["set"],
                        "last_message": p["last_message"], "label": p["label"], "prediction": decision.action.value,
                        "reply_text": decision.reply_text, "advisors": decision.consulted, "reasoning": decision.reasoning,
                        "needs_human": decision.needs_human, "booked_slot": decision.booked_slot})
    if save:
        (PROCESSED_DIR / save).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


def score(results, benchmark=None):
    """Accuracy and confusion matrix (rows = human label, columns = prediction, in the order of ACTIONS)."""
    labels = [r["label"] for r in results]
    predictions = [r["prediction"] for r in results]
    report = {"n": len(results), "accuracy": accuracy_score(labels, predictions),
              "confusion_matrix": confusion_matrix(labels, predictions, labels=ACTIONS).tolist()}
    if benchmark:
        report["benchmark_accuracy"] = accuracy_score(labels, [benchmark] * len(labels))
    return report


if __name__ == "__main__":
    points = load_points()
    benchmark = benchmark_label([p["label"] for p in points if p["set"] == "train"])
    test = [p for p in points if p["set"] == "test"]
    print(f"Replaying the {len(test)} test points: a few minutes...", flush=True)
    print(json.dumps(score(run_system(build_eval_agent(), test), benchmark), indent=1))
