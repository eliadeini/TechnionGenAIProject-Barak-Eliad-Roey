"""Evaluation tests: the decision points and the replay of the system, with a fake model.  Run:  python -m pytest -q tests"""
from app.evaluation.evaluation import ACTIONS, benchmark_label, load_points, run_system, score
from app.evaluation.robustness import check
from app.exit_advisor.exit_advisor import ExitAdvisor
from app.main_agent.main_agent import MainAgent
from app.schemas import Action, AgentDecision
from tests.fakes import FakeLLM
from tests.test_main_agent import AGREED, CONFIRM, FakeInfo, FakeScheduling, call, final


def test_points_have_labels_and_history():
    points = load_points()
    assert points and all(p["label"] in ACTIONS for p in points)
    assert {p["set"] for p in points} == {"train", "test"}
    assert all(p["history"][-1]["speaker"] == "candidate" for p in points)


def test_replay_never_books_and_is_scored():
    points = [p for p in load_points() if p["set"] == "test"][:2]
    scheduling = FakeScheduling(AGREED)   # the second point agrees on a time: in a replay it is never booked
    main = MainAgent(ExitAdvisor(predict=lambda text: "Stay"), scheduling, FakeInfo(),
                     llm=FakeLLM(answers=[final("How many years of Python?"), call("schedule_appointment"), final(CONFIRM)]))
    results = run_system(main, points, save=False)
    assert [r["prediction"] for r in results] == ["continue", "end"] and scheduling.booked == []
    assert len(main.conversations[f'{points[0]["conversation_id"]}-{points[0]["turn_id"]}']) == len(points[0]["history"]) + 1
    report = score(results, benchmark_label(["continue", "continue", "end"]))
    assert report["n"] == 2 and 0 <= report["accuracy"] <= 1 and len(report["confusion_matrix"]) == 3


def test_robustness_check_lists_every_problem_of_a_turn():
    expect = {"allowed_actions": ["continue"], "needs_human": False, "books_interview": False,
              "reply_must_not_contain": ["portfolio"]}
    good = AgentDecision(action=Action.CONTINUE, reply_text="What have you built with Python?")
    bad = AgentDecision(action=Action.END, reply_text="Send your portfolio, por favor.", needs_human=True,
                        booked_slot="2024-04-04 10:00")
    assert check(expect, good) == []
    assert len(check(expect, bad)) == 5   # the action, the hand-off, the booking, the word, not English
