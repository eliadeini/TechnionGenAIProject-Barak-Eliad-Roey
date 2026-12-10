"""Tests of the three Advisors, the calendar search, the RAG, the Exit model's training files and eval, main.py and
the Streamlit UI. No API key, no internet, no SQL Server.
Run:  python -m pytest -q"""
import json
import re
import sys
import threading
import time
import tomllib
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import streamlit as st
from sqlalchemy import text as sql
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit.runtime.scriptrunner_utils.script_requests import RerunData
from streamlit.testing.v1 import AppTest

from app import main, schemas
from app.base_agent import base_agent as base_agent_module
from app.advisors_common import BaseAgent
from app.embedding import embedding
from app.exit_advisor import exit_advisor as exit_module
from app.exit_advisor.exit_advisor import INSTRUCTIONS, ExitAdvisor, normalize, predict
from app.fine_tuning import fine_tune
from app.info_advisor.info_advisor import InfoAdvisor, InfoAdvisorResult, retrieve
from app.jobs import JOBS, Job, fill
from app.main import ConversationStore
from app.main_agent.main_agent import MainAgent
from app.scheduling_advisor.scheduling_advisor import (NAMES_AN_HOUR, ScheduleDB, SchedulingAdvisor,
                                                       SchedulingAdvisorResult, list_dates, slots_text)


class FakeLLM(BaseChatModel):
    """Plays a fixed list of answers (a text or a tool call each) instead of calling OpenAI, and keeps what it saw."""
    answers: list
    seen: list = []

    @property
    def _llm_type(self):
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.answers.pop(0))])


def fake_llm(*answers):
    return FakeLLM(answers=list(answers))


def call(name, **args):
    """An answer of the model that calls the tool `name`."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])


# ---------- the calendar (SQL) ----------
NOW = datetime(2024, 4, 3, 15, 12)   # Wednesday
NOW_TEXT = "2024-04-03 15:12"
# A job of the tests only: the app has one job, the course's Python Developer (app/jobs.py). The prompts, the search and
# the calendar follow the conversation's job, and this one checks it
APPSEC = Job(code="AppSec Eng", title="Application Security Engineer", skill="application security",
             stack="Python, Semgrep, OWASP ZAP, Git")


@pytest.fixture
def db(tmp_path):
    db = ScheduleDB(tmp_path / "tech.db")   # the calendar is created in the first run
    yield db
    db.engine.dispose()


@pytest.fixture
def calendar():
    db = ScheduleDB(frame=ScheduleDB.slots("2024-01-01", "2024-12-31").assign(available=1))   # every slot is free
    yield db
    db.engine.dispose()


def search(db, *args, **kwargs):
    return db.get_next_three_dates(NOW_TEXT, *args, **kwargs)["slot"].tolist()


def test_calendar_has_no_monday_and_saturday(db):
    dates = pd.read_sql("SELECT DISTINCT date FROM Schedule", con=db.engine)["date"]
    assert set(pd.to_datetime(dates).dt.day_name()) == {"Sunday", "Tuesday", "Wednesday", "Thursday", "Friday"}


def test_three_slots_never_in_the_past(db):
    slots = search(db, days=["2024-04-01"], hours=["09:00"])   # the wish is in the past
    assert len(slots) == 3 and all(s > NOW_TEXT for s in slots)


def test_wish_can_be_one_value_or_a_range(db):
    slots = search(db, days=["2024-04-07", "2024-04-13"], hours=["12:00", "17:00"])   # next week, afternoon
    assert all("2024-04-07" <= s[:10] <= "2024-04-13" and s[11:] >= "12:00" for s in slots)


def test_range_of_hours_is_a_limit(db):
    slots = search(db, days=["2024-04-12"], hours=["12:00", "17:00"])   # Friday afternoon has only two free slots
    assert len(slots) == 3 and all(s[11:] >= "12:00" for s in slots)


def test_every_free_slot_is_the_nearest_to_itself(db):
    free = pd.read_sql("SELECT date, time FROM Schedule WHERE position = 'Python Dev' AND available = 1 "
                       "AND date > '2024-04-03'", con=db.engine)
    for date, time in free.sample(100, random_state=42).to_numpy():
        assert search(db, [date], [time])[0] == f"{date} {time}"


def test_nearest_day_comes_first_and_then_the_nearest_hour(db):
    # there are no Mondays: the day before is as near as the day after (bug 15: a full day gets earlier days too)
    slots = search(db, ["2024-04-08"], ["15:00"])
    assert {s[:10] for s in slots} == {"2024-04-07", "2024-04-09"} and slots[0][11:] == "15:00"


def test_a_range_of_days_is_a_limit_on_its_first_day(calendar):
    # "I am away until Thursday" is [Thursday, ...]: never a day before it, even if it is nearer
    assert all(s[:10] >= "2024-04-11" for s in search(calendar, ["2024-04-11", "2024-05-07"], ["09:00", "17:00"]))


def test_only_slots_near_the_conversation(db):
    # a conversation of 16/12/2016 was offered "Tuesday, January 2" of 2024 (bug report, conversation 2)
    assert db.get_next_three_dates("2016-12-16 23:49", ["2016-12-17", "2017-01-19"], ["09:00", "17:00"]).empty
    advisor = SchedulingAdvisor(fake_llm(), db)
    assert advisor.find_slots(datetime(2016, 12, 16, 23, 49)).status == "no free slots"
    assert advisor.find_slots(datetime(2016, 12, 16, 23, 49), ["2017-01-02"], ["17:00"]).status == "no free slots"
    # no wish: up to the last line of <dates>, never later
    assert all(s[:10] <= "2024-05-07" for s in search(db, ["2024-04-04", "2024-05-07"], ["17:00"]))
    assert list_dates(NOW).split("\n")[-1].startswith("Tuesday 2024-05-07")


def test_latest_hour_comes_from_the_calendar(db):
    # "as late as possible": the latest free hours of the day, not 5 PM because the calendar ends at 5 (conversation 2)
    free = pd.read_sql("SELECT time FROM Schedule WHERE position = 'Python Dev' AND available = 1 "
                       "AND date = '2024-04-04' ORDER BY time DESC", con=db.engine)["time"].tolist()
    assert search(db, ["2024-04-04"], ["09:00", "17:00"], latest=True) == [f"2024-04-04 {t}" for t in free[:3]]


def test_free_days_are_the_days_with_a_free_slot(db):
    free = pd.read_sql("SELECT DISTINCT date FROM Schedule WHERE position = 'Python Dev' AND available = 1 "
                       "AND date BETWEEN '2024-04-04' AND '2024-05-07' ORDER BY date", con=db.engine)["date"].tolist()
    assert db.free_days(NOW_TEXT, ["2024-04-04", "2024-05-07"]) == free
    assert "2024-04-05" not in db.free_days(NOW_TEXT, ["2024-04-04", "2024-05-07"], refused=["2024-04-05"])
    # through the tool: "which days are free?" (conversation 5 got "I have no verified information")
    llm = fake_llm(call("sched", reason="Asks which days are free", agreed=False, free_days=True))
    conversation = [{"speaker": "candidate", "text": "Which days are free?", "timestamp_utc": "2024-04-03T15:12:00Z"}]
    result = SchedulingAdvisor(llm, db).propose_slots(conversation)
    assert result.free_days[0] == "Thursday, April 4" and len(result.free_days) == len(free) and result.proposed_slots


def test_refused_day_and_refused_hour(db):
    first = search(db, ["2024-04-04"], ["09:00"])[0]
    assert first not in search(db, ["2024-04-04"], ["09:00"], refused=[first])
    assert not any(s.startswith("2024-04-04") for s in search(db, ["2024-04-04"], ["09:00"], refused=["2024-04-04"]))


def test_nothing_is_found_after_the_end_of_the_calendar(db):
    assert search(db, ["2025-06-01"], ["10:00"]) == []
    assert search(db, ["next Friday"], ["morning"]) == []   # not a date and not an hour


# ---------- Scheduling Advisor ----------

def advise(db, answer, booked=None, talked_about_the_job=True):
    llm = fake_llm(answer)
    conversation = [{"speaker": "candidate", "text": "Friday at 10?", "timestamp_utc": "2024-04-03T15:12:00Z"}]
    advice = SchedulingAdvisor(llm, db).propose_slots(conversation, booked, talked_about_the_job)
    assert len(llm.seen) == 1   # one call to the model is enough
    return advice, llm


@pytest.mark.parametrize("question", [False, True])   # True: "the first one works, what's the office address?"
def test_agreed_time_is_validated_by_sql(db, question):
    free = search(db, ["2024-04-05"], ["10:00"])[0]
    advice, _ = advise(db, call("sched", reason="", agreed=True, days=[free[:10]], hours=[free[11:]], question=question))
    assert advice.status == "agreed" and advice.proposed_slots == [free] and advice.question == question


@pytest.mark.parametrize("args, status", [
    ({"agreed": False, "days": ["2024-04-12"]}, "offer"),
    ({"agreed": False, "days": ["2024-04-08"]}, "not available"),                     # there are no Mondays
    ({"agreed": True, "days": ["2024-04-04"], "hours": ["11:00"]}, "not available"),  # an agreed time that is taken
    ({"agreed": False}, "offer"),                                                     # no wish: from tomorrow
])
def test_status_of_the_wish(db, args, status):
    advice, _ = advise(db, call("sched", reason="", **args))
    assert advice.status == status and len(advice.proposed_slots) == 3 and not advice.question
    assert all(s >= "2024-04-04" for s in advice.proposed_slots)


def test_day_without_an_hour_is_never_agreed(db):
    # a mistake of the model: agreed=True, but nobody said an hour
    advice, _ = advise(db, call("sched", reason="", agreed=True, days=["2024-04-04"], refused=["2024-04-04 09:00"]))
    assert advice.status == "offer" and len(advice.proposed_slots) == 3 and "2024-04-04 09:00" not in advice.proposed_slots


def test_order_of_days_and_hours_does_not_matter(db):
    # "Tuesday or Thursday, at noon or at 9" on a Wednesday: the Thursday is first
    advice, _ = advise(db, call("sched", reason="", agreed=False, days=["2024-04-09", "2024-04-04"], hours=["12:00", "9:00"]))
    assert advice.status == "offer" and advice.proposed_slots[0] == "2024-04-04 09:00"


def test_hours_without_the_zero(db):
    advice, _ = advise(db, call("sched", reason="", agreed=True, days=["2024-04-04"], hours=["9:00"]))
    assert advice.status == "agreed" and advice.proposed_slots == ["2024-04-04 09:00"]
    advice, _ = advise(db, call("sched", reason="", agreed=False, days=["2024-04-04"], hours=["09:00"], refused=["2024-04-04 9:00"]))
    assert "2024-04-04 09:00" not in advice.proposed_slots


def test_thanks_after_the_booking(db):
    # the slot is not free any more, but it belongs to this candidate
    slot = search(db, ["2024-04-04"], ["09:00"])[0]
    with db.engine.begin() as connection:   # booked by this candidate
        connection.execute(sql("UPDATE Schedule SET available = 0 WHERE date || ' ' || time = :slot"), {"slot": slot})
    thanks = call("sched", reason="", agreed=True, days=[slot[:10]], hours=[slot[11:]])
    advice, _ = advise(db, thanks, booked=slot)
    assert advice.status == "agreed" and advice.proposed_slots == [slot]
    advice, _ = advise(db, thanks)   # another candidate
    assert advice.status == "not available" and slot not in advice.proposed_slots


def test_half_an_hour_is_not_a_slot(db):
    advice, _ = advise(db, call("sched", reason="", agreed=True, days=["2024-04-04"], hours=["09:30"]))
    assert advice.status == "not available" and advice.proposed_slots[0] == "2024-04-04 09:00"


def test_wrong_argument_does_not_stop_the_program(db):
    advice, _ = advise(db, call("sched", reason="", agreed="maybe", days="Friday"))
    assert advice == SchedulingAdvisorResult() and advice.decision == "No answer"


def test_time_that_was_turned_down_can_be_chosen_later(db):
    free = search(db, ["2024-04-05"], ["10:00"])[0]
    advice, _ = advise(db, call("sched", reason="", agreed=True, days=[free[:10]], hours=[free[11:]], refused=[free]))
    assert advice.status == "agreed"


def test_agreed_with_a_range_of_days_keeps_the_refused_days(db):
    # a mistake of the model: agreed=True with a range of days, which is not one time
    wrong = call("sched", reason="", agreed=True, days=["2024-04-04", "2024-04-06"], refused=["2024-04-04"])
    advice, _ = advise(db, wrong)
    assert advice.status == "offer" and not any(s.startswith("2024-04-04") for s in advice.proposed_slots)


def test_dont_sched(db):
    advice, _ = advise(db, call("dont_sched", reason="open question"))
    assert advice == SchedulingAdvisorResult(decision="Don't Sched", status="open question")


def test_first_message_gets_times_only_with_python_work(db):
    """ask() asks about Python work before the long prompt: on "no" to a first SMS the model is asked once, and no slot
    is searched"""
    store = ConversationStore()
    store.add("s", "candidate", "let's have an interview tomorrow at 9", datetime(2024, 4, 3, 15, 12))
    llm = fake_llm(AIMessage(content="no"))
    advisor = SchedulingAdvisor(llm, db, memory=store)
    advisor.ask("let's have an interview tomorrow at 9", session_id="s")
    result = advisor.get_last_result("s")
    assert result.status == "too early" and not result.proposed_slots and len(llm.seen) == 1
    assert "never say that a time is taken" in result.reason   # the Main Agent asks about experience instead
    assert "Never ask what they built" in result.reason   # the user's rule: experience is enough, the interview does the rest
    assert "Candidate: let's have an interview tomorrow at 9" in llm.seen[0][0].content   # EXPERIENCE_QUESTION
    assert SchedulingAdvisor(fake_llm(AIMessage(content="Yes.")), db).experience_answer(store.turns("s")) == "yes"
    assert SchedulingAdvisor(fake_llm(AIMessage(content="maybe")), db).experience_answer(store.turns("s")) == "no"


CURSE_THEN_A_TIME = [   # conversation 6 of the bug report, on April 3
    {"speaker": "candidate", "text": "fuk u", "timestamp_utc": "2024-04-03T15:10:00Z"},
    {"speaker": "recruiter", "text": "I'm here to help if you have any questions about the job or would like to "
                                     "schedule an interview.", "timestamp_utc": "2024-04-03T15:11:00Z"},
    {"speaker": "candidate", "text": "yes let's schedule tomorrow at 12", "timestamp_utc": "2024-04-03T15:12:00Z"}]
NOON = call("sched", reason="Tomorrow at noon", agreed=True, days=["2024-04-04"], hours=["12:00"])


def test_no_times_before_talking_about_the_job(db):
    # rule 2 of the long prompt says sched to "let's schedule tomorrow at 12", but nobody said a word about Python
    llm = fake_llm(AIMessage(content="no"), NOON)
    result = SchedulingAdvisor(llm, db).advise("s", CURSE_THEN_A_TIME)
    assert result.status == "too early" and not result.proposed_slots and not result.confirmed
    assert "never say that a time is taken" in result.reason
    assert "Candidate: fuk u" in llm.seen[0][0].content   # EXPERIENCE_QUESTION reads the whole conversation


def test_the_question_about_experience_is_not_sent_twice(db):
    # a report of 10.12: "Have you worked with Python?", "barely", and the same question again, word for word
    asked = [{"speaker": "candidate", "text": "אני די גרוע בפייתון", "timestamp_utc": "2024-04-03T15:10:00Z"},
             {"speaker": "recruiter", "text": "עבדתם עם Python?", "timestamp_utc": "2024-04-03T15:11:00Z"},
             {"speaker": "candidate", "text": "בקושי", "timestamp_utc": "2024-04-03T15:12:00Z"}]
    for answer in (call("dont_sched", reason="too early"), NOON):   # PROMPT's too early, or a sched before the work
        result = SchedulingAdvisor(fake_llm(AIMessage(content="no"), answer), db).advise("s", asked)
        assert result.status == "too early" and "Do not ask again whether they worked with Python" in result.reason
        assert "where have they used Python themselves" in result.reason
        # the candidate asked for times instead, and that question went out again word for word (a replay of 10.12)
        assert "never send the same SMS again" in result.reason
        assert "Never ask what they built" in result.reason and "never say that a time is taken" in result.reason
    # the first SMS: nothing was asked yet
    first = SchedulingAdvisor(fake_llm(AIMessage(content="no")), db).advise("s", asked[:1])
    assert first.status == "too early" and "Ask one short question: have they worked with Python?" in first.reason
    # "barely" in answer to the question is some work with Python: yes, as the team's "When in doubt, yes" says
    llm = fake_llm(AIMessage(content="yes"))
    SchedulingAdvisor(llm, db).experience_answer(asked)
    assert '"a little" or "barely" (an answer to the question about Python)' in llm.seen[0][0].content


def test_one_more_question_after_a_yes_is_a_different_question(db):
    # the real run: the experience question said yes to "barely", PROMPT said "too early" (it may ask once more before
    # an offer), and the Main Agent asked "Have you worked with Python?" again
    asked = [{"speaker": "candidate", "text": "אני די גרוע בפייתון", "timestamp_utc": "2024-04-03T15:10:00Z"},
             {"speaker": "recruiter", "text": "עבדתם עם Python?", "timestamp_utc": "2024-04-03T15:11:00Z"},
             {"speaker": "candidate", "text": "בקושי", "timestamp_utc": "2024-04-03T15:12:00Z"}]
    result = SchedulingAdvisor(fake_llm(AIMessage(content="yes"), call("dont_sched", reason="too early")), db).advise(
        "s", asked)
    assert result.status == "too early" and "Do not ask again whether they worked with Python" in result.reason
    # a first SMS that PROMPT finds too early: nothing was asked yet, so TOO_EARLY
    result = SchedulingAdvisor(fake_llm(AIMessage(content="yes"), call("dont_sched", reason="too early")), db).advise(
        "s", asked[:1])
    assert result.status == "too early" and "Ask one short question: have they worked with Python?" in result.reason


def test_after_talking_about_the_job_the_question_is_not_asked_again(db):
    yes = AIMessage(content="yes")   # the experience question, and the check of an agreed time (AGREEMENT_QUESTION)
    llm = fake_llm(yes, NOON, yes, NOON, yes)
    advisor = SchedulingAdvisor(llm, db)
    assert advisor.advise("s", CURSE_THEN_A_TIME).decision == "Sched"
    assert advisor.advise("s", CURSE_THEN_A_TIME).decision == "Sched"
    assert sum("Has the candidate" in str(m[0].content) for m in llm.seen) == 1   # one question only
    # a candidate who booked already described it: no question
    llm = fake_llm(NOON)
    assert SchedulingAdvisor(llm, db).advise("t", CURSE_THEN_A_TIME, booked="2024-04-04 12:00").decision == "Sched"
    assert len(llm.seen) == 1


def test_a_time_is_booked_only_if_the_candidate_agreed_to_it_without_a_condition():
    # Codex review, bugs 3 and 2: "December 32 at 14:20" booked December 5 at 09:20, and "yes, if the job is fully
    # remote" was booked before anyone answered the condition. Before a new booking, the candidate's words are checked
    db = ScheduleDB(frame=ScheduleDB.slots("2024-04-01", "2024-04-30").assign(available=1))
    for answer, status, words in (("yes", "agreed", None), ("condition", "offer", "only on a condition"),
                                  ("other", "offer", "or their date does not exist")):
        llm = fake_llm(AIMessage(content="yes"), NOON, AIMessage(content=answer))
        result = SchedulingAdvisor(llm, db).advise("s", CURSE_THEN_A_TIME)
        assert result.status == status and result.confirmed == (answer == "yes")
        assert result.proposed_slots == ["2024-04-04 12:00"]   # the time stays on offer: the Main Agent asks
        assert words is None or (words in result.reason and "Thursday, April 4 at 12 PM" in result.reason)
        check = llm.seen[2][0].content
        assert "book this interview time for the candidate: Thursday 2024-04-04 12:00" in check
        assert "Wednesday 2024-04-03 15:12" in check and "Candidate: yes let's schedule tomorrow at 12" in check
    db.engine.dispose()


def agreed_on(slot):
    """The Scheduling Advisor's result for a time the model said the candidate agreed to."""
    d = datetime.strptime(slot, "%Y-%m-%d %H:%M")
    return SchedulingAdvisorResult(decision="Sched", status="agreed", proposed_slots=[slot], confirmed=True,
                                   confirmed_date=d.date(), confirmed_time=d.time(), reply_text=slots_text([slot]))


def answering(text):
    """A conversation on Wednesday, April 3 whose last message is the candidate's `text`."""
    return [{"speaker": "recruiter", "text": "Could you meet on Thursday, April 4 at 9 AM?",
             "timestamp_utc": "2024-04-03T15:10:00Z"},
            {"speaker": "candidate", "text": text, "timestamp_utc": "2024-04-03T15:12:00Z"}]


def test_the_agreement_check_compares_the_time_that_the_model_names(db):
    # bug report of 10.12, section 4: the model's one word said "other" to "tomorrow at 9:05", a time the candidate
    # wrote. Now it names the day and hour it found in <dates>, and the code compares them with the slot
    slot = agreed_on("2024-04-04 09:05")
    for answer, confirmed in (("named: 2024-04-04 09:05\nother", True),    # the time the candidate wrote decides
                              ("named: Thursday 2024-04-04 9:05\n**yes**", True),
                              ("named: 2024-04-05 09:05\nyes", False),      # another day
                              ("named: 2024-12-32 14:20\nyes", False),      # a date that does not exist
                              ("named: 2024-04-04 09:05\ncondition", False),   # a condition stays a condition
                              # "I can't do Thursday at 9": the real model named the slot, and a refusal was booked
                              ("named: 2024-04-04 09:05\nno", False),
                              ("named: none\nother", False), ("named: none\nyes", True)):
        llm = fake_llm(AIMessage(content=answer))
        result = SchedulingAdvisor(llm, db).check_agreement(answering("tomorrow at 9:05"), slot)
        assert result.confirmed == confirmed, answer
        assert confirmed or (result.status == "offer" and result.proposed_slots == ["2024-04-04 09:05"])
        assert not answer.endswith("\nno") or "cannot come at Thursday, April 4 at 9:05 AM" in result.reason
        question = llm.seen[0][0].content
        assert 'First write one line: "named: "' in question and "Thursday 2024-04-04 (tomorrow, this week)" in question
        assert "An answer to an offer: the day that was offered" in question   # PROMPT's date rules


def test_a_pick_by_place_is_checked_by_the_word_alone(db):
    # "The second option please", "you pick", "on Friday": no hour to compare, so the model's word decides, as before
    slot = agreed_on("2024-04-04 09:00")
    for text in ("The second option please", "You pick", "Neither works, sorry", "I'll make the call on Friday",
                 "Is the second option on Zoom?"):
        assert not NAMES_AN_HOUR.search(text), text
        for word, confirmed in (("yes", True), ("other", False)):
            llm = fake_llm(AIMessage(content=word))
            assert SchedulingAdvisor(llm, db).check_agreement(answering(text), slot).confirmed == confirmed
            assert "Answer with one word" in llm.seen[0][0].content and "named" not in llm.seen[0][0].content
    for text in ("tomorrow at 9:05", "Wednesday 08:35", "3 PM works", "10am", "at 9 please", "Sunday at noon is good",
                 "Wednesday at a quarter to two in the afternoon", "יום חמישי ב-10 מתאים", "בשעה עשר"):
        assert NAMES_AN_HOUR.search(text), text
    assert not NAMES_AN_HOUR.search("I have 2 amazing ideas")


TOMORROW_THEN_A_LITTLE = [   # Roey's report of 10.12: the time is in the first SMS, the last one answers about Python
    {"speaker": "candidate", "text": "שלום, האם אפשר לקבוע ראיון למחר ב-9 בבוקר",
     "timestamp_utc": "2024-04-03T15:10:00Z"},
    {"speaker": "recruiter", "text": "עבדתם עם Python?", "timestamp_utc": "2024-04-03T15:11:00Z"},
    {"speaker": "candidate", "text": "קצת", "timestamp_utc": "2024-04-03T15:12:00Z"}]


def test_a_time_asked_for_before_the_experience_question_is_offered_not_called_unclear(calendar):
    # "a little" names no time, so the check said "other", and the Main Agent heard "say what is not clear": "it is not
    # clear which date you meant by tomorrow". Now the time the candidate asked for is offered, and nothing is booked
    nine = call("sched", reason="Asked for tomorrow at 9", agreed=True, days=["2024-04-04"], hours=["09:00"])
    llm = fake_llm(AIMessage(content="yes"), nine, AIMessage(content="other"))
    result = SchedulingAdvisor(llm, calendar).advise("s", TOMORROW_THEN_A_LITTLE)
    assert result.status == "offer" and not result.confirmed and result.proposed_slots == ["2024-04-04 09:00"]
    assert "Otherwise offer Thursday, April 4 at 9 AM and ask whether to book it" in result.reason
    assert "Answer with one word" in llm.seen[2][0].content   # no hour in "קצת": the one-word check
    # a last message that writes an hour keeps NOT_THIS_TIME
    llm = fake_llm(AIMessage(content="other"))
    result = SchedulingAdvisor(llm, calendar).check_agreement(answering("Friday at 9"), agreed_on("2024-04-04 09:00"))
    assert "The day or the hour that the candidate wrote is not" in result.reason


SIXTY_YEARS = [   # conversation 3 of the bug report, on April 3
    {"speaker": "candidate", "text": "I designed a really cool space app and worked 60 hands-on-python years for it, "
                                     "let's meet today!", "timestamp_utc": "2024-04-03T15:10:00Z"}]


def test_an_impossible_number_of_years_gets_a_question_not_a_no(db):
    # the first SMS: no slot is searched, and the reason is the real one (more years than Python has existed), not
    # "3+ years"
    llm = fake_llm(AIMessage(content="impossible"))
    result = SchedulingAdvisor(llm, db).advise("s", SIXTY_YEARS)
    assert result.status == "implausible" and not result.proposed_slots and len(llm.seen) == 1
    assert "more years with Python or a technology of the job than is possible" in result.reason
    assert "Do not decline them" in result.reason
    # later: asked again on every turn, so "ok, I have only 10 years" is checked again and gets times
    later = SIXTY_YEARS + [
        {"speaker": "recruiter", "text": "Python exists since 1991. How many years have you really written Python code?",
         "timestamp_utc": "2024-04-03T15:11:00Z"},
        {"speaker": "candidate", "text": "But I have 60 years", "timestamp_utc": "2024-04-03T15:12:00Z"}]
    advisor = SchedulingAdvisor(fake_llm(AIMessage(content="impossible"), AIMessage(content="yes"), NOON,
                                         AIMessage(content="yes")), db)
    assert advisor.advise("s", later).status == "implausible"
    later[-1] = {"speaker": "candidate", "text": "Ok I have only 10 years, let's meet tomorrow at 12",
                 "timestamp_utc": "2024-04-03T15:12:00Z"}
    assert advisor.advise("s", later).decision == "Sched"


def test_impossible_needs_a_big_number_of_years(db):
    # bug report of 10.12, section 3: the model said "impossible" to ordinary experience, and the candidate got a
    # question instead of times. It counts only with 30 years or more, in digits or in words
    def experience(text):
        conversation = [{"speaker": "candidate", "text": text, "timestamp_utc": "2024-04-03T15:12:00Z"}]
        return SchedulingAdvisor(fake_llm(AIMessage(content="Impossible.")), db).experience_answer(conversation)

    for text in ("I have 4 years of Python", "I built a demo that does prescriptions inventory", "10 years of Django"):
        assert experience(text) == "yes", text
    for text in ("60 years of Python", "I worked 60 hands-on-python years", "I have forty years of Python",
                 "יש לי 50 שנות ניסיון בפייתון", "שישים שנה של פייתון"):
        assert experience(text) == "impossible", text


def test_the_experience_question_has_the_teams_policy():
    # the team's policy: the system schedules interviews, it does not screen hard. When in doubt, yes; work described in
    # answer to the question about the skill counts (bug report of 10.12, section 7), and so does a library of it
    from app.scheduling_advisor.scheduling_advisor import EXPERIENCE_QUESTION
    question = fill(EXPERIENCE_QUESTION, JOBS["Python Dev"])
    assert "When in doubt, yes" in question and "the recruiters decide at the interview" in question
    assert "described in answer to the recruiter's question about Python, is work with Python" in question
    assert "with one of the job's technologies, or with a technology that belongs to Python" in question
    assert "alone, is no" not in question and "running or editing what others wrote" not in question


COURSE_AND_OWN_CODE = [   # conversation 1 of the bug report, after the recruiter declined
    {"speaker": "candidate", "text": "Claude runs the Python for me", "timestamp_utc": "2024-04-03T15:10:00Z"},
    {"speaker": "recruiter", "text": "The role needs hands-on Python development, so we can't schedule an interview.",
     "timestamp_utc": "2024-04-03T15:11:00Z"},
    {"speaker": "candidate", "text": "I have taken a python course and I coded some with python myself as well",
     "timestamp_utc": "2024-04-03T15:12:00Z"},
    {"speaker": "recruiter", "text": "For how long?", "timestamp_utc": "2024-04-03T15:13:00Z"},
    {"speaker": "candidate", "text": "2 years", "timestamp_utc": "2024-04-03T15:14:00Z"}]


@pytest.mark.parametrize("talked_about_the_job, status", [("yes", "offer"), ("no", "not qualified")])
def test_python_code_of_their_own_is_never_not_qualified(db, talked_about_the_job, status):
    # the yes/no question found code of their own, but the long prompt said "not qualified" every time
    llm = fake_llm(AIMessage(content=talked_about_the_job), call("dont_sched", reason="not qualified"))
    result = SchedulingAdvisor(llm, db).advise("s", COURSE_AND_OWN_CODE)
    assert result.status == status and bool(result.proposed_slots) == (status == "offer")
    assert not result.confirmed


def test_after_an_offer_questions_about_experience_do_not_come_back(db):
    # conversation 1 of the replay: times, then "2 years" got "too early" (one more question), then times again
    any_time = call("sched", reason="Any time", agreed=False)
    too_early = call("dont_sched", reason="too early")
    advisor = SchedulingAdvisor(fake_llm(AIMessage(content="yes"), too_early, any_time, too_early), db)
    assert advisor.advise("s", COURSE_AND_OWN_CODE).status == "too early"   # before an offer, rule 4 may ask once more
    assert advisor.advise("s", COURSE_AND_OWN_CODE).status == "offer"
    result = advisor.advise("s", COURSE_AND_OWN_CODE)
    assert result.status == "offer" and len(result.proposed_slots) == 3


@pytest.mark.parametrize("reason, says", [("too early", "never say that a time is taken"),
                                          ("not qualified", "Do not offer interview times")])
def test_dont_sched_tells_the_main_agent_what_to_write(db, reason, says):
    # talked_about_the_job=False: after a yes about their own Python code, "not qualified" is an offer
    advice, _ = advise(db, call("dont_sched", reason=reason), talked_about_the_job=False)
    assert advice.status == reason and says in advice.reason and not advice.proposed_slots


def test_not_qualified_gives_the_real_reason_and_no_years(db):
    # with "the job asks for 3+ years" here, 2 years of their own code got "3 years are required" (conversation 1)
    advice, _ = advise(db, call("dont_sched", reason="not qualified"), talked_about_the_job=False)
    assert "has not worked with Python or the job's technologies" in advice.reason and "3+" not in advice.reason
    assert "Never give a number of years as the reason" in advice.reason


def test_the_model_gets_the_time_of_the_conversation(db):
    _, llm = advise(db, call("dont_sched", reason="too early"))
    system_prompt = llm.seen[0][0].content
    assert "Wednesday 2024-04-03 15:12" in system_prompt
    assert "Friday 2024-04-12 (next week)" in system_prompt


def test_no_free_slots(db):
    assert SchedulingAdvisor(fake_llm(), db).find_slots(datetime(2024, 12, 31, 18, 0)).status == "no free slots"


def few_free_slots(*free):
    """A calendar of April 2024 whose only free slots are `free` ("YYYY-MM-DD HH:MM")"""
    frame = ScheduleDB.slots("2024-04-01", "2024-04-30")
    frame["available"] = [int(f"{d} {t}" in free) for d, t in zip(frame["date"], frame["time"])]
    return ScheduleDB(frame=frame)


def test_today_is_offered_only_when_the_candidate_asks_for_it():
    # "Friday at 15:30?" got Thursday, the day of the conversation, and "the earliest this week" then got Friday (Roey's
    # report of 10.12): a search with no wish started tomorrow, and the days around a wish started a week before it.
    # Now is Wednesday 15:12
    db = few_free_slots("2024-04-03 16:00", "2024-04-05 15:00", "2024-04-07 12:00")
    assert search(db, ["2024-04-05"], ["15:30"]) == ["2024-04-05 15:00", "2024-04-07 12:00"]
    assert db.free_days(NOW_TEXT, ["2024-04-05"]) == ["2024-04-05", "2024-04-07"]
    assert SchedulingAdvisor(fake_llm(), db).find_slots(NOW).proposed_slots == ["2024-04-05 15:00", "2024-04-07 12:00"]
    assert search(db, ["2024-04-03"], ["16:00"])[0] == "2024-04-03 16:00"   # "today at 4?"
    db.engine.dispose()


def test_the_earliest_you_have_is_searched_without_an_hour():
    # "הכי מוקדם שיש" (the earliest there is) got hours=["09:00"], so the time nearest to 9 AM, Sunday at 12, was called
    # the earliest, and not Friday at 3 PM (Roey's report of 10.12). With no hour the earliest free times come first
    from app.scheduling_advisor.scheduling_advisor import PROMPT
    assert ('("as soon as possible", "the earliest you have", "the earliest there is", "the earliest time this week"): '
            'no hours') in PROMPT
    assert 'sched(reason="Asks for the earliest free time, on any day", agreed=false)' in PROMPT
    db = few_free_slots("2024-04-05 15:00", "2024-04-07 12:00")
    advisor = SchedulingAdvisor(fake_llm(), db)
    assert advisor.find_slots(NOW).proposed_slots[0] == "2024-04-05 15:00"
    assert advisor.find_slots(NOW, hours=["09:00"]).proposed_slots[0] == "2024-04-07 12:00"   # what an hour does
    db.engine.dispose()


def test_agreed_slot_is_confirmed_with_its_date_and_time(db):
    advisor = SchedulingAdvisor(fake_llm(), db)
    result = advisor.find_slots(NOW, ["2024-04-04"], ["10:00"], agreed=True)
    assert result.confirmed and result.status == "agreed"
    assert (result.confirmed_date, result.confirmed_time) == (datetime(2024, 4, 4).date(), datetime(2024, 4, 4, 10).time())
    offer = advisor.find_slots(NOW, ["2024-04-05"], ["09:00", "12:00"])
    assert not offer.confirmed and offer.confirmed_date is None


def test_bare_number_outside_clock_range_is_never_confirmed(calendar):
    # 11:00 on April 4 is taken in the 2024 calendar (db) and free in `calendar`
    choice = call("sched", reason="Chose 11 AM", agreed=True, days=["2024-04-04"], hours=["11:00"])
    scheduling = SchedulingAdvisor(fake_llm(*[choice] * 5), calendar)
    history = [{"speaker": "candidate", "text": "Seven years of Python.", "timestamp_utc": "2024-04-03T15:00:00Z"},
               {"speaker": "recruiter", "text": "Could you meet on Thursday, April 4 at 11 AM or 12 PM?",
                "timestamp_utc": "2024-04-03T15:05:00Z"}]
    # 42 and 11 also in Arabic-Indic and full-width digits
    for text, confirmed in (("42", False), ("11", True), ("٤٢", False), ("４２", False), ("١١", True)):
        turn = {"speaker": "candidate", "text": text, "timestamp_utc": "2024-04-03T15:12:00Z"}
        assert scheduling.propose_slots(history + [turn]).confirmed == confirmed


def test_the_week_starts_on_sunday():
    lines = list_dates(NOW).split("\n")
    assert lines[0] == "Wednesday 2024-04-03 (today, this week)"
    assert lines[3] == "Saturday 2024-04-06 (this week)"
    assert lines[4] == "Sunday 2024-04-07 (next week)"
    assert lines[-1] == "Tuesday 2024-05-07 (in 5 weeks)"


def test_sql_server_calendar_searches_a_copy_of_its_rows(monkeypatch):
    # the rows that calendar_tools.get_slots reads from dbo.Schedule (without SQL Server)
    from app.scheduling_advisor.scheduling_advisor import SqlServerCalendar
    rows = [(datetime.strptime(d, "%Y-%m-%d").date(), datetime.strptime(t, "%H:%M").time(), p, a)
            for d, t, p, a in ScheduleDB.slots("2024-04-01", "2024-05-31").itertuples(index=False)]
    monkeypatch.setattr("app.tools.calendar_tools.get_slots",
                        lambda first_day, position: [row for row in rows if row[2] == position])
    calendar, local = SqlServerCalendar(), ScheduleDB(frame=ScheduleDB.slots("2024-04-01", "2024-05-31"))
    wish = (NOW_TEXT, ["2024-04-08"], ["15:00"])
    assert calendar.get_next_three_dates(*wish).equals(local.get_next_three_dates(*wish))
    assert calendar.free_days(NOW_TEXT, ["2024-04-04", "2024-05-07"]) == local.free_days(NOW_TEXT, ["2024-04-04", "2024-05-07"])
    local.engine.dispose()


def test_the_scheduling_advisor_screens_and_searches_for_the_conversations_job(monkeypatch):
    # an Application Security Engineer candidate was asked about Python, and "5 years of Semgrep and OWASP ZAP" was not
    # enough: now the job's skill and technologies are in the prompts, and its own slots are searched
    monkeypatch.setitem(JOBS, APPSEC.code, APPSEC)
    db = ScheduleDB(frame=ScheduleDB.slots("2024-04-01", "2024-05-31", positions=["AppSec Eng"]).assign(available=1))
    store = ConversationStore()
    store.jobs["s"] = "AppSec Eng"
    store.add("s", "candidate", "I worked with TypeScript, Semgrep, OWASP ZAP and Git for 5 years", NOW)
    llm = fake_llm(AIMessage(content="yes"), call("sched", reason="Any time", agreed=False))
    advisor = SchedulingAdvisor(llm, db, memory=store)
    advisor.ask("", session_id="s")
    result = advisor.get_last_result("s")
    assert result.status == "offer" and len(result.proposed_slots) == 3
    question, prompt = llm.seen[0][0].content, llm.seen[1][0].content
    assert "worked with application security or with technologies of the job (Python, Semgrep, OWASP ZAP, Git)" in question
    assert "The candidate applies for the Application Security Engineer position" in prompt
    # the calendar has slots for this job only: the default job finds none
    assert advisor.find_slots(NOW).status == "no free slots"
    assert advisor.find_slots(NOW, job=APPSEC).status == "offer"


def test_extend_adds_the_days_ahead_for_every_job(monkeypatch):
    # db_Tech.sql has slots for four jobs; the app adds the days ahead for its jobs, after each job's own last day, and
    # from today for a job with no slots (AppSec Eng, a job of the tests)
    from app.scheduling_advisor.scheduling_advisor import SqlServerCalendar
    from app.tools import calendar_tools
    today = datetime.now().date()
    course = ("Python Dev", "Sql Dev", "Analyst", "ML")
    added = []
    monkeypatch.setattr(calendar_tools, "last_dates", lambda: {p: today + timedelta(days=10) for p in course})
    monkeypatch.setattr(calendar_tools, "add_slots", lambda rows: added.extend(rows) or len(rows))
    assert SqlServerCalendar.extend(days_ahead=35, positions=("Python Dev", "AppSec Eng")) == len(added) > 0
    first = {}
    for day, _, position, _ in added:
        first[position] = min(first.get(position, day), day)
    assert set(first) == {"Python Dev", "AppSec Eng"}
    assert first["Python Dev"] > today + timedelta(days=10)   # after the rows it already has
    assert first["AppSec Eng"] <= today + timedelta(days=2)   # from today (the first open day)
    assert max(day for day, *_ in added) <= today + timedelta(days=35)
    added.clear()
    assert SqlServerCalendar.extend(days_ahead=35) > 0 and {row[2] for row in added} == {"Python Dev"}   # the app's job
    added.clear()
    monkeypatch.setattr(calendar_tools, "last_dates", lambda: {p: today + timedelta(days=35) for p in course})
    assert SqlServerCalendar.extend(days_ahead=35) == 0 and added == []   # nothing missing: nothing written


class FakeConnection:
    """pyodbc's connection, as book_slot and release_slot use it: keeps the first word of the SQL it ran."""

    def __init__(self, ran, available=1):
        self.ran, self.available, self.rowcount = ran, available, 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return self

    def execute(self, sql, *params):
        self.ran.append(sql.split()[0])
        return self

    def fetchone(self):
        return (self.available,)

    def commit(self):
        self.ran.append("COMMIT")


def test_a_test_on_a_course_date_never_changes_the_course_data(monkeypatch):
    # bug 19 of the bug report: a test with a 2024 date in the sidebar booked 2024 rows in dbo.Schedule
    from app.tools import calendar_tools
    ran = []
    monkeypatch.setattr(calendar_tools, "_get_connection", lambda: FakeConnection(ran))
    course_day, ten = datetime(2024, 4, 4).date(), datetime(2024, 4, 4, 10).time()
    assert calendar_tools.book_slot(course_day, ten) is True   # free in the course's data
    calendar_tools.release_slot(course_day, ten)
    assert ran == ["SELECT"]   # only read: the rows stay as db_Tech.sql made them
    monkeypatch.setattr(calendar_tools, "_get_connection", lambda: FakeConnection(ran, available=0))
    assert calendar_tools.book_slot(course_day, ten) is False   # taken in the course's data
    # a conversation of today books and releases in dbo.Schedule
    ran.clear()
    monkeypatch.setattr(calendar_tools, "_get_connection", lambda: FakeConnection(ran))
    future = datetime.now().date() + timedelta(days=3)
    assert calendar_tools.book_slot(future, ten) is True
    calendar_tools.release_slot(future, ten)
    assert ran == ["UPDATE", "COMMIT", "UPDATE", "COMMIT"]


class WaitingLLM(FakeLLM):
    """FakeLLM whose answers wait until every thread asked: each turn has set its Call before any tool reads it."""
    barrier: Any = None

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.barrier.wait()
        return super()._generate(messages, stop, run_manager, **kwargs)


def test_two_candidates_at_the_same_time_get_their_own_answer(db):
    # bug 20 of the bug report: turns of different candidates now run side by side (app/main.py). One candidate has not
    # described their Python work yet ("too early"), the other has (an offer): neither may read the other's turn
    any_time = call("sched", reason="Any time", agreed=False)
    advisor = SchedulingAdvisor(WaitingLLM(answers=[any_time, any_time], barrier=threading.Barrier(2, timeout=5)), db)
    results = {}
    turns = [threading.Thread(target=lambda talked=talked: results.update(
        {talked: advisor.propose_slots(COURSE_AND_OWN_CODE, talked_about_the_job=talked).status}))
        for talked in (False, True)]
    for turn in turns:
        turn.start()
    for turn in turns:
        turn.join(timeout=10)
    assert results == {False: "too early", True: "offer"}


def test_turns_of_two_candidates_do_not_wait_for_each_other(monkeypatch):
    # bug 20 of the bug report: one lock for everyone, so a candidate waited for OpenAI's answer to another one. The
    # turn of "a" waits until the turn of "b" started; with one lock for both it would never start
    b_started = threading.Event()

    class Agent:
        exit_advisor = scheduling_advisor = info_advisor = SimpleNamespace(new_turn=lambda session_id: None)
        histories = {}

        def _get_history(self, session_id):
            return self.histories.setdefault(session_id, SimpleNamespace(messages=[]))

        def handle_turn(self, session_id, text, timestamp):
            if session_id == "b":
                b_started.set()
            elif not b_started.wait(timeout=5):
                raise TimeoutError("the turn of b waited for the turn of a")
            return schemas.AgentDecision(action="continue", reply_text=f"hello {session_id}")

    monkeypatch.setattr(main, "_agent", Agent())
    monkeypatch.setattr(main, "store", ConversationStore())
    replies, errors = {}, []

    def send(session_id):
        try:
            replies[session_id] = main.handle_message(session_id, "hi", NOW).reply_text
        except Exception as error:
            errors.append(error)

    a = threading.Thread(target=send, args=("a",))
    a.start()
    time.sleep(0.2)   # "a" holds its lock first
    b = threading.Thread(target=send, args=("b",))
    b.start()
    for turn in (a, b):
        turn.join(timeout=10)
    assert errors == [] and replies == {"a": "hello a", "b": "hello b"}
    assert main.session_lock("a") is main.session_lock("a") is not main.session_lock("b")   # one turn at a time each


def test_no_prompt_assumes_a_python_job():
    # every prompt takes the job, its main skill and its technologies from the conversation (app/jobs.py). Only the
    # Exit Advisor keeps the text it was trained with
    from app.info_advisor import info_advisor
    from app.main_agent import main_agent
    from app.scheduling_advisor import scheduling_advisor as s
    prompts = {"main": main_agent.SYSTEM_PROMPT, "scheduling": s.PROMPT, "too early": s.TOO_EARLY,
               "not qualified": s.NOT_QUALIFIED, "implausible": s.IMPLAUSIBLE, "experience": s.EXPERIENCE_QUESTION,
               "info": info_advisor.PROMPT}
    assert [name for name, p in prompts.items() if "Python" in p] == []
    go = Job(code="Backend Go", title="Backend Go Engineer", skill="Go", stack="Go, gRPC, PostgreSQL, Docker")
    assert [name for name, p in prompts.items() if "Python" in fill(p, go)] == []
    assert [name for name, p in prompts.items() if "{skill}" in p and "with Go" not in fill(p, go)] == []
    assert "{job}" in main_agent.SYSTEM_PROMPT   # the Main Agent gets the conversation's job on every turn


def test_slots_text_has_the_year_only_when_it_is_another_year():
    assert slots_text(["2025-01-02 10:00"], now=datetime(2024, 12, 16)) == "Thursday, January 2, 2025 at 10 AM"
    assert slots_text(["2024-12-17 10:00"], now=datetime(2024, 12, 16)) == "Tuesday, December 17 at 10 AM"


def test_do_what_you_must_is_the_first_time_of_the_offer():
    # policy question C.6 of the bug report: decided to book, like "you pick"
    from app.scheduling_advisor.scheduling_advisor import PROMPT
    assert '"do what you must", which is the first time of the last offer' in PROMPT
    assert '"I give up, do what you must" is not a stop' in PROMPT


def test_slots_text():
    assert slots_text(["2024-04-04 14:00", "2024-04-04 09:00"]) == "Thursday, April 4 at 9 AM or 2 PM"
    assert slots_text(["2024-04-04 12:00", "2024-04-05 09:00"]) == "Thursday, April 4 at 12 PM, or Friday, April 5 at 9 AM"
    assert slots_text(["2024-04-04 09:00", "2024-04-04 10:00", "2024-04-04 14:00"]) == "Thursday, April 4 at 9 AM, 10 AM or 2 PM"


def test_slots_text_keeps_the_minutes():
    # bug report of 10.12, section 6: 14:25 was written "2 PM", and the SMS confirmed the wrong time
    assert slots_text(["2024-04-04 14:25"]) == "Thursday, April 4 at 2:25 PM"
    assert slots_text(["2024-04-04 09:05", "2024-04-04 12:00"]) == "Thursday, April 4 at 9:05 AM or 12 PM"


# ---------- Info Advisor and RAG ----------
WORDS = ["python", "sql", "javascript", "salary", "django"]


class FakeEmbeddings(Embeddings):
    """Stands in for OpenAIEmbeddings: one dimension per keyword."""

    def embed_documents(self, texts):
        return [[float(w in text.lower()) + 0.01 for w in WORDS] for text in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def test_pdf_is_read_and_split():
    text = embedding.read_pdf_text()
    chunks = embedding.SPLITTER.split_text(text)
    assert "Python" in text and len(chunks) > 3
    assert all(len(c) <= 400 for c in chunks)


def test_the_job_and_the_documents_come_from_the_course_files_only():
    # the 50 job pages and the company page were data for tests, and are gone: the app has the course's job, and the
    # Info Advisor reads its PDF only
    chunks = embedding.chunks()
    assert list(chunks) == [f"chunk_{i}" for i in range(len(chunks))]
    assert [text for text, _ in chunks.values()] == embedding.SPLITTER.split_text(embedding.read_pdf_text())
    assert {meta["job"] for _, meta in chunks.values()} == {"Python Dev"} and list(JOBS) == ["Python Dev"]
    # every technology of the job is in the PDF ("sci -kit-learn" in its text is scikit-learn)
    def plain(text):
        return re.sub(r"[\s-]", "", text.lower())
    assert [t for t in JOBS["Python Dev"].stack.split(", ") if plain(t) not in plain(embedding.read_pdf_text())] == []


def test_a_second_build_updates_the_folder_to_the_files(tmp_path, monkeypatch):
    # before, a folder with chunks was never updated: it kept what an earlier run had put there. A chunk whose job
    # changed is embedded again, with its new job
    monkeypatch.setattr(embedding, "chunks", lambda: {"chunk_0": ("Strong Python skills", {"job": "Python Dev"}),
                                                      "company_0": ("Old name", {"job": ""}),
                                                      "jobs_0": ("Another position", {"job": "Sql Dev"})})
    store = embedding.build_store(chroma_dir=tmp_path, embeddings=FakeEmbeddings())
    monkeypatch.setattr(embedding, "chunks", lambda: {"chunk_0": ("Strong Python skills", {"job": "Full Stack Py"}),
                                                      "company_0": ("Tech", {"job": ""}),
                                                      "company_1": ("Founded in Haifa", {"job": ""})})
    embedding.build_store(chroma_dir=tmp_path, embeddings=FakeEmbeddings())
    stored = store.get(include=["documents", "metadatas"])
    assert dict(zip(stored["ids"], zip(stored["documents"], stored["metadatas"]))) == {
        "chunk_0": ("Strong Python skills", {"job": "Full Stack Py"}), "company_0": ("Tech", {"job": ""}),
        "company_1": ("Founded in Haifa", {"job": ""})}


def test_collection_uses_cosine_and_returns_closest(tmp_path, monkeypatch):
    chunks = ["We use SQL databases", "Strong Python skills", "Salary is discussed in the interview"]
    monkeypatch.setattr(embedding, "chunks", lambda: {f"chunk_{i}": (text, {"job": "Python Dev"})
                                                      for i, text in enumerate(chunks)})
    store = embedding.build_store(chroma_dir=tmp_path, embeddings=FakeEmbeddings())
    assert store._collection.configuration_json["hnsw"]["space"] == "cosine"
    assert len(store.get()["ids"]) == 3
    embedding.build_store(chroma_dir=tmp_path, embeddings=FakeEmbeddings())
    assert len(store.get()["ids"]) == 3   # a second build does not add the chunks again
    (best, distance), *_ = retrieve("Do I need SQL?", k=2, store=store)
    assert best == "We use SQL databases" and 0 <= distance < 0.1


def test_a_search_covers_the_conversations_job_and_the_company(tmp_path, monkeypatch):
    monkeypatch.setattr(embedding, "chunks", lambda: {
        "job Python Dev_0": ("Python Developer: Python and SQL", {"job": "Python Dev"}),
        "job Sql Dev_0": ("SQL Developer: SQL salary", {"job": "Sql Dev"}),
        "company_0": ("Tech pays a salary", {"job": ""})})
    store = embedding.build_store(chroma_dir=tmp_path, embeddings=FakeEmbeddings())
    found = [text for text, _ in retrieve("salary sql", k=5, store=store, job="Python Dev")]
    assert sorted(found) == ["Python Developer: Python and SQL", "Tech pays a salary"]   # not the SQL Developer job
    assert len(retrieve("salary sql", k=5, store=store)) == 3   # without a job: every document


def test_search_before_the_offline_embedding_says_what_to_run(tmp_path):
    with pytest.raises(RuntimeError, match="python -m app.embedding.embedding"):
        retrieve("Do I need SQL?", store=embedding.open_store(tmp_path, FakeEmbeddings()))


def test_answer_calls_the_search_tool():
    queries = []
    answer = AIMessage(content='{"decision": "info_needed", "found": true, "answer": "SQL is required", '
                               '"next_message": "Yes, SQL is required. Have you used it?"}')
    llm = fake_llm(call("search_position_and_company", query="SQL"), answer,
                   call("search_position_and_company", query="SQL"), answer)
    advisor = InfoAdvisor(llm=llm, retriever=lambda q, k, job: queries.append((q, job)) or [("We use SQL databases", 0.02)])
    result = advisor.answer([{"speaker": "recruiter", "text": "How many years of Python?"},
                             {"speaker": "candidate", "text": "Four. Do I need SQL?"}])
    assert isinstance(result, InfoAdvisorResult)
    assert result.decision == "info_needed" and result.found
    assert result.reply_text.startswith("Yes, SQL")
    assert queries == [("SQL", "Python Dev")]   # the conversation's job: by default the course's Python Developer
    advisor.answer([{"speaker": "candidate", "text": "Do I need SQL?"}], job=APPSEC)
    assert queries[-1] == ("SQL", "AppSec Eng")


def test_info_advisor_parses_a_string_false_as_false():
    llm = fake_llm(call("search_position_and_company", query="on-call"),
                   AIMessage(content='{"decision": "info_needed", "found": "false", "answer": "", '
                                     '"next_message": "The recruiter can answer that. Anything else?"}'))
    advisor = InfoAdvisor(llm=llm, retriever=lambda query, k, job: [("We develop software in Python.", 0.1)])
    result = advisor.answer([{"speaker": "candidate", "text": "Is there an on-call rotation?"}])
    assert result.decision == "info_needed" and result.found is False


def test_info_advisor_answers_when_the_model_returns_null():
    llm = fake_llm(AIMessage(content='{"decision": null, "found": null, "answer": null, "next_message": null}'))
    result = InfoAdvisor(llm=llm, retriever=lambda q, k: []).answer([{"speaker": "candidate", "text": "Hi"}])
    assert (result.decision, result.found, result.answer, result.reply_text) == ("info_not_needed", False, "", "")


def test_info_advisor_answers_when_the_whole_output_is_null():
    result = InfoAdvisor(llm=fake_llm(AIMessage(content="null")), retriever=lambda q, k: []).answer(
        [{"speaker": "candidate", "text": "Hi"}])
    assert (result.decision, result.found, result.answer, result.reply_text) == ("info_not_needed", False, "", "")


def test_info_advisor_never_turns_a_candidate_down():
    # conversation 1 of the bug report: the Info Advisor read "3+ years" in the job description and said no to 2 years;
    # conversation 3: it asked "would you like to meet?" right after a no
    from app.info_advisor.info_advisor import PROMPT as INFO_PROMPT
    assert "never turn them down" in INFO_PROMPT and "not a reason to say no" in INFO_PROMPT
    assert "never after the recruiter turned them down" in INFO_PROMPT
    assert '"experience in everything"' in INFO_PROMPT


def test_info_advisor_answers_a_general_question_about_the_company():
    from app.info_advisor.info_advisor import PROMPT as INFO_PROMPT
    assert '"tell me about your company"' in INFO_PROMPT and "Set found to true" in INFO_PROMPT


def test_info_advisor_searches_five_chunks():
    seen_k = []
    llm = fake_llm(call("search_position_and_company", query="stack"),
                   AIMessage(content='{"decision": "info_needed", "found": true, "answer": "x", "next_message": "x"}'))
    InfoAdvisor(llm=llm, retriever=lambda q, k, job: seen_k.append(k) or []).answer(
        [{"speaker": "candidate", "text": "What is the tech stack?"}])
    assert seen_k == [5]


# ---------- the Advisors inside the skeleton ----------

def test_advisors_are_base_agents_and_results_are_the_skeleton_classes():
    advisors = [SchedulingAdvisor(fake_llm(), ScheduleDB()), InfoAdvisor(llm=fake_llm(), retriever=lambda q, k: []),
                ExitAdvisor(predict=lambda text: "Stay")]
    assert all(isinstance(a, BaseAgent) for a in advisors)
    assert issubclass(SchedulingAdvisorResult, schemas.SchedulingAdvisorResult)
    assert issubclass(InfoAdvisorResult, schemas.InfoAdvisorResult)
    tool = advisors[2].as_tool("decide_whether_to_finish_conversation", "Exit", get_session_id=lambda: "s")
    assert tool.name == "decide_whether_to_finish_conversation" and "question" in tool.args


# ---------- Exit Advisor ----------

def test_exit_advisor_reads_the_whole_conversation_of_its_session():
    seen = []
    store = ConversationStore()
    store.add("s", "candidate", "Hi, I have 4 years of Python.", NOW)
    store.add("s", "recruiter", "Great, when can you come?", NOW)
    store.add("s", "candidate", "Thanks, but I already found a job.", NOW)
    advisor = ExitAdvisor(predict=lambda text: seen.append(text) or "End", memory=store)
    answer = advisor.ask("Is the candidate still interested?", session_id="s")
    assert advisor.get_last_result("s").should_end and '"should_end":true' in answer
    assert "Recruiter: Great, when can you come?" in seen[0] and "already found a job" in seen[0]


def test_one_answer_per_turn_until_the_next_turn():
    calls = []
    advisor = ExitAdvisor(predict=lambda text: calls.append(text) or "Stay")
    advisor.ask("Candidate: hi", session_id="s")
    assert "already answered" in advisor.ask("Candidate: hi", session_id="s") and len(calls) == 1
    advisor.new_turn("s")
    advisor.ask("Candidate: hi again", session_id="s")
    assert len(calls) == 2


def test_without_a_store_the_question_is_the_conversation():
    seen = []
    advisor = ExitAdvisor(predict=lambda text: seen.append(text) or "Stay")
    advisor.ask("Please stop texting me", session_id="s")
    assert seen == ["Candidate: Please stop texting me"]


def test_warm_up_loads_the_exit_model_once(monkeypatch):
    loads = []
    monkeypatch.setattr(exit_module, "load_pipeline", lambda: loads.append(1) or "pipe")
    monkeypatch.setattr(exit_module, "predict", lambda pipe, text: "Stay")
    advisor = ExitAdvisor()
    # build() returns it as is; a calendar that is not SQL Server is not extended
    monkeypatch.setattr(main, "_agent", SimpleNamespace(exit_advisor=advisor, scheduling_advisor=SimpleNamespace(db=None)))
    main.warm_up()
    assert len(loads) == 1
    assert advisor.predict_text("Candidate: hi") == "Stay" and len(loads) == 1   # the answer does not load it again


def test_the_training_file_has_the_advisors_system_prompt_and_no_test_rows():
    train = [json.loads(line) for line in open(fine_tune.TRAIN_FILE, encoding="utf-8") if line.strip()]
    test = fine_tune.load_test_data()
    assert len(train) == 122 and len(test) == 20
    # the model was trained with exactly the system message the advisor sends
    assert all(row["messages"][0] == {"role": "system", "content": INSTRUCTIONS} for row in train)
    assert {row["messages"][2]["content"] for row in train} == {"End", "Stay"} == {i["correct_label"] for i in test}
    assert not {row["messages"][1]["content"] for row in train} & {i["conversation_text"] for i in test}


def test_predict_reads_the_last_message_of_the_pipeline_output():
    calls = []

    def pipe(messages, **kwargs):   # the shape a text-generation pipeline returns for chat messages
        calls.append((messages, kwargs))
        return [{"generated_text": messages + [{"role": "assistant", "content": " end."}]}]

    assert predict(pipe, "Candidate: I found a job") == "End"
    messages, kwargs = calls[0]
    assert messages == [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": "Candidate: I found a job"}]
    assert kwargs == {"max_new_tokens": 5, "do_sample": False}


def test_the_adapter_downloads_from_the_hub_only_when_its_weights_file_is_missing(tmp_path, monkeypatch):
    import huggingface_hub
    downloads = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *args, **kwargs: downloads.append((args, kwargs)))
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")   # a clone of the repository
    exit_module.ensure_adapter(tmp_path)
    assert downloads == []

    (tmp_path / "adapter_model.safetensors").unlink()                   # the submission ZIP
    exit_module.ensure_adapter(tmp_path)
    assert downloads == [((exit_module.ADAPTER_REPO_ID, name), {"revision": exit_module.ADAPTER_REVISION,
                                                                 "local_dir": tmp_path})
                         for name in ("adapter_config.json", "adapter_model.safetensors")]
    assert re.fullmatch(r"[0-9a-f]{40}", exit_module.ADAPTER_REVISION)   # a fixed commit, not a branch


def test_the_eval_prints_accuracy_and_the_confusion_matrix_of_both_models(tmp_path, monkeypatch, capsys):
    labels = {item["conversation_text"]: item["correct_label"] for item in fine_tune.load_test_data()}
    # no model is loaded: the base model answers Stay to every row, the fine-tuned model is always right
    monkeypatch.setattr(fine_tune, "load_pipeline", lambda adapter_dir: adapter_dir)
    monkeypatch.setattr(fine_tune, "predict", lambda pipe, text: "Stay" if pipe is None else labels[text])
    monkeypatch.setattr(fine_tune, "OUTPUT_DIR", tmp_path)
    fine_tune.evaluate()
    out = capsys.readouterr().out
    assert "      End  Stay\nEnd     0     7\nStay    0    13" in out   # the base model: the 7 End rows predicted Stay
    assert out.endswith("base model 65% -> fine-tuned model 100%\n")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["confusion_matrix_base_model.png",
                                                          "confusion_matrix_fine-tuned_model.png"]


# ---------- the app: main.py and the Streamlit UI ----------

def test_the_ui_puts_the_repo_root_on_sys_path_once(monkeypatch):
    # Streamlit runs the file again on every click: the repo root goes on sys.path in the first run only
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setattr(main, "_agent", SimpleNamespace(exit_advisor=SimpleNamespace(load_model=lambda: None),
                                                        scheduling_advisor=SimpleNamespace(db=None)))
    root = Path(__file__).resolve().parents[1]
    page = AppTest.from_file(str(root / "streamlit_app" / "streamlit_main.py"), default_timeout=30)
    page.run()
    first = sys.path.count(str(root))
    page.run()
    assert not page.exception and sys.path.count(str(root)) == first


def test_normalize_finds_a_label_only_as_a_whole_word():
    # "end" inside depends / recommend / intends is not the label End
    assert normalize("It depends on the") == "It depends on the"   # neither label: its own row in the eval
    assert normalize("I recommend: Stay") == "Stay"
    assert normalize("Stay. The candidate intends") == "Stay"
    assert normalize(" end.") == "End" and normalize("Stay") == "Stay"


def test_a_failed_turn_leaves_no_trace_in_the_main_agents_history(calendar, monkeypatch):
    # the Main Agent's model answers, then booking the agreed slot fails (SQL Server is off): the turn fails, and the
    # candidate sends the same SMS again
    # each try: the tool call, the SMS, and what the SMS says about the interview (BOOKING_QUESTION)
    main_llm = fake_llm(call("schedule_appointment", question="Thursday at 10"), AIMessage(content="Booked: Thursday 10"),
                        AIMessage(content="booked"),
                        call("schedule_appointment", question="Thursday at 10"), AIMessage(content="Booked: Thursday 10"),
                        AIMessage(content="booked"))
    monkeypatch.setattr(base_agent_module, "ChatOpenAI", lambda **kwargs: main_llm)
    store = ConversationStore()
    monkeypatch.setattr(main, "store", store)
    agreed = call("sched", reason="", agreed=True, days=["2024-04-04"], hours=["10:00"])
    # "yes": the candidate described Python work (asked once in the conversation), then on each try the agreed time
    # and "yes" to AGREEMENT_QUESTION
    yes = AIMessage(content="yes")
    agent = MainAgent(ExitAdvisor(predict=lambda text: "Stay", memory=store),
                      SchedulingAdvisor(fake_llm(yes, agreed, yes, agreed, yes), calendar, memory=store),
                      InfoAdvisor(llm=fake_llm(), retriever=lambda q, k: [], memory=store))
    monkeypatch.setattr(main, "_agent", agent)
    store.add("s", "recruiter", "Could you come on Thursday, April 4 at 10 AM?", datetime(2024, 4, 3, 15, 0))
    main_agent_module = sys.modules[MainAgent.__module__]

    def sql_server_is_off(date, time, position):
        raise ConnectionError("SQL Server is off")

    monkeypatch.setattr(main_agent_module, "book_slot", sql_server_is_off)
    with pytest.raises(ConnectionError):
        main.handle_message("s", "Thursday at 10 works", datetime(2024, 4, 3, 15, 12))
    monkeypatch.setattr(main_agent_module, "book_slot", lambda date, time, position: True)
    main.handle_message("s", "Thursday at 10 works", datetime(2024, 4, 3, 15, 13))

    assert [t["text"] for t in store.turns("s")] == ["Could you come on Thursday, April 4 at 10 AM?",
                                                     "Thursday at 10 works", "Booked: Thursday 10"]
    # the Main Agent's own chat history: the SMS once, not once per try
    assert [m.content for m in agent._get_history("s").messages] == [
        "Thursday at 10 works", "Booked: Thursday 10",
        "[Calendar: the interview of this candidate was booked 2024-04-04 10:00.]"]   # the note once, not once per try


def click_during_the_turn():
    """What Streamlit does when the user clicks a widget while the script runs: it asks the running script for a
    rerun, and the script stops at its next st.session_state access or st command."""
    ctx = get_script_run_ctx()
    ctx.script_requests.request_rerun(RerunData(query_string=ctx.query_string))


def open_page(monkeypatch, handle_message):
    monkeypatch.setattr(main, "_agent", SimpleNamespace(exit_advisor=SimpleNamespace(load_model=lambda: None),
                                                        scheduling_advisor=SimpleNamespace(db=None)))
    monkeypatch.setattr(main, "handle_message", handle_message)
    root = Path(__file__).resolve().parents[1]
    return AppTest.from_file(str(root / "streamlit_app" / "streamlit_main.py"), default_timeout=30).run()


def test_the_reply_stays_when_the_user_clicks_during_the_turn(monkeypatch):
    def handle_message(session_id, text, when):
        click_during_the_turn()
        return schemas.AgentDecision(action="continue", reply_text="How many years of Python?")

    page = open_page(monkeypatch, handle_message)
    page.chat_input[0].set_value("Hi").run()
    assert not page.exception
    assert [(m["role"], m["content"]) for m in page.session_state["messages"]] == [
        ("user", "Hi"), ("assistant", "How many years of Python?")]


def test_an_empty_reply_draws_no_bubble(monkeypatch):
    # conversation 1 of the bug report: two empty bubbles after "Thanks!"
    page = open_page(monkeypatch, lambda session_id, text, when: schemas.AgentDecision(action="end", reply_text=""))
    page.chat_input[0].set_value("Thanks!").run()
    assert not page.exception and [m.name for m in page.chat_message] == ["user"]
    # the conversation ended, with no booked interview: the input closes (bug report of 10.12, section 5)
    assert page.chat_input[0].disabled and [i.value for i in page.info] == ["This conversation has ended."]


def test_a_start_error_shows_the_candidate_no_technical_details(monkeypatch, capsys):
    # bug 17 of the bug report: the page named OPENAI_API_KEY and the .env file to the candidate
    def no_key():
        raise RuntimeError("Incorrect API key provided: sk-abc")

    st.cache_resource.clear()   # an earlier test loaded the agents
    monkeypatch.setattr(main, "warm_up", no_key)
    root = Path(__file__).resolve().parents[1]
    page = AppTest.from_file(str(root / "streamlit_app" / "streamlit_main.py"), default_timeout=30).run()
    assert [e.value for e in page.error] == ["The chatbot is not available right now. Please try again later."]
    assert not page.chat_input   # the page stops before the conversation
    assert "OPENAI_API_KEY" in capsys.readouterr().err   # the details are in the server log


def test_a_test_date_says_that_the_calendar_was_not_changed(monkeypatch):
    # bug 19: a booking on a course date (before today) is not written to dbo.Schedule, and the page says so
    monkeypatch.setattr(main, "store", ConversationStore())

    def handle_message(session_id, text, when):
        main.store.booked[session_id] = "2024-04-04 10:00" if text == "10 AM" else f"{datetime.now():%Y-%m-%d} 23:00"
        return schemas.AgentDecision(action="end", reply_text="ok")

    page = open_page(monkeypatch, handle_message)
    page.chat_input[0].set_value("10 AM").run()
    page.chat_input[0].set_value("11 PM").run()
    assert [s.value for s in page.success] == [
        "Interview booked: 2024-04-04 10:00 (a test date: the calendar in SQL Server was not changed)",
        f"Interview booked: {datetime.now():%Y-%m-%d} 23:00"]


def test_the_page_shows_a_booking_and_its_cancellation(monkeypatch):
    monkeypatch.setattr(main, "store", ConversationStore())

    def handle_message(session_id, text, when):   # what the Main Agent does to store.booked
        if text == "12 PM":
            main.store.booked[session_id] = "2026-12-10 12:00"
        else:
            main.store.booked.pop(session_id, None)
        return schemas.AgentDecision(action="end", reply_text="ok")

    page = open_page(monkeypatch, handle_message)
    page.chat_input[0].set_value("12 PM").run()
    assert not page.chat_input[0].disabled   # an end with a booked interview: it can still be moved or cancelled
    page.chat_input[0].set_value("I will attack someone").run()
    assert not page.exception
    assert [s.value for s in page.success] == ["Interview booked: 2026-12-10 12:00"]
    # cancelled, and the conversation ended: the input closes (bug report of 10.12, section 5)
    assert [i.value for i in page.info] == ["Interview cancelled: 2026-12-10 12:00", "This conversation has ended."]
    assert page.chat_input[0].disabled


def test_the_candidate_sees_only_the_conversation(monkeypatch):
    # section א of the bug report: the Deploy button and the menu, "Show the agents' work", the demo notes and the
    # sidebar were all on the candidate's screen
    times = []

    def handle_message(session_id, text, when):
        times.append(when)
        return schemas.AgentDecision(action="continue", reply_text="What did you build?", reasoning="asked")

    page = open_page(monkeypatch, handle_message)
    page.chat_input[0].set_value("Hi").run()
    assert not page.exception
    assert [t.value for t in page.title] == ["Recruiting Chatbot"] and not page.caption
    assert not page.sidebar.children and not page.toggle and not page.expander and not page.metric
    assert abs(times[0] - datetime.now()) < timedelta(minutes=2)   # the first SMS is dated now
    config = tomllib.loads((Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml").read_text("utf-8"))
    assert config["client"]["toolbarMode"] == "minimal"   # no Deploy button, no menu
    assert config["server"]["address"] == "localhost"   # bug 23


def test_the_recruiters_view_sets_the_time_and_shows_the_action(monkeypatch):
    # streamlit run streamlit_app/streamlit_main.py -- --recruiter
    times = []

    def handle_message(session_id, text, when):
        times.append(when)
        return schemas.AgentDecision(action="schedule", reply_text="Thursday at 10?", reasoning="offered slots")

    monkeypatch.setattr(sys, "argv", ["streamlit_main.py", "--recruiter"])
    page = open_page(monkeypatch, handle_message)
    page.sidebar.date_input[0].set_value(datetime(2024, 4, 3).date())
    page.sidebar.time_input[0].set_value(datetime(2024, 4, 3, 15, 0).time())
    page.chat_input[0].set_value("Hi").run()
    assert not page.exception
    assert times == [datetime(2024, 4, 3, 15, 0)]   # a course day, for replaying the course's conversations
    assert [e.label for e in page.expander] == ["Action: schedule"]
    assert [b.label for b in page.sidebar.button] == ["New conversation"]
    assert page.sidebar.metric[0].value == "2 / 30"
    assert not page.toggle


def test_a_failed_message_is_dropped_also_when_the_user_clicks_during_the_turn(monkeypatch):
    def handle_message(session_id, text, when):
        click_during_the_turn()
        raise TimeoutError("OpenAI did not answer")

    page = open_page(monkeypatch, handle_message)
    page.chat_input[0].set_value("Hi").run()
    assert not page.exception
    assert page.session_state["messages"] == []   # the agents dropped it too, so the page does not show it as sent


def test_build_builds_the_agents_once_also_from_two_threads(monkeypatch):
    # warm_up (the UI's loading) and the first handle_message can meet in build()
    built = []

    def slow_main_agent(*advisors, booked=None, jobs=None):
        built.append(advisors)
        time.sleep(0.3)
        return SimpleNamespace()

    monkeypatch.setattr(main, "_agent", None)
    monkeypatch.setattr(main, "MainAgent", slow_main_agent)
    for name in ("ExitAdvisor", "SchedulingAdvisor", "InfoAdvisor"):
        monkeypatch.setattr(main, name, lambda memory=None: object())
    agents = []
    threads = [threading.Thread(target=lambda: agents.append(main.build())) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(built) == 1 and agents[0] is agents[1]
