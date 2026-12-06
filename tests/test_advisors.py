"""Tests of the three Advisors, the calendar search and the RAG. No API key, no internet, no SQL Server.
Run:  python -m pytest -q"""
import json
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app import schemas
from app.advisors_common import BaseAgent
from app.embedding import embedding
from app.exit_advisor import exit_advisor as exit_module
from app.exit_advisor.exit_advisor import INSTRUCTIONS, ExitAdvisor, predict
from app.fine_tuning import fine_tune
from app.info_advisor.info_advisor import InfoAdvisor, InfoAdvisorResult, retrieve
from app.main import ConversationStore
from app.scheduling_advisor.scheduling_advisor import (ScheduleDB, SchedulingAdvisor, SchedulingAdvisorResult, list_dates,
                                                       slots_text)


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


@pytest.fixture
def db(tmp_path):
    db = ScheduleDB(tmp_path / "tech.db")   # the calendar is created in the first run
    yield db
    db.engine.dispose()


@pytest.fixture
def calendar():
    db = ScheduleDB()
    db.create(all_free=True)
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
    slots = search(db, ["2024-04-08"], ["15:00"])   # there are no Mondays
    assert {s[:10] for s in slots} == {"2024-04-09"} and slots[0] == "2024-04-09 15:00"


def test_refused_day_and_refused_hour(db):
    first = search(db, ["2024-04-04"], ["09:00"])[0]
    assert first not in search(db, ["2024-04-04"], ["09:00"], refused=[first])
    assert not any(s.startswith("2024-04-04") for s in search(db, ["2024-04-04"], ["09:00"], refused=["2024-04-04"]))


def test_nothing_is_found_after_the_end_of_the_calendar(db):
    assert search(db, ["2025-06-01"], ["10:00"]) == []
    assert search(db, ["next Friday"], ["morning"]) == []   # not a date and not an hour


def test_slot_cannot_be_booked_twice_until_it_is_released(db):
    slot = search(db, ["2024-04-04"], ["09:00"])[0]
    assert db.book(slot) is True
    assert db.book(slot) is False
    db.release(slot)   # the candidate moved the interview
    assert db.book(slot) is True


# ---------- Scheduling Advisor ----------

def advise(db, answer, booked=None):
    llm = fake_llm(answer)
    conversation = [{"speaker": "candidate", "text": "Friday at 10?", "timestamp_utc": "2024-04-03T15:12:00Z"}]
    advice = SchedulingAdvisor(llm, db).propose_slots(conversation, booked)
    assert len(llm.seen) == 1   # one call to the model is enough
    return advice, llm


def test_first_message_gets_times_only_with_python_work(db):
    first = [{"speaker": "candidate", "text": "Hi, let's have an interview tomorrow at 9AM", "timestamp_utc": "2024-04-03T15:12:00Z"}]
    assert SchedulingAdvisor(fake_llm(AIMessage(content="No")), db).first_message(first).status == "too early"
    assert SchedulingAdvisor(fake_llm(AIMessage(content="yes")), db).first_message(first) is None
    answered = [{"speaker": "recruiter", "text": "What have you built with Python?"}] + first
    assert SchedulingAdvisor(fake_llm(), db).first_message(answered) is None   # not the first message: no question


@pytest.mark.parametrize("question", [False, True])   # True: "the first one works, what's the office address?"
def test_agreed_time_is_validated_by_sql(db, question):
    free = search(db, ["2024-04-05"], ["10:00"])[0]
    advice, _ = advise(db, call("sched", reason="", agreed=True, days=[free[:10]], hours=[free[11:]], question=question))
    assert advice.status == "agreed" and advice.proposed_slots == [free] and advice.question == question


@pytest.mark.parametrize("args, status", [
    ({"agreed": False, "days": ["2024-04-12"]}, "offer"),
    ({"agreed": False, "days": ["2024-04-08"]}, "not available"),                     # there are no Mondays
    ({"agreed": True, "days": ["2024-04-08"], "hours": ["15:00"]}, "not available"),  # an agreed time that is taken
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
    assert db.book(slot)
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


def test_dont_sched(db):
    advice, _ = advise(db, call("dont_sched", reason="open question"))
    assert advice == SchedulingAdvisorResult(decision="Don't Sched", status="open question")


def test_the_model_gets_the_time_of_the_conversation(db):
    _, llm = advise(db, call("dont_sched", reason="too early"))
    system_prompt = llm.seen[0][0].content
    assert "Wednesday 2024-04-03 15:12" in system_prompt
    assert "Friday 2024-04-12 (next week)" in system_prompt


def test_no_free_slots(db):
    assert SchedulingAdvisor(None, db).find_slots(datetime(2024, 12, 31, 18, 0)).status == "no free slots"


def test_agreed_slot_is_confirmed_with_its_date_and_time(db):
    advisor = SchedulingAdvisor(fake_llm(), db)
    result = advisor.find_slots(NOW, ["2024-04-04"], ["10:00"], agreed=True)
    assert result.confirmed and result.status == "agreed"
    assert (result.confirmed_date, result.confirmed_time) == (datetime(2024, 4, 4).date(), datetime(2024, 4, 4, 10).time())
    offer = advisor.find_slots(NOW, ["2024-04-05"], ["09:00", "12:00"])
    assert not offer.confirmed and offer.confirmed_date is None


def test_bare_number_outside_clock_range_is_never_confirmed(calendar):
    choice = call("sched", reason="Chose noon", agreed=True, days=["2024-04-04"], hours=["12:00"])
    scheduling = SchedulingAdvisor(fake_llm(choice, choice), calendar)
    history = [{"speaker": "candidate", "text": "Seven years of Python.", "timestamp_utc": "2024-04-03T15:00:00Z"},
               {"speaker": "recruiter", "text": "Could you meet on Thursday, April 4 at 11 AM or 12 PM?",
                "timestamp_utc": "2024-04-03T15:05:00Z"}]
    for text, confirmed in (("42", False), ("12", True)):
        turn = {"speaker": "candidate", "text": text, "timestamp_utc": "2024-04-03T15:12:00Z"}
        assert scheduling.propose_slots(history + [turn]).confirmed == confirmed


def test_the_week_starts_on_sunday():
    lines = list_dates(NOW).split("\n")
    assert lines[0] == "Wednesday 2024-04-03 (today, this week)"
    assert lines[3] == "Saturday 2024-04-06 (this week)"
    assert lines[4] == "Sunday 2024-04-07 (next week)"
    assert lines[-1] == "Tuesday 2024-05-07 (in 5 weeks)"


def test_slots_text():
    assert slots_text(["2024-04-04 14:00", "2024-04-04 09:00"]) == "Thursday, April 4 at 9 AM or 2 PM"
    assert slots_text(["2024-04-04 12:00", "2024-04-05 09:00"]) == "Thursday, April 4 at 12 PM, or Friday, April 5 at 9 AM"
    assert slots_text(["2024-04-04 09:00", "2024-04-04 10:00", "2024-04-04 14:00"]) == "Thursday, April 4 at 9 AM, 10 AM or 2 PM"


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


def test_collection_uses_cosine_and_returns_closest(tmp_path, monkeypatch):
    chunks = ["We use SQL databases", "Strong Python skills", "Salary is discussed in the interview"]
    monkeypatch.setattr(embedding, "SPLITTER", SimpleNamespace(split_text=lambda text: chunks))
    store = embedding.build_store(chroma_dir=tmp_path, embeddings=FakeEmbeddings())
    assert store._collection.configuration_json["hnsw"]["space"] == "cosine"
    assert len(store.get()["ids"]) == 3
    embedding.build_store(chroma_dir=tmp_path, embeddings=FakeEmbeddings())
    assert len(store.get()["ids"]) == 3   # a second build does not add the chunks again
    (best, distance), *_ = retrieve("Do I need SQL?", k=2, store=store)
    assert best == "We use SQL databases" and 0 <= distance < 0.1


def test_search_before_the_offline_embedding_says_what_to_run(tmp_path):
    with pytest.raises(RuntimeError, match="python -m app.embedding.embedding"):
        retrieve("Do I need SQL?", store=embedding.open_store(tmp_path, FakeEmbeddings()))


def test_answer_calls_the_search_tool_and_keeps_the_sources():
    llm = fake_llm(call("search_position_and_company", query="SQL"),
                   AIMessage(content='{"decision": "info_needed", "found": true, "answer": "SQL is required", '
                                     '"next_message": "Yes, SQL is required. Have you used it?"}'))
    advisor = InfoAdvisor(llm=llm, retriever=lambda q, k: [("We use SQL databases", 0.02)])
    result = advisor.answer([{"speaker": "recruiter", "text": "How many years of Python?"},
                             {"speaker": "candidate", "text": "Four. Do I need SQL?"}])
    assert isinstance(result, InfoAdvisorResult)
    assert result.decision == "info_needed" and result.found
    assert result.reply_text.startswith("Yes, SQL")
    assert "We use SQL databases" in result.sources[0]


def test_info_advisor_parses_a_string_false_as_false():
    llm = fake_llm(call("search_position_and_company", query="on-call"),
                   AIMessage(content='{"decision": "info_needed", "found": "false", "answer": "", '
                                     '"next_message": "The recruiter can answer that. Anything else?"}'))
    advisor = InfoAdvisor(llm=llm, retriever=lambda query, k: [("We develop software in Python.", 0.1)])
    result = advisor.answer("Candidate: Is there an on-call rotation?")
    assert result.decision == "info_needed" and result.found is False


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
    monkeypatch.setattr(exit_module, "load_pipeline", lambda adapter_dir: loads.append(adapter_dir) or "pipe")
    monkeypatch.setattr(exit_module, "predict", lambda pipe, text: "Stay")
    advisor = ExitAdvisor()
    advisor.load_model()
    assert advisor.predict_text("Candidate: hi") == "Stay" and len(loads) == 1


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
