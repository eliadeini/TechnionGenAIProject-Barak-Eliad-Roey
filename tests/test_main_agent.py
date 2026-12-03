"""Main Agent tests with a fake model and fake advisors. No API key, no local model.  Run:  python -m pytest -q tests"""
from datetime import datetime

from langchain_core.messages import AIMessage

from app.base_agent.base_agent import BaseAgent
from app.exit_advisor.exit_advisor import ExitAdvisor
from app.main_agent.main_agent import FALLBACK, TIME, MainAgent
from app.schemas import Action, InfoAdvisorResult, SchedulingAdvisorResult
from tests.fakes import FakeLLM

NOW = datetime(2024, 4, 3, 15, 12)
SLOTS = SchedulingAdvisorResult(decision="Sched", status="offer", proposed_slots=["2024-04-04 09:00", "2024-04-04 10:00"],
                                reply_text="Thursday, April 4 at 9 AM or 10 AM")
AGREED = SchedulingAdvisorResult(decision="Sched", status="agreed", confirmed=True, proposed_slots=["2024-04-05 10:00"],
                                 reply_text="Friday, April 5 at 10 AM")
TOO_EARLY = SchedulingAdvisorResult(decision="Don't Sched", status="too early")
WANTS_TO_STOP = SchedulingAdvisorResult(decision="Don't Sched", status="wants to stop")
CONFIRM = "Confirmed for Friday, April 5 at 10 AM."


def call(name):
    """The Main Agent's LLM calls an advisor tool (as_tool: one `question` argument)."""
    args = {"reason": "test"} if name == "request_human" else {"question": "test"}
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])


def final(text="ok"):
    """The Main Agent's LLM answers with the SMS."""
    return AIMessage(content=text)


class FakeAdvisor(BaseAgent):
    """A BaseAgent without a model: the tests set what it answers."""

    def __init__(self):
        super().__init__(tools=[], system_prompt="fake", use_memory=False, llm=FakeLLM(answers=[]))
        self.memory = None


class FakeInfo(FakeAdvisor):
    def __init__(self):
        super().__init__()
        self.seen = []

    def ask(self, question, session_id="default"):
        return self.consult(session_id, lambda: self.answer(self.memory.turns(session_id)))

    def answer(self, conversation):
        self.seen.append(list(conversation))
        return InfoAdvisorResult(reply_text="SQL is required. Have you used it?", decision="info_needed", found=True, sources=["chunk"])


class FakeScheduling(FakeAdvisor):
    def __init__(self, result, free=True):
        super().__init__()
        self.result, self.free, self.booked, self.calls = result, free, [], 0

    def ask(self, question, session_id="default"):
        return self.consult(session_id, lambda: self.propose_slots(self.memory.turns(session_id), self.memory.booked.get(session_id)))

    def propose_slots(self, conversation, booked=None):
        self.calls += 1
        return self.result

    def find_slots(self, now, days=(), hours=()):
        return SLOTS

    def book(self, slot):
        if self.free:
            self.booked.append(slot)
        return self.free

    def release(self, slot):
        self.booked.remove(slot)


class FakeExit(ExitAdvisor):
    def __init__(self, label):
        super().__init__(predict=lambda text: label)
        self.calls = 0

    def evaluate(self, conversation):
        self.calls += 1
        return super().evaluate(conversation)


def agent(answers, exit_label="Stay", scheduling=SLOTS, free=True):
    scheduling = scheduling if isinstance(scheduling, FakeScheduling) else FakeScheduling(scheduling, free)
    return MainAgent(FakeExit(exit_label), scheduling, FakeInfo(), llm=FakeLLM(answers=answers))


def run(answers, exit_label="Stay", scheduling=SLOTS, text="hello", free=True, dry_run=False):
    main = agent(answers, exit_label, scheduling, free)
    return main, main.handle_turn("s", text, NOW, dry_run=dry_run)


# ---------- the advisors as tools, and their structured verdicts ----------

def test_every_advisor_is_a_tool_with_a_question():
    main = agent([])
    tools = {t.name: t for t in main.tools}
    for name in ("ask_knowledge_base", "schedule_appointment", "decide_whether_to_finish_conversation"):
        assert list(tools[name].args) == ["question"]


def test_the_action_follows_the_advisors_verdicts():
    # confirmed -> end, offer -> schedule, should_end -> end, nothing -> continue
    _, decision = run([call("schedule_appointment"), final(CONFIRM)], scheduling=AGREED)
    assert decision.action == Action.END
    _, decision = run([call("schedule_appointment"), final(f"Could you meet on {SLOTS.reply_text}?")])
    assert decision.action == Action.SCHEDULE
    _, decision = run([call("decide_whether_to_finish_conversation"), final("Good luck!")], exit_label="End")
    assert decision.action == Action.END
    _, decision = run([final("Hi! How many years of Python?")])
    assert decision.action == Action.CONTINUE


def test_advisor_results_are_stashed_per_session():
    main, _ = run([call("schedule_appointment"), final(f"Could you meet on {SLOTS.reply_text}?")])
    assert main.scheduling_advisor.get_last_result("s") == SLOTS and main.scheduling_advisor.get_last_result("other") is None


# ---------- the advisors get the whole conversation ----------

def test_question_goes_to_the_info_advisor_with_the_whole_conversation():
    main = agent([final("Hi! How many years of Python?"),
                  call("ask_knowledge_base"), final("SQL is required. Have you used it?")])
    main.handle_turn("s1", "Hi, I saw the ad", NOW)
    decision = main.handle_turn("s1", "Four years. Do I need SQL?", NOW)
    assert decision.action == Action.CONTINUE and decision.consulted == ["info"]
    assert [t["speaker"] for t in main.info_advisor.seen[0]] == ["candidate", "recruiter", "candidate"]
    assert len(main.conversations["s1"]) == 4


def test_two_sessions_do_not_mix():
    main = agent([final("Hi A, how many years?"), final("Hi B, how many years?")])
    main.handle_turn("a", "I am A", NOW)
    main.handle_turn("b", "I am B", NOW)
    assert [t["text"] for t in main.conversations["a"]] == ["I am A", "Hi A, how many years?"]
    assert [m.content for m in main.store["b"].messages] == ["I am B", "Hi B, how many years?"]


def test_the_advisors_share_the_memory_of_the_main_agent():
    main = agent([])
    assert main.info_advisor.memory is main.memory is main.scheduling_advisor.memory is main.exit_advisor.memory


# ---------- booking ----------

def test_agreed_time_with_a_question_is_not_booked_yet():
    asked = AGREED.model_copy(update={"question": True})   # the Scheduling Advisor saw a question next to the time
    reply = "The recruiter will share the address. Shall I book Friday, April 5 at 10 AM for you?"
    main, decision = run([call("schedule_appointment"), final(reply)], scheduling=asked,
                         text="Friday at 10 works, what's the office address?")
    assert decision.action == Action.CONTINUE and decision.booked_slot is None and not decision.needs_human
    assert main.scheduling_advisor.booked == []


def test_times_of_the_last_sms_can_be_repeated():
    main = agent([call("schedule_appointment"), final("Shall I book Friday, April 5 at 10 AM for you?"),
                  final("A recruiter will confirm the address. Shall I book Friday, April 5 at 10 AM for you?")],
                 scheduling=AGREED.model_copy(update={"question": True}))
    first = main.handle_turn("s", "Friday at 10 works, where is the office?", NOW)
    assert first.action == Action.CONTINUE and not first.needs_human
    decision = main.handle_turn("s", "Is it on Main St?", NOW)   # no advisor: the time is the one the bot already sent
    assert decision.action == Action.CONTINUE and not decision.needs_human and "Friday, April 5" in decision.reply_text


def test_agreed_slot_is_booked_and_remembered():
    main, decision = run([call("schedule_appointment"), final(CONFIRM)], scheduling=AGREED, text="Friday at 10 works")
    assert decision.action == Action.END and decision.booked_slot == "2024-04-05 10:00"
    assert main.scheduling_advisor.booked == ["2024-04-05 10:00"] and main.booked["s"] == "2024-04-05 10:00"
    assert [t["text"] for t in main.conversations["s"]] == ["Friday at 10 works", CONFIRM]


def test_exit_advisor_is_not_asked_when_the_interview_is_set():
    main, _ = run([call("schedule_appointment"), final(CONFIRM)], scheduling=AGREED)
    assert main.exit_advisor.calls == 0


def test_dry_run_does_not_book():
    main, decision = run([call("schedule_appointment"), final(CONFIRM)], scheduling=AGREED, dry_run=True)
    assert decision.booked_slot and main.scheduling_advisor.booked == []


def test_slot_that_was_taken_meanwhile_gets_other_options():
    _, decision = run([call("schedule_appointment"), final(CONFIRM)], scheduling=AGREED, free=False)
    assert decision.action == Action.SCHEDULE and SLOTS.reply_text in decision.reply_text and decision.booked_slot is None


def test_a_slot_this_candidate_booked_is_confirmed_not_booked_again():
    main = agent([call("schedule_appointment"), final(CONFIRM), call("schedule_appointment"), final(CONFIRM)],
                 scheduling=AGREED)
    main.handle_turn("s1", "Friday at 10 works", NOW)
    decision = main.handle_turn("s1", "Yes, that works for me", NOW)
    assert decision.action == Action.END and decision.booked_slot == "2024-04-05 10:00"
    assert main.scheduling_advisor.booked == ["2024-04-05 10:00"]   # booked once


def test_moving_the_interview_frees_the_old_slot():
    main = agent([call("schedule_appointment"), final(CONFIRM),
                  call("schedule_appointment"), final("Confirmed for Thursday, April 4 at 1 PM.")], scheduling=AGREED)
    main.handle_turn("s", "Friday at 10 works", NOW)
    main.scheduling_advisor.result = AGREED.model_copy(update={"proposed_slots": ["2024-04-04 13:00"],
                                                              "reply_text": "Thursday, April 4 at 1 PM"})
    decision = main.handle_turn("s", "Sorry, can we move it to Thursday at 1 PM?", NOW)
    assert decision.booked_slot == "2024-04-04 13:00" and main.scheduling_advisor.booked == ["2024-04-04 13:00"]
    assert main.booked["s"] == "2024-04-04 13:00"


def test_an_advisor_that_fails_is_no_answer_and_the_turn_goes_on():
    main = agent([call("ask_knowledge_base"), final("Thanks! What have you built with Python?")])
    main.info_advisor.answer = lambda conversation: 1 / 0   # e.g. a timeout of the advisor's model
    decision = main.handle_turn("s", "Do I need SQL?", NOW)
    assert decision.action == Action.CONTINUE and "info: no answer" in decision.reasoning


def test_a_failed_turn_leaves_no_message_in_the_memory():
    main = agent([])   # the Main Agent's LLM has no answer: its call fails
    try:
        main.handle_turn("s", "hello", NOW)
    except IndexError:
        pass
    assert main.conversations["s"] == []


# ---------- when to end: checked in code ----------

def test_goodbye_needs_the_exit_advisor():
    main, decision = run([call("decide_whether_to_finish_conversation"), final("Good luck!")], exit_label="End",
                         text="I took another job")
    assert decision.action == Action.END and main.exit_advisor.calls == 1


def test_exit_advisor_stops_a_wrong_goodbye():
    # the Main Agent says goodbye, the Exit Advisor says Stay, and the Main Agent gets a second attempt
    answers = [call("schedule_appointment"), final("Bye!"),
               call("schedule_appointment"), final("What have you built with Python?")]
    main, decision = run(answers, scheduling=WANTS_TO_STOP)
    assert decision.action == Action.CONTINUE and decision.reply_text == "What have you built with Python?"
    assert "not the time to end" in main.llm.seen[2][-1].content
    assert main.exit_advisor.calls == 1 and main.scheduling_advisor.calls == 1   # every advisor is asked once


def test_exit_advisor_stops_a_wrong_follow_up():
    _, decision = run([final("What have you built?"), final("Good luck!")], exit_label="End",
                      text="Please remove me from your list")
    assert decision.action == Action.END and decision.reply_text == "Good luck!"


def test_goodbye_that_is_wrong_twice_goes_to_a_human():
    main, decision = run([final("Bye"), final("Bye")], text="Maybe later")
    assert decision.action == Action.CONTINUE and decision.needs_human and decision.reply_text == FALLBACK
    assert decision.consulted == ["exit"]


def test_no_advisor_fits_so_the_exit_advisor_is_asked():
    main, decision = run([final("Hi! How are you?")])
    assert decision.reply_text == "Hi! How are you?" and main.exit_advisor.calls == 1


def test_exit_advisor_is_not_asked_when_the_answer_is_already_known():
    # an open question, and a candidate who is still talking about experience: Stay
    main, _ = run([call("ask_knowledge_base"), final("SQL and NoSQL. Which have you used?")], exit_label="End")
    assert main.exit_advisor.calls == 0
    main, _ = run([call("schedule_appointment"), final("Go on, what did you build?")], exit_label="End", scheduling=TOO_EARLY)
    assert main.exit_advisor.calls == 0


def test_a_candidate_who_did_not_ask_to_stop_is_not_dropped():
    # "42" after the times were offered: the Scheduling Advisor sees no wish to stop ("too early"), so an End of
    # the Exit Advisor that the Main Agent asked does not end the conversation, and the goodbye gets a second try
    answers = [call("schedule_appointment"), call("decide_whether_to_finish_conversation"), final("Best of luck!"),
               final("What have you built with Python?")]
    main = agent(answers, exit_label="End", scheduling=TOO_EARLY)
    main.load_conversation("s", [{"speaker": "candidate", "text": "7 years"},
                                 {"speaker": "recruiter", "text": f"Could you meet on {SLOTS.reply_text}?"}])
    decision = main.handle_turn("s", "42", NOW)
    assert decision.action == Action.CONTINUE and decision.reply_text == "What have you built with Python?"
    assert main.exit_advisor.calls == 1


def test_an_opt_out_in_the_first_sms_ends():
    # on the first SMS "too early" comes from a question about experience only, so the Exit Advisor decides
    answers = [call("schedule_appointment"), call("decide_whether_to_finish_conversation"), final("Understood, good luck!")]
    _, decision = run(answers, exit_label="End", scheduling=TOO_EARLY, text="I took another job, do not text me")
    assert decision.action == Action.END and decision.reply_text == "Understood, good luck!"


def test_end_needs_only_one_proof():
    # the calendar confirmed the time, so a mistake of the Exit Advisor does not cancel the interview
    _, decision = run([call("schedule_appointment"), call("decide_whether_to_finish_conversation"), final(CONFIRM)],
                      scheduling=AGREED)
    assert decision.booked_slot == "2024-04-05 10:00"
    # the candidate also asked a question, but does not want to continue
    goodbye = final("We got your details from your application. Good luck!")
    _, decision = run([call("ask_knowledge_base"), call("decide_whether_to_finish_conversation"), goodbye], exit_label="End")
    assert decision.action == Action.END


def test_stop_comes_before_an_open_question():
    goodbye = final("Sorry, we will not write again.")
    main, decision = run([call("schedule_appointment"), call("ask_knowledge_base"), goodbye], exit_label="End",
                         scheduling=WANTS_TO_STOP)
    assert decision.action == Action.END and main.exit_advisor.calls == 1


def test_time_that_is_not_free_is_not_the_end():
    # the Exit Advisor returns End because the candidate named a time, but SQL shows that it is not free
    offer = final(f"Could you meet on {SLOTS.reply_text}?")
    taken = SLOTS.model_copy(update={"status": "not available"})
    _, decision = run([call("decide_whether_to_finish_conversation"), call("schedule_appointment"), offer], exit_label="End",
                      scheduling=taken)
    assert decision.action == Action.SCHEDULE


def test_open_question_comes_before_the_end():
    answers = [call("ask_knowledge_base"), call("schedule_appointment"), final(CONFIRM),
               final("SQL and NoSQL. Shall I confirm Friday, April 5 at 10 AM?")]
    main, decision = run(answers, scheduling=AGREED)
    assert decision.action == Action.CONTINUE and main.exit_advisor.calls == 0 and main.scheduling_advisor.booked == []


def test_advisor_that_failed_is_not_a_proof_to_end():
    answers = [call("schedule_appointment"), call("decide_whether_to_finish_conversation"), final("Bye!"),
               final("A recruiter will check the times. What else would you like to know?")]
    _, decision = run(answers, exit_label="End", scheduling=SchedulingAdvisorResult())
    assert decision.action == Action.CONTINUE and decision.booked_slot is None


def test_an_advisor_that_raises_is_not_a_proof_to_end():
    # the calendar call fails (consult() stashes None) while the Exit Advisor says End: no goodbye, nothing booked
    main = agent([call("schedule_appointment"), call("decide_whether_to_finish_conversation"), final("Great, good luck!"),
                  final("Which time suits you?")], exit_label="End", scheduling=AGREED)
    main.scheduling_advisor.propose_slots = lambda *a: 1 / 0
    decision = main.handle_turn("s", "Thursday at 10 works", NOW)
    assert decision.action == Action.CONTINUE and decision.booked_slot is None and "scheduling: no answer" in decision.reasoning
    # the local Exit model fails (it did not load): the conversation goes on, the turn does not crash
    main = agent([final("Hi! How are you?")])
    main.exit_advisor.evaluate = lambda conversation: 1 / 0
    decision = main.handle_turn("s", "hello", NOW)
    assert decision.action == Action.CONTINUE and "exit: no answer" in decision.reasoning


def test_hand_off_to_a_human():
    answers = [call("request_human"), final("Sorry about that. A recruiter will get back to you.")]
    main, decision = run(answers, exit_label="End", text="I want to talk to a person")
    assert decision.action == Action.CONTINUE and decision.needs_human and decision.reply_text.startswith("Sorry")
    assert main.exit_advisor.calls == 0   # the Exit Advisor does not stop a hand-off
    assert decision.reasoning.endswith("a recruiter takes over: test")   # the reason the LLM gave


def test_after_a_hand_off_the_bot_stays_silent():
    answers = [call("request_human"), final("Sorry about that. A recruiter will get back to you.")]
    main, _ = run(answers, exit_label="End", text="I want to talk to a person")
    decision = main.handle_turn("s", "Who is a recruiter?", NOW)   # the fake LLM has no answers left: it is not called
    assert decision.reply_text == "" and decision.needs_human and decision.consulted == []
    assert main.memory.turns("s")[-1]["text"] == "Who is a recruiter?"   # the message waits for the recruiter


# ---------- times come from the calendar ----------

def test_times_must_come_from_the_calendar():
    answers = [call("schedule_appointment"), final("Monday at 8 AM?"), final(f"Could you meet on {SLOTS.reply_text}?")]
    main, decision = run(answers)
    assert SLOTS.reply_text in decision.reply_text
    assert SLOTS.reply_text in main.llm.seen[2][-1].content   # the note gave the exact text


def test_time_that_the_calendar_did_not_confirm_is_not_sent():
    # the candidate named a time, and the Main Agent did not consult the Scheduling Advisor
    answers = [call("decide_whether_to_finish_conversation"), final("See you on Monday!"),
               call("schedule_appointment"), final(CONFIRM)]
    main, decision = run(answers, exit_label="End", scheduling=AGREED)
    assert decision.booked_slot == "2024-04-05 10:00"
    assert "did not confirm this time" in main.llm.seen[2][-1].content


def test_offer_without_the_times_is_stopped():
    _, decision = run([call("schedule_appointment"), final("When are you free?"), final("When are you free?")])
    assert decision.needs_human and decision.reply_text == FALLBACK


def test_time_in_an_sms():
    assert all(TIME.search(text) for text in ["at 3 PM", "3pm", "10 a.m.", "15:00", "at noon", "3 o'clock", "on Monday"])
    assert not any(TIME.search(text) for text in ["3 years", "24/7", "10 amazing projects", "Good afternoon", "Have a nice day"])


def test_narrow_space_in_the_hour_is_not_a_mistake():
    _, decision = run([call("schedule_appointment"), final("Confirmed for Friday, April 5 at 10 AM.")], scheduling=AGREED)
    assert decision.booked_slot == "2024-04-05 10:00"


# ---------- a second try, then a human ----------

def test_two_failures_go_to_a_human():
    _, decision = run([final(""), final("")])
    assert decision.needs_human and decision.reply_text == FALLBACK


def test_one_more_try_with_a_note_fixes_the_answer_and_keeps_the_memory_clean():
    main, decision = run([final(""), final("Hi! How many years of Python?")], text="Hello")
    assert decision.reply_text == "Hi! How many years of Python?" and not decision.needs_human
    assert [m.content for m in main.store["s"].messages] == ["Hello", "Hi! How many years of Python?"]


def test_loop_is_limited_and_the_advisor_runs_once():
    main, decision = run([call("ask_knowledge_base")] * 10)   # the model never finishes, also not on the second try
    assert decision.needs_human and decision.reply_text == FALLBACK
    assert len(main.info_advisor.seen) == 1
    # an END turn: only the check of LangChain's stop text keeps it out of the SMS
    _, decision = run([call("decide_whether_to_finish_conversation")] * 10, exit_label="End")
    assert decision.reply_text == FALLBACK and decision.needs_human


def test_many_tool_calls_in_a_valid_turn_are_not_a_stop():
    # five tool calls in one completion, then the SMS: a count of the steps (5 = max_iterations) took this for a stop
    many = AIMessage(content="", tool_calls=[{"name": "ask_knowledge_base", "args": {"question": "test"}, "id": f"call_{i}"}
                                             for i in range(5)])
    _, decision = run([many, final("SQL is required. Have you used it?")], text="Do I need SQL?")
    assert decision.reply_text == "SQL is required. Have you used it?" and not decision.needs_human
