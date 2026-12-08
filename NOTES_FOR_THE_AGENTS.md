# Review notes on `app/base_agent` and `app/main_agent`

These notes are for whoever maintains `app/base_agent/base_agent.py`, `app/main_agent/main_agent.py`,
`app/schemas.py`, `app/consts.py`, `app/tools/calendar_tools.py` and `app/tools/extend_calendar.py` (and their
coding assistant). They were written in a review on 3.12.2026 and updated on 8.12.2026 for `main` at `012bde0`
(PR 11, "Bug fixes on all agents"). Each note says what was seen, how it was checked, and its status:
**Done** (fixed in the code, with the test that covers it), **Open**, or **New** (found on 8.12).
The section "Fixes after PR 11" lists what this change fixes on top of `012bde0`, including two changes in
`app/main_agent/main_agent.py` that its maintainer should check.

How it was checked:
- 3.12.2026: LangChain 1.2.0 of the course, OpenAI `gpt-6-luna`, the local SQL Server `Tech` database of
  db_Tech.sql; one live conversation of three SMS through `app.main.handle_message` and the `MainAgent`.
- 7.12.2026: the evaluation notebook, run twice on the same code (60 turns each, `gpt-6-luna`), once with the
  Main Agent's prompt as it was and once with the user message before `agent_scratchpad` (note 7).
- 8.12.2026, on `012bde0`, without an API key, OpenAI or SQL Server: `python -m pytest -q` (58 pass, also with
  every non-local network connection and `pyodbc.connect` blocked: no test tried to connect), and scripts that
  build `BaseAgent` with a fake key, run `warm_up` and `SqlServerCalendar` with fake `calendar_tools` functions,
  and send SMS through the Streamlit page with fake agents. None of these sent anything to OpenAI.
- 8.12.2026, later, on `012bde0`: the evaluation notebook as it is (3 runs of the 20 test points, `gpt-6-luna`,
  6.1 minutes, $0.03): 80% in each run (7.12, before PR 11: 77%).
- 8.12.2026, the fixes after PR 11: the Streamlit app with SQL Server, on `012bde0` (11 SMS, English and Hebrew) and
  on the fixes, live checks of the real agents (`gpt-6-luna`, 3 runs per input, `book_slot` replaced by a recorder), `pytest` (65 pass) and the
  notebook: 88% (90%, 90%, 85%). These results are the ones saved in `tests/test_evals.ipynb`.

## The system did not run without these (all Done)

1. **Done. `gpt-6-luna` calls tools only with `reasoning_effort="none"`.** Without it every request with tools
   failed: `400 - Function tools with reasoning_effort are not supported for gpt-6-luna in /v1/chat/completions.`
   `BaseAgent` now builds `ChatOpenAI(..., reasoning_effort=REASONING_EFFORT.get(model))`, and `app/consts.py`
   holds `REASONING_EFFORT = {"gpt-6-luna": "none"}`, which the Advisors read too. Checked on 8.12: the request
   `BaseAgent` builds has `"reasoning_effort": "none"`.

2. **Done. LangChain 1.2 imports.** `base_agent.py` imports `AgentExecutor` and `create_openai_tools_agent` from
   `langchain_classic.agents`, and `InMemoryChatMessageHistory` from `langchain_core`. `prepare_skeleton_imports()`
   was removed from `app/advisors_common.py`.

3. **Done. Imports from the project root.** `from app.consts import ...`, `from app.base_agent.base_agent import
   BaseAgent`, `from app.schemas import ...`, `from app.tools.calendar_tools import book_slot, release_slot`.
   Checked on 8.12: `import app.main_agent.main_agent` works alone, in a new interpreter.

## Behaviour

4. **Done. The action comes from every Advisor consulted**, not only from the first tool call: a confirmed
   Scheduling result is booked and ends the turn, otherwise offered slots -> `schedule`, otherwise the Exit verdict.
   An Exit call before a confirmed slot no longer skips `book_slot`.
   Test: `test_the_action_comes_from_every_advisor_consulted_not_only_the_first` (`tests/test_main_agent.py`).
   In the notebook run of 7.12, 12 of the 14 mistakes were this case (offered times labelled `continue`). In the run
   of 8.12 on `012bde0` no mistake is of this kind: the 2 turns with `continue` where the recruiter offered times
   offered none.

5. **Done. An Advisor without a result** (`None` after a timeout or a parse error) no longer raises in
   `handle_turn`. Test: `test_an_advisor_without_a_result_does_not_stop_the_turn`.

6. **Done. `book_slot` returning False.** If the slot was taken meanwhile, the Main Agent asks the Scheduling
   Advisor again (it offers the nearest free slots) and the model writes the SMS again from that answer. A
   "thanks" after the booking is compared with `booked` first and is not booked again. Moving the interview
   releases the previous slot (`release_slot`). Tests: `test_slot_taken_meanwhile_offers_other_times_written_by_the_model`,
   `test_thanks_after_the_booking_does_not_book_again`, `test_moving_the_interview_releases_the_old_slot`.

7. **Done. Prompt order.** `BaseAgent` puts the user message before `agent_scratchpad`, as the Advisors do.
   Measured on 7.12 with the notebook (the same code, 60 turns each): with the scratchpad first, 13 of 60 replies
   were "Agent stopped due to max iterations." (10 of them in turns that offer times), up to 16 Advisor calls in a
   turn, 16.8 minutes and $0.09; with the user message first, 0 of 60, at most 2 calls, 5.8 minutes and $0.02, with
   the same accuracy (77% and 78%). If the model still stops, `handle_turn` writes the SMS again from the Advisors'
   answers, so "Agent stopped" never reaches the candidate. On `012bde0` (the notebook, 8.12): 0 of 60, at most 3
   Advisor calls in a turn. Tests: `test_user_message_comes_before_the_tool_calls_of_the_turn`,
   `test_langchain_stop_message_never_reaches_the_candidate`.

8. **Open. One turn at a time.** `handle_turn` keeps the session in `self.current_session_id`, so two turns at the
   same time (two Streamlit users) would mix sessions. `app/main.py` still runs one turn at a time with a lock, so
   nothing breaks today; it only limits the demo to one turn at a time.

9. **Done. The system prompt.** The lines are joined with newlines, "Exit Advisor" is spelled right, and the
   language rule is "Always write the SMS in the language the candidate writes in". The team chose the
   candidate's language, so `ENGLISH_ONLY` / `reply_in_english` were removed from `app/main.py` and the Info
   Advisor writes its suggested message in the candidate's language too. Checked in the app on 8.12: Hebrew SMS
   got Hebrew replies (the notebook's conversations are all in English). See also fix A below (Hebrew plural).

## The calendar (`app/tools/calendar_tools.py`, `app/tools/extend_calendar.py`)

10. **Open. Where the database is.** The default connection string is `(localdb)\MSSQLLocalDB`. A machine with
    SQL Server but without LocalDB needs `TECH_DB_CONNECTION_STRING` in `.env` (the README shows one). There is
    no cloud version: Streamlit Community Cloud has no SQL Server.

11. **Done. Public calendar functions.** `get_next_three_dates` (a TODO) was removed; `get_slots`, `last_date`,
    `add_slots` and `release_slot` replace the Scheduling Advisor's use of the private `_get_connection()`.
    Checked on 8.12: with a fake `get_slots` that returns rows as `pyodbc` does, `SqlServerCalendar` gave the
    same three slots as the SQLite calendar in 150 random searches.

12. **Changed. db_Tech.sql holds the days of 2024 only.** `app.main.warm_up()` now calls
    `SqlServerCalendar.extend()` once when the app starts: when the table ends before 30 days from today, it adds
    the days from the end of the table (today at the earliest) to 30 days from today, by the rules of db_Tech.sql,
    with `INSERT` only. Checked on 8.12 with fake `last_date` / `add_slots`: an empty table, or one that ends on
    2024-12-31, gets 828 rows (4 positions, no Saturdays or Mondays) up to today + 30. Not run on SQL Server.
    Two things to know:
    - With SQL Server off, the app fails when it starts (the UI says "The chatbot could not start"), not at the
      first booking, as it did when `SqlServerCalendar.__init__` extended the table (from the code; not run, SQL
      Server stayed off).
    - The docstring of `app/tools/extend_calendar.py` says "The app never runs this by itself", but `warm_up`
      does. Suggested: say that the app extends to 30 days when it starts, and the script is for more days.
    To undo the extension: `DELETE FROM dbo.Schedule WHERE [date] > '2024-12-31'`.

## Found on 8.12

13. **New. `BaseAgent` has no timeout.** `ChatOpenAI(model=..., temperature=..., reasoning_effort=...)` gets no
    `timeout` (checked: `request_timeout` is `None`), so a request of the Main Agent that hangs waits without a
    limit, while the Advisors' model fails after 60 seconds (`chat_model` in `app/advisors_common.py`). The notebook
    used to add a 60-second timeout at run time; it no longer does. Suggested: `timeout=60` in `BaseAgent`.

14. **New. db_Tech.sql is not in the repository.** The README tells the reader to run it, but `git ls-files` on
    `main` has no such file, so a new machine cannot build the `Tech` database from the repository alone.

## Fixes after PR 11 (8.12.2026)

Found by running the Streamlit app and the notebook on `012bde0`. Each fix was checked with the real agents
(`gpt-6-luna`, 3 runs per input, before and after) and has a test. Notebook: 80% on `012bde0`, 88% with the fixes.

**In `app/main_agent/main_agent.py`. Please check: accept, change or drop.**

- A. **Two lines in `SYSTEM_PROMPT`:**
  - "Say that a time is taken, or that no time is free, only when the Scheduling Advisor's status is "not available"
    or "no free slots"." Before it, the Main Agent wrote "no time is free" to a candidate whose answer was only
    "too early" (3 of 3 runs).
  - "The candidate's gender is unknown: in Hebrew, address them in the plural". Before it, the Hebrew replies used
    the masculine "תרצה" (3 of 3 runs).
- B. **In `handle_turn`:** a Scheduling status "not qualified" (fix 6 below) gives the action `end`. It comes after
  the `proposed_slots` check and before the Exit verdict. Without it the action is the Exit verdict, so the polite
  no could go out with `continue`.
  Test: `test_not_qualified_ends_without_booking` (`tests/test_main_agent.py`).

**In the Advisors:**

1. **`first_message` is back** (PR 11 removed it). A first SMS that does not describe work with Python gets a question
   about experience, not times. In the app the candidate writes first, and rule 2 of the Scheduling prompt ("asks for
   an interview time: sched") comes before the experience rule, so "let's have an interview tomorrow at 9" was booked
   at once (3 of 3 in English, 3 of 3 in Hebrew); with it, 6 of 6 asked about experience. The notebook cannot see
   this: there the recruiter always writes first. Tests: `test_first_message_gets_times_only_with_python_work`,
   `test_a_first_message_without_python_work_is_never_booked`.
2. **"does Monday at 3 PM work?" agrees to that time** (`agreed`), so it is booked. Notebook, conversation 3, turn 7:
   0 of 3 before, 3 of 3 after.
3. **The Info Advisor answers about the stack.** It searches 5 chunks instead of 3 (`TOP_K`), and answers a question
   about the stack, frameworks or cloud with the skills the job asks for. "Which frameworks and cloud platforms do
   you use?": 0 of 3 before, 3 of 3 after. Test: `test_info_advisor_searches_five_chunks`.
4. **The Info Advisor survives a bare `null`** from the model (once in 40 live calls): default answer, no exception.
   Test: `test_info_advisor_answers_when_the_whole_output_is_null`.
5. **Every "too early" answer carries a reason** (`TOO_EARLY`): ask one more question about experience; the calendar
   was not checked. Test: `test_too_early_tells_the_main_agent_to_ask_about_experience`.
6. **A new status, "not qualified"** (`NOT_QUALIFIED`), a decision of the team: a course alone is not experience.
   After two or more questions about experience, a candidate who never wrote Python code themselves gets a polite
   no and no times. This covers only a course, or apps that AI tools wrote or ran for them. A few months of their
   own code still gets times, as in conversation 10 of `sms_conversations.json`. Live, 3 runs each: a candidate
   whose code AI tools write, or who only did a course, was declined and never booked; a candidate with real
   experience got times or was booked. Test: `test_not_qualified_tells_the_main_agent_to_decline`.

**Known gap:** after the polite no, a candidate who keeps explaining is sometimes asked again whether they wrote the
code themselves. No interview was booked in any run.

## For the Advisors' side

- `as_tool(..., get_timestamp=...)` adds the time to the question; the Scheduling Advisor takes the same time from
  the conversation in `app/main.py`'s store, so both agree.
- The Advisors' results subclass the classes of `app/schemas.py` and only add fields with defaults (each in its
  Advisor's file); `confirmed`, `confirmed_date`, `confirmed_time` and `should_end` mean what the schemas say.
- `MainAgent(..., booked=store.booked)` gets the dict itself: the Main Agent writes the booked slot, the
  Scheduling Advisor reads it, and the UI compares it before and after a turn.
- The docstring of `AdvisorAgent` (`app/advisors_common.py`) still gives as a reason that `BaseAgent` puts the tool
  calls before the user message; since note 7 it does not. A docstring fix, not done here.
- `tests/test_evals.ipynb` on `012bde0` (8.12): 80% in each of the 3 runs, 12 mistakes. 9 were on the third turn,
  where the recruiters themselves label the same message differently. The other 3 were conversation 3, turn 7, in
  every run: "does Monday at 3 PM is good" got "Monday, April 15 at 3 PM is available. Would you like me to book
  it?" (fix 2). With the fixes: 88% (90%, 90%, 85%), 7 mistakes, all on the third turn: 6 offered times where the
  recruiter asked one more question, 1 the other way. These are the results saved in the notebook.
