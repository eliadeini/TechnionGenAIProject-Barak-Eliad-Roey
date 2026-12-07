# Review notes on `app/base_agent` and `app/main_agent`

These notes are for whoever maintains `app/base_agent/base_agent.py`, `app/main_agent/main_agent.py`,
`app/schemas.py`, `app/consts.py` and `app/tools/calendar_tools.py` (and their coding assistant). On this
branch those files are exactly as on `main` (11e5144): the Advisors, `app/main.py` and the UI were fitted to
them. Each note says what was seen, how it was checked, and a suggested change. The suggestions are proposals:
nothing here was applied to those files.

How it was checked (3.12.2026, LangChain 1.2.0 of the course, OpenAI `gpt-6-luna`, the local SQL Server `Tech`
database of db_Tech.sql):
- `python -m pytest -q`: 40 tests of the Advisors pass (no API key, no SQL Server).
- One live conversation of three SMS through `app.main.handle_message` and the `MainAgent` of `main`, with two
  changes made only inside the test script: note 1 applied at run time, and `book_slot` recorded instead of
  writing to the database. The Exit Advisor got a stand-in classifier in that run (the local model was not loaded).

## Blocking: the system does not run without these

1. **`gpt-6-luna` cannot call tools with the model `BaseAgent` builds.** `ChatOpenAI(model=model, temperature=temperature)`
   sends no `reasoning_effort`, and every request with tools fails:
   `400 - Function tools with reasoning_effort are not supported for gpt-6-luna in /v1/chat/completions. To use
   function tools, use /v1/responses or set reasoning_effort to 'none'.` With `reasoning_effort="none"` the same
   call returns the tool call. Suggested: `ChatOpenAI(model=model, temperature=temperature, reasoning_effort="none")`
   for gpt-6-luna (the Advisors do this in `app/advisors_common.py: chat_model`).

2. **The imports of `base_agent.py` are LangChain 0.3 names.** On the course's LangChain 1.2 (`requirements.txt`):
   - `from langchain.agents import create_openai_tools_agent, AgentExecutor` -> ImportError.
     Now: `from langchain_classic.agents import create_openai_tools_agent, AgentExecutor`.
   - `from langchain.memory import ChatMessageHistory` -> ModuleNotFoundError.
     Now: `from langchain_core.chat_history import InMemoryChatMessageHistory` (langchain-community's
     `ChatMessageHistory` is this class), and `InMemoryChatMessageHistory()` in `_get_history`.
   Until then, `prepare_skeleton_imports()` in `app/advisors_common.py` gives the old names the new objects at
   run time; it can be deleted once the imports are updated.

3. **Top-level imports need `app/` and `app/base_agent/` on `sys.path`.** `from consts import`, `from base_agent
   import BaseAgent`, `from schemas import`, `from tools.calendar_tools import` work only from inside those
   folders. From the project root (Streamlit, pytest, `python -m app.main`) they fail, and `app/base_agent/__init__.py`
   does not export `BaseAgent` (its docstring is also the Exit Advisor's). `prepare_skeleton_imports()` adds the
   two folders to `sys.path` for now. Suggested: `from app.consts import ...`, `from app.base_agent.base_agent import
   BaseAgent`, `from app.schemas import ...`, `from app.tools.calendar_tools import book_slot`. Side effect today:
   `schemas` and `app.schemas` are two module objects, so `isinstance` across them is False (the code here
   compares values, not classes, for that reason).

## Behaviour

4. **The action comes from the first tool call only** (`intermediate_steps[0][0].tool`). In the live run the first
   SMS ("4 years of Python, Django APIs at work") made the model consult all three Advisors; the reply offered
   three free slots, but the action was `continue`, because the first tool call was not the Scheduling Advisor. In
   sms_conversations.json a turn that offers times is `schedule`. The booking depends on it too: with a fake model
   that consulted the Exit Advisor (end) and then the Scheduling Advisor (a confirmed slot) in one turn, `book_slot`
   was not called, while `app/main.py` kept the slot as this candidate's and the UI showed it as booked.
   Suggested: look at every step, e.g. a confirmed Scheduling result -> end, any Scheduling result -> schedule,
   else the Exit verdict.

5. **`result.confirmed` / `result.should_end` when the Advisor gave no result.** An Advisor stashes `None` when it
   fails (a timeout, a parse error) so the turn can go on; `handle_turn` then raises AttributeError. Suggested:
   `if result is not None and result.confirmed`.

6. **`book_slot` returns False when the slot was taken meanwhile, and the return value is ignored.** The reply has
   already confirmed the time and the action is `end`. Suggested: if it returns False, consult the Scheduling
   Advisor again (the slot is no longer free, so it offers the nearest ones) or say that the time was just taken.
   It is also False when the candidate thanks after the booking: the Scheduling Advisor confirms the slot again
   (it is still theirs: `ConversationStore.booked` in `app/main.py`), so compare with that slot first.

7. **Prompt order.** `BaseAgent` puts `agent_scratchpad` before the user message. The Advisors use the user message
   first (`AdvisorAgent` in `app/advisors_common.py`): with the scratchpad first, an earlier version of this
   project saw the model call the same tool again in the same turn. Measured for the MainAgent on 3.12 (gpt-6-luna,
   note 1 applied at run time, the booking turn: the candidate accepts the first offered slot): with the scratchpad
   first, 3 of 4 runs booked the slot and then sent the candidate "Agent stopped due to max iterations."; with the
   user message first (the same prompt object, the two placeholders swapped at run time), 0 of 3. A small sample, but
   the failure is visible to the candidate. Suggested: `messages += [("user", "{input}"), MessagesPlaceholder(variable_name="agent_scratchpad")]`.

8. **One turn at a time.** `handle_turn` keeps the session in `self.current_session_id`, so two turns at the same
   time (two Streamlit users) would mix sessions. `app/main.py` runs one turn at a time with a lock.

9. **The system prompt.** The strings are joined without spaces or newlines ("...at the company.People that...",
   "...help you:1. Info Advisor..."), and "Exist Advisor" should be "Exit Advisor". It also has no rule on the
   language: a candidate who writes in Hebrew gets the answer in Hebrew. Until the prompt has one, `app/main.py`
   adds `ENGLISH_ONLY` after the candidate's SMS in the user message (`reply_in_english`). At the end of this system
   prompt the model did not follow it (3 of 3 answers to a Hebrew SMS in Hebrew).

## The calendar (`app/tools/calendar_tools.py`)

10. **Where the database is.** The default connection string is `(localdb)\MSSQLLocalDB`. A machine with SQL Server
    but without LocalDB needs `TECH_DB_CONNECTION_STRING` in `.env` (the README shows one). Streamlit Community
    Cloud has no SQL Server, so this version cannot be deployed there as it is.

11. **`get_next_three_dates` is still a TODO**, and the Scheduling Advisor does not need it: it reads `dbo.Schedule`
    through `calendar_tools._get_connection()` (the same database `book_slot` writes) and ranks the slots itself.
    A public function that returns the rows (instead of the private `_get_connection`) would be cleaner.

12. **db_Tech.sql holds the days of 2024 only**, so a conversation dated today would find no free slot. When the app
    starts, `SqlServerCalendar.extend()` (in `app/scheduling_advisor/scheduling_advisor.py`) adds to `dbo.Schedule`
    the days from the end of the table (today at the earliest) to a year from today, by the rules of db_Tech.sql,
    whenever less than 30 days are left. It only inserts rows; the 2024 rows and every booking stay as they are.
    To undo it: `DELETE FROM dbo.Schedule WHERE [date] > '2024-12-31'`.

## For the Advisors' side (no change needed in these files)

- `as_tool(..., get_timestamp=...)` adds the time to the question; the Scheduling Advisor takes the same time from
  the conversation in `app/main.py`'s store, so both agree.
- The Advisors' results subclass the classes of `app/schemas.py` and only add fields with defaults (each in its
  Advisor's file); `confirmed`, `confirmed_date`, `confirmed_time` and `should_end` mean what the schemas say.
