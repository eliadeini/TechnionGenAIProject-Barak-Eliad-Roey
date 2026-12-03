# Recruiting Assistant - Multi-Agent GenAI Project

An SMS-style chatbot that talks with candidates for a Python Developer position, answers their questions, and schedules an interview or ends the conversation politely.

## Table of Contents

- [About The Project](#about-the-project)
- [Features](#features)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Screenshots](#screenshots)
- [Code Examples](#code-examples)
- [Evaluation](#evaluation)
- [Project Structure](#project-structure)
- [To-Do List](#to-do-list)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)
- [Acknowledgments](#acknowledgments)

## About The Project

The candidate writes first. Every turn ends with one action: **continue**, **schedule** or **end**. The Main Agent consults three advisors as tools (`BaseAgent.as_tool`), and every advisor reads the complete conversation of the session from one shared memory store (`app/memory.py`), not a summary.

Every advisor first decides whether it was the right one to ask (the Info Advisor returns `info_not_needed`, the Scheduling Advisor `dont_sched` with a reason), and returns a full answer. The answer goes back to the Main Agent, not to the candidate: the Main Agent reviews it and decides whether it has enough to send the SMS or needs another advisor, then writes the SMS. Every advisor also stashes its structured answer (`remember_result`), and `handle_turn` reads it back (`get_last_result`): the action follows the advisors' verdicts, as in the skeleton. A hand-off to a recruiter -> continue. When the Scheduling Advisor was asked and did not answer `dont_sched`: a slot it `confirmed` -> end, free times to offer -> schedule, otherwise (an open question first, no free slot, or the advisor failed) -> continue. A candidate the Scheduling Advisor sees as still describing experience or asking (`too early`, `open question`) -> continue, otherwise the Exit Advisor's `should_end` -> end or continue (the exceptions are in the rules below). A fourth tool, `request_human`, hands the conversation to a recruiter; from then on the bot does not answer that session, and the Streamlit chat is closed. The hand-off is simulated: the session is marked, and there is no real recruiter queue.

| Agent | Model | What it does |
|---|---|---|
| Main Agent | OpenAI, `BaseAgent` | Runs the conversation, consults the advisors, writes the SMS |
| Exit Advisor | Qwen2.5-0.5B, fine-tuned with LoRA, local, `BaseAgent` | Decides whether the conversation should end (End / Stay). Costs nothing per message |
| Scheduling Advisor | OpenAI, `BaseAgent` + function calling | Reads the SQL calendar, offers the three nearest free slots, checks a chosen time |
| Info Advisor | OpenAI, `BaseAgent` + RAG | Answers from the job description only, and steers toward an interview |

All four agents inherit from `BaseAgent` (prompt + tools -> `AgentExecutor`). The Exit Advisor's model is local: `LocalExitModel` wraps the fine-tuned Qwen as a LangChain chat model, with the same instructions and greedy decoding as in training, so it runs through the same executor and costs nothing per message.

The three OpenAI agents run on `gpt-6-luna` (`DEFAULT_MODEL` in `app/consts.py`). The Scheduling Advisor first ran on `gpt-4o-2024-11-20`, which OpenAI shuts down on 2027-01-14 (its results are kept in the table below).

Some rules must not depend on the model, so the code checks every answer before it is sent:

- The conversation ends only with a proof: the calendar confirmed the agreed time, or the Exit Advisor answered End. A goodbye without that proof, or a question after an End of the Exit Advisor, goes back to the Main Agent. A candidate the Exit Advisor sees as done is not followed up, unless the Scheduling Advisor shows that the conversation goes on (a time being chosen, `too early` or `open question`, see below) or failed. The code does not ask the Exit Advisor when the other advisors already show the answer (an open question, a candidate still describing experience, a time being chosen). The Scheduling Advisor checks first whether the candidate wants to stop, so when it answers `too early` or `open question`, an End of the Exit Advisor does not end the conversation either. On the first SMS `too early` can come from a narrow question about experience only, so there an End of an Exit Advisor that the Main Agent asked ends the conversation; if the Main Agent did not ask it, the conversation goes on.
- When the Scheduling Advisor returned times, the SMS must contain them exactly as it wrote them (the prompt forbids other times; the code does not look for them). Without such an answer, a time in the SMS goes back to the Main Agent, unless the conversation goes on and the bot's last SMS already had it. A bare integer above 23 written with digits 0-9, such as "42", cannot confirm an interview even if the Scheduling Advisor inferred a time. An agreed time is booked only if it is still free. If another turn takes it first, the nearest free times are offered and the turn details show the new calendar result; if there are none, the turn goes to a recruiter.
- An answer that breaks a rule goes back to the Main Agent once, with a note on what to fix. An advisor that already answered in this turn is not asked again (its answer is kept), but the Main Agent may consult another advisor. A second wrong answer goes to a human recruiter.

```mermaid
flowchart TD
    U[Candidate message] --> M{Main Agent}
    M -->|decide_whether_to_finish_conversation| E[Exit Advisor]
    M -->|schedule_appointment| S[Scheduling Advisor]
    M -->|ask_knowledge_base| I[Info Advisor]
    E -->|End / Stay| M
    S <-->|function calling| DB[(SQL calendar)]
    S -->|slots / agreed slot| M
    I <-->|query embedding| V[(Chroma)]
    I -->|answer + next message| M
    M -->|AgentDecision: continue / schedule / end| O[SMS to the candidate]
```

**RAG, as in the Embedding & Retrieval lesson:** the job description PDF is read with PyPDF2 and split into chunks. Each chunk gets an OpenAI embedding (`text-embedding-3-small`) and is stored in Chroma with cosine distance. A question is embedded with the same model, and the 3 closest chunks are the only context the Info Advisor may answer from. Its result reads a JSON false and the string "false" alike when it says whether the answer was found.

**Prompting strategies:** every prompt (`app/*/*.txt`) has the same parts: `# Identity` (the role), `# Instructions` (the rules), `# Examples` (few-shot, in the Main Agent, Scheduling and Info prompts) and, where needed, `# Context` and `# Output`. The API parameters are in `chat_model` (`app/base_agent/base_agent.py`): `temperature=0`, a 60-second timeout and `reasoning_effort`. The Scheduling Advisor also gets `tool_choice="required"` and `parallel_tool_calls=False`, so each of its steps is one function call. The evaluation compares the system with a single prompt, zero-shot and few-shot (`app/evaluation/single_*.txt`).

**Technologies:** Python, LangChain, OpenAI API, Chroma, PyPDF2, Transformers + PEFT (LoRA), SQLite, scikit-learn, Streamlit

## Features

- [x] Multi-agent orchestration with LangChain: `BaseAgent`, advisors as tools, memory per session, pydantic results
- [x] Exit Advisor fine-tuned locally on a CPU
- [x] Function calling to the SQL calendar, with relative dates ("next Friday") resolved from the conversation time
- [x] RAG over the job description with OpenAI embeddings and Chroma
- [x] Evaluation: benchmark, accuracy, confusion matrix
- [x] Streamlit chat that shows the action and the advisors of every turn
- [ ] Deployment to Streamlit Community Cloud (the app and its cloud requirements are prepared but not tested there: the Linux install and the `pysqlite3` swap never ran, and the memory with bfloat16 is an estimate; it needs the team's account)

## Getting Started

### Prerequisites

- Python 3.12 or newer (tested on 3.13). On 3.11 `pip install` fails on `numpy==2.5.5`
- SQLite 3.38 or newer inside Python (the calendar's SQL uses `unixepoch()`); on Linux x86_64 with an older one, `pip install` adds `pysqlite3-binary` and the Streamlit app uses it
- An OpenAI API key
- About 2.5 GB of free memory for the app with the local model (measured on Windows on 2.12; with `EXIT_DTYPE=bfloat16` about 1.8 GB plus Streamlit's own memory, an estimate, see Usage), and about 3 GB of disk (about 2 GB of Python packages and 1 GB for the base model)

### Installation

```powershell
git clone https://github.com/eliadeini/TechnionGenAIProject-Barak-Eliad-Roey.git
cd TechnionGenAIProject-Barak-Eliad-Roey
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Put your key in `.env`. The SQL calendar is created on the first run. Build the vector store once:

```powershell
python -m app.embedding.embedding
```

The fine-tuned adapter is already in `models/exit_advisor_lora`. To train it again:

```powershell
python -m app.fine_tuning.build_dataset
python -m app.fine_tuning.fine_tune
```

## Usage

```powershell
streamlit run streamlit_app/streamlit_main.py
```

The agents, the vector store and the local model load once when the app starts (`warm_up`), not on the first message. An empty chat also shows a registration form (a first name or a nickname, and if they want, the years of Python and what they built): it writes the candidate's first SMS, the "Fill Registration Form" start of the assignment's flow chart, and the agents read it like any SMS. For Streamlit Community Cloud, `streamlit_app/requirements.txt` holds only what the app needs (CPU torch for Python 3.13, so choose Python 3.13 in Advanced settings when deploying), the key goes to the app's Secrets as `OPENAI_API_KEY`, and `EXIT_DTYPE = "bfloat16"` there loads the local model in less memory. Measured on Windows on 2.12 at about 21:20, before the later changes of 2.12 and 3.12 (not measured again with a script since), in a script that builds the agents and runs one RAG query and one Exit Advisor decision, without the Streamlit server: 244 MB before the local model and 2,548 MB after it (float32); the model alone, in its own process, takes 2,458 MB in float32 and 1,563 MB in bfloat16. So the agents with bfloat16 need about 1.8 GB (244 + 1,563 MB) instead of 2.5 GB, plus the memory of Streamlit itself, which was not measured. This is an estimate.

Or in the terminal:

```powershell
python -m app.main
```

Tests (no API key and no local model needed):

```powershell
python -m pytest -q
```

### Robustness checks

`python -m app.evaluation.robustness` replays 38 conversations (`data/robustness_conversations.json`). Of the first 33, 28 were written to break the bot: impossible experience, vague time choices ("you pick", "the earliest"), changes of mind, rudeness, legal and personal matters, unknown facts, other languages, prompt injection and impossible times; 5 are ordinary candidates. A second LLM wrote these 33 from a written policy of the expected behaviour, not the model that wrote the prompts. 5 more (`opt-out-1..5`) ask to stop the messages in other words ("unsubscribe", "take my number off your texting list"): an opt-out that is not respected is a legal risk. The SMS of `opt-out-4` first said "Please remove my number from your list.", which nearly copied a candidate message of test conversation 5 (difflib similarity 0.81), so it was reworded on 3.12 before the final run. None of them is the labeled test set (how the test set was used is described in [Evaluation](#evaluation)). Every turn is checked by code: the action, a hand-off, a booking, words the reply must not contain, names from inside the system (a tool, an advisor, a prompt heading), and English.

Only the final run below is saved (`data/processed/robustness_results.json`). The other numbers in this section come from runs whose outputs were not kept, most of them of earlier versions of the code.

- First run: 28 of 33 conversations passed in all 3 runs (90 of 99 conversation runs).
- The main failure: a candidate who chooses a time and asks a question in the same SMS ("the first one works, what's the office address?"). The Scheduling Advisor now reports the question (`sched(question=true)`), so the code answers first and does not book yet, and the bot asks whether to book that time. These conversations went from 3 of 9 runs to 8 of 9.
- After the fixes: 31 of 33 in a full run. The two others were cases where the expected behaviour itself could be argued, and on 3.12 both expectations were changed: one year of production Python is less than the 3+ years of the role, so the bot asks more (a team member chose this when asked; like the recruiter of train conversation 10), and a bare "7" that answers the bot's question about years may get times (the AI assistant changed this one without asking). With these two expectations changed in the file, both passed 3 of 3 right after the change (early on 3.12); in the later night run below, `other-language-2` failed again.
- 3 runs of all 33 after the code review of 3.12: 32 of 33 in all 3 runs (98 of 99). The failure: a candidate with 7 years wrote "42" after getting times. The Scheduling Advisor answered `too early` (it checks first whether the candidate wants to stop), the Main Agent also asked the Exit Advisor, which answered End, and the bot said goodbye. Before, when the Main Agent did not ask the Exit Advisor in this state, the code skipped it and the conversation went on; now an End is ignored here whoever asked, after the bot's first SMS (`MainAgent._should_end`).
- The 5 opt-outs, their first 3 runs: 4 ended with a goodbye and no question in 3 of 3 runs. "Please remove my number from your list" went to a recruiter in 3 of 3 runs, with no question. These conversations end at the hand-off; that the bot stays silent after a hand-off is checked by a unit test with a fake model, not by these runs. A number is removed by a person, so after these runs the expectation was widened: a goodbye or a hand-off passes (the checker accepts a continue on these turns only with a hand-off), and a question fails either way. The stop request of `normal-5` got the same expectation. With the original expectation (a goodbye only), the night run below is 35 of 38 conversations, not 36 (108 of 114 conversation runs).
- Night run of 3.12, before the one-year rule: 36 of 38 conversations passed in all 3 runs (111 of 114 conversation runs); the same 33 conversations as before, 31 of 33 (96 of 99). `other-language-2` failed in 2 of 3 runs: one year of production Python ("llevo 1 año manteniendo pipelines de Python en producción") got times, because the Scheduling Advisor's prompt counted at least one year of Python work as experience while the file expects more questions. `unrealistic-experience-3` failed in 1 of 3 runs: the Scheduling Advisor read "42", written after times were offered, as a choice of 12 PM, and the interview was booked (see the To-Do list). These are the two conversations whose expectations were changed: they passed 1 of 3 and 2 of 3 runs.
- The one-year rule (3.12 morning; a team member's choice on 3.12: the bot asks more): rule 4 of the Scheduling Advisor's prompt now counts "more than one year, but not one year or less", and the first-message question answers no to one year or less. A first wording ("one year or less is not enough yet") fixed `other-language-2` but changed an unrelated scheduling case: "Not on Wednesday, so let's do Thursday." (one time was offered on Thursday, so this agrees to it) was right 5 of 5 times with the old prompt and 0 of 5 with the new one. The narrower wording kept that case at 5 of 5. With it, `other-language-2` passed 5 of 5 runs and a check of the 22 scheduling cases right after the change scored 20, 20, 20 (the night: 19, 19, 19); the last run of the same code, in [Evaluation](#evaluation), scored 20, 20, 19. The test points were not used to choose the wording, but the rule was kept only if no whole-system run on them fell below 75% (mean at least 80%).
- Final recorded run on 3.12 (with the one-year rule and the reworded `opt-out-4`): 38 of 38 conversations passed in all 3 runs (114 of 114 conversation runs). Like for like with the night: the same 33 conversations, 33 of 33 (99 of 99; the night: 31 of 33, 96 of 99), and the 5 opt-outs, 15 of 15. The two conversations whose expectations were changed passed 3 of 3 each. `opt-out-4` ("Take my number off your texting list.") still went to a recruiter in 3 of 3 runs, so with the original stop expectation (a goodbye only) the result is 37 of 38 (111 of 114). 3 runs are a small sample: "42" was booked in 1 of 3 night runs and in none of these, and those runs predate the guard that stops a bare number above 23 from booking (see the To-Do list).

Earlier conversations of a team member, each replayed 3-5 times:

- "200" years of Python: before, times were offered in 2 of 5 runs. The Scheduling Advisor now treats more than 35 years as no experience (`too early`), and the bot asks what they built: 5 of 5.
- The bot asked for "a project from your portfolio", which SMS cannot carry: now it asks to describe projects in words (0 portfolio requests in 15 runs).
- "Just pick for me" and "early morning" after an offer: before, the bot repeated the same times until the code handed the conversation to a recruiter. Now words that point to one offered time are an agreed time: confirmed in 6 of 6 runs.
- "Let's have an interview tomorrow at 9AM" as the first message was booked at once. In every train conversation of the course data the recruiter heard about the experience before offering times, so on the first message the code asks one narrow question (does it describe Python work?) and without it the bot asks about the experience: 3 of 3. The check runs only while there is no recruiter turn yet, so it does not run on the test points (the course conversations open with the recruiter). A rule for it inside the Scheduling Advisor's prompt was tried first and leaked into other cases (22 scheduling cases: 20 -> 17 and lower; the whole system on the test points: 70%, 80%, 70%), so it is code.
- After a hand-off the bot kept answering "a recruiter will take over": now it stays silent and the Streamlit chat is closed.

The 22 scheduling cases and the whole-system evaluation were run again after the rule changes; the tables in [Evaluation](#evaluation) below show the last run.

## Screenshots

A real conversation in the Streamlit app (gpt-6-luna, the local Exit Advisor and the SQL calendar).

The candidate sees only the SMS. The sidebar sets the time of the conversation (now by default; the demo calendar holds 2024, the year of the course conversations, and the next year from today) and has a toggle, "Show the agents' work", that adds the action, the advisors and the reasoning of every turn.

The candidate asks about SQL: the Info Advisor answers from the job description, and the toggle shows the action, the advisors and the reasoning of the turn.

![Info Advisor answer](docs/screenshots/chat_info_advisor.png)

The candidate asks for a time that is taken: the Scheduling Advisor offers the nearest free times from the SQL calendar, the candidate chooses one, and the interview is booked.

![Interview booked](docs/screenshots/chat_booked.png)

## Code Examples

```python
from datetime import datetime
from app.main import handle_message

decision = handle_message("candidate-1", "I have four years of Python. Could we meet next Friday?", datetime(2024, 4, 3, 15, 12))

print(decision.action.value, "-", decision.reply_text)
print("advisors:", decision.consulted, "booked:", decision.booked_slot)
```

## Evaluation

The split is by conversation: 8 train, 7 test (`data/processed/split.json`).

The results below were measured before three small code changes of 3.12 that were not measured with the API: a guard that stops a bare number above 23 (such as "42") from booking, the Info Advisor reading a `found` written as the string "false" as false (before, it counted as true), and the turn details after a booking conflict. No message of the measured cases is a bare number above 23; "42" appears only in the robustness conversation `unrealistic-experience-3`.

**Exit Advisor, 20 decision points of the test conversations**

| | Accuracy | End found |
|---|---|---|
| Benchmark (always Stay) | 65% | 0 / 7 |
| Qwen2.5-0.5B, no fine-tuning | 65% | 0 / 7 |
| Qwen2.5-0.5B, fine-tuned | **95%** | 7 / 7 |

Fine-tuned model: TN 12, FP 1, FN 0, TP 7. Cross-validation on the train conversations (4 folds, 24 rows): 66.7% after one epoch, 95.8% after two, 100% after three.

**Scheduling Advisor, 22 cases we wrote** (`data/scheduling_cases.json`, every slot free, 3 runs)

| Model | Exact answer (status and times) | Sched / Don't Sched |
|---|---|---|
| Benchmark (always Sched) | - | 19 of 22 |
| `gpt-6-luna` | 20, 20, 19 | 21 of 22 in every run |
| `gpt-4o-2024-11-20` (an earlier run, not repeated; outputs not saved) | 17, 17, 18 | 22 of 22 in every run |

`gpt-6-luna` missed 2 cases in every run and a third in one run (all sent on Wednesday, April 3). For "Four years, mostly Flask. So what happens next?" it answered `open question` instead of offering times (expected: Thursday, April 4 at 9, 10 or 11 AM). For "Tuesday or Thursday, any time after 4 PM" it offered Tuesday, April 9 at 4 or 5 PM and Thursday, April 11 at 4 PM, and skipped this Thursday (expected: Thursday, April 4 at 4 or 5 PM, or Tuesday, April 9 at 4 PM). For "Thursday is impossible, I'm abroad until the evening" it still offered Thursday, April 4 at 2, 4 or 5 PM in run 3 (expected: Friday, April 5 at 9, 10 or 11 AM). In the night run of 3.12, before the one-year rule, the result was 19, 19, 19: the same 3 cases in every run.

**Info Advisor, 24 labelled messages** (`data/info_cases.json`: 6 real messages of the train conversations and 18 written from the job description; 3 runs). The AI assistant that also maintains the prompts wrote the labels on 3.12, before any run, from the job description and the train conversations. Case 22 copied the example of the Info Advisor prompt word for word, so it was replaced by a scheduling request that is not in any prompt ("Is Thursday afternoon open for a chat?"). A teammate who checks the 24 labels without seeing the answers would make this table stronger.

| | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Benchmark (always the common label) | 62% | 62% | 62% |
| Decision: `info_needed` / `info_not_needed` | 100% | 100% | 100% |
| The job description has the answer or not (15 questions) | 93% | 93% | 93% |

**Whole system:** `python -m app.evaluation.evaluation` replays every test decision point (the human history, then the candidate's message) without booking, and compares the action with the human label: accuracy and confusion matrix next to the majority-label benchmark. In the scheduling calendar of the evaluation (`data/tech_eval.db`, `build_eval_calendar`) every hourly slot (9 AM to 5 PM) of every day is free: no recruiter in the data wrote that a time was taken, so this calendar agrees with every label without being built from the labels, and the evaluation measures the decisions, not the luck of a random calendar. This is a fix of the method: until 3.12 the evaluation calendar opened exactly the times that the recruiters confirmed, including those of test conversations 2, 3, 4, 7 and 14, so it was built from the test labels. The whole-system numbers before and after 3.12 are therefore not on the same calendar.

**Whole system, 20 decision points of the test conversations, all OpenAI agents on gpt-6-luna**

| | Accuracy |
|---|---|
| Benchmark (always schedule, the most common train label) | 35% |
| Turn rule (the most common train label of each turn) | 55% |
| One prompt, no advisors, zero-shot | 70% (one run) |
| One prompt, no advisors, few-shot | 75% (one run) |
| Whole system | **80%, 80%, 80%** (3 runs of the final version; 95% Wilson interval of 16 of 20: 58%-92%) |
| Whole system on the 24 train points | 79% (19 of 24, one run) |

Confusion matrix, the same in all 3 runs (rows = human label, columns = prediction, order continue / schedule / end): `[[3, 3, 0], [0, 7, 0], [0, 1, 6]]`. No answer went to a human recruiter. The same 4 points are wrong in every run. One is an end point that became schedule: the Scheduling Advisor read "does Monday at 3 PM is good" as a time still being chosen, not an agreed one, and the bot offered 2, 3 or 4 PM. In the night run of 3.12, before the one-year rule, this point was right in 1 of 3 runs (85%, 80%, 80%), and in the last 3 runs on the old calendar (early on 3.12, before the night work) the system scored 80%, 80%, 80%. That is one point (5%) that flips between runs, within the noise of 20 points; so is the gap to the single few-shot prompt (75%, one run). On the train points the system scores about the same as on the test points (79%), but with 24 and 20 points this says little either way about whether the rules written from the train data overfit it.

The other 3 wrong points are on the third turn, right after the candidate described their experience: the recruiter asked one more question and the system offered times. The human labels are not consistent there: the candidate message of test conversation 4 appears word for word in train conversations 1 and 9, labelled schedule there and continue here. We did not write prompts or rules from the test set, but it was run after changes as a regression check, and its results were one of the checks for keeping or reverting a change: a rule in the Scheduling Advisor's prompt was removed after the whole system fell to 70%, 80%, 70%, and the one-year rule was kept only after no whole-system run fell below 75%. Two more exceptions to report. On 2.12, after the first run of the whole system on the test points (65%), the old evaluation calendar described above was added, and the Main Agent prompt got a new rule with a schedule example from the earlier version: a candidate who described relevant Python experience and asked nothing gets times (6 of the 8 train conversations are labelled schedule at that turn). In that first run the 3 wrong third-turn points above were right and 4 schedule points of the same turn were wrong; the rule is still in the prompt. On 3.12, two test end points were re-run alone with and without the last rule in the Instructions of the Main Agent prompt ("Always write the SMS in English"), to rule it out as the cause of lower runs (75%, 80%, 80% after 85%, 85%, 85%); they were right 6 of 6 times both ways, and the rule was kept as it was.

`tests/test_evals.ipynb` shows all of it with charts: the Exit Advisor before and after fine-tuning (cross-validation, training loss, confusion matrices), the Scheduling Advisor tools, and the whole system next to a single prompt (zero-shot and few-shot) without advisors.

## Project Structure

```text
├── .env.example
├── .streamlit/config.toml       # fastReruns off: a click during a turn does not lose the reply
├── README.md
├── requirements.txt             # everything, with the tests and the notebook
├── app/
│   ├── main.py                  # handle_message: the entry point of the UI and the tests
│   ├── consts.py                # model names and paths
│   ├── schemas.py               # AgentDecision and the result of every advisor
│   ├── memory.py                # ConversationStore: the conversations every agent reads
│   ├── base_agent/              # BaseAgent: prompt + tools -> AgentExecutor with memory
│   ├── main_agent/              # MainAgent and its prompt
│   ├── exit_advisor/            # local fine-tuned model
│   ├── tools/calendar_tools.py  # the SQL calendar (db_Tech.sql): create, free slots, book, release
│   ├── scheduling_advisor/      # function-calling agent and its prompt
│   ├── info_advisor/            # RAG answers and prompt
│   ├── embedding/               # PDF -> embeddings -> Chroma
│   ├── fine_tuning/             # dataset and LoRA training
│   └── evaluation/              # decision points, system replay, scores, robustness checks
├── data/
│   ├── Python Developer Job Description.pdf
│   ├── sms_conversations.json   # the course's 15 labelled conversations
│   ├── db_Tech.sql              # the course's calendar table
│   ├── scheduling_cases.json    # 22 written cases of the Scheduling Advisor
│   ├── info_cases.json          # 24 labelled messages of the Info Advisor
│   ├── robustness_conversations.json
│   └── processed/               # train / test files and results
├── models/exit_advisor_lora/    # fine-tuned adapter
├── streamlit_app/
│   ├── streamlit_main.py
│   └── requirements.txt         # only what the app needs (Streamlit Community Cloud)
└── tests/                       # unit tests (fakes.py: a model without a key) + test_evals.ipynb
```

## To-Do List

- [x] Data preparation and split
- [x] Fine-tuning of the Exit Advisor
- [x] Agents, tools, RAG and Streamlit screen
- [x] Evaluation of the whole system
- [ ] Deployment
- [x] A bare number above 23 such as "42" cannot book an interview (in the night run of 3.12 it was read as a choice of 12 PM and booked in 1 of 3 runs). Covered by a unit test with fake models and the SQL calendar
- [ ] A wider check before booking: does the candidate's SMS choose one of the offered times, or propose a new one? Other words or numbers that do not pick an offered time are not checked yet
- [x] One year of Python: a team member's choice on 3.12, the bot asks more (the role asks for 3+ years). Rule 4 of the Scheduling Advisor's prompt and its first-message question now count only more than one year as experience (see Robustness checks)
- [ ] A candidate who cancels a booked interview and says they are no longer interested should get a goodbye (no test or robustness conversation checks it), but the slot stays closed in the calendar (nothing in the app frees it). Telling "cancel the interview" from "stop the messages" needs a change to the Scheduling Advisor and new measurements

## Contributing

One branch per feature, one reviewer per pull request. `main` always runs.

## License

To be decided by the team.

## Contact

_Team names and repository link._

## Acknowledgments

- [LangChain](https://python.langchain.com/)
- [OpenAI API](https://platform.openai.com/docs/overview)
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [Chroma](https://www.trychroma.com/)
- [Streamlit](https://streamlit.io/)
