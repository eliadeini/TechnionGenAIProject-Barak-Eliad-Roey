<!-- PROJECT LOGO -->
<p align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/c/c3/Python-logo-notext.svg" alt="Logo" width="120" height="120">
</p>

<h1 align="center">My Python Project</h1>

<p align="center">
  A feature-rich Python project<br>
  <a href="#demo">View Demo</a>
  ·
  <a href="#demo">Report Bug</a>
  ·
  <a href="#demo">Request Feature</a>
</p>

---
<br></br>

## Table of Contents

- [About The Project](#about-the-project)
- [Features](#features)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Screenshots](#screenshots)
- [Code Examples](#code-examples)
- [Project Structure](#project-structure)
- [To-Do List](#to-do-list)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)
- [Acknowledgments](#acknowledgments)

---
<br></br>


## About The Project

> An SMS recruiting chatbot for a Python Developer position. A Main Agent talks with the candidate and consults
> three Advisors as tools: the Scheduling Advisor finds interview slots in the recruiters' SQL calendar, the Info
> Advisor answers questions about the position from the job description (RAG), and the Exit Advisor, a small local
> fine-tuned model, says whether the conversation should end. When the candidate agrees to a free slot, the Main
> Agent books it.<br>

<div style="background: #272822; color: #f8f8f2; padding: 10px; border-radius: 8px;">
  <b> Technologies:</b> Python, LangChain, OpenAI API (gpt-6-luna, text-embedding-3-small), Chroma, SQL Server (pyodbc), SQLite, Hugging Face Transformers + TRL (SFT) + PEFT (LoRA), Streamlit
</div>

---
<br></br>


## Features

- [x] Main Agent with the three Advisors as tools (`BaseAgent.as_tool`)
- [x] Scheduling Advisor: function calling (Sched / Don't Sched); the model reads the wish, SQL decides what is free
- [x] Info Advisor: RAG over the job description PDF (embeddings in Chroma, cosine distance)
- [x] Exit Advisor: Qwen2.5-0.5B-Instruct fine-tuned with SFT (TRL) and LoRA (PEFT), run locally (End / Stay)
- [x] Booking in the recruiters' calendar (`dbo.Schedule` of db_Tech.sql) by the Main Agent
- [x] Streamlit chat
- [ ] Cloud deployment (the calendar is a SQL Server database)

---
<br></br>


##  Getting Started

### Prerequisites

- Python >= 3.11 (tested on 3.13), pip
- SQL Server with the `Tech` database of `db_Tech.sql`, and the "ODBC Driver 17 for SQL Server"
- An OpenAI API key
- About 3 GB of free memory for the local Exit Advisor model (it downloads Qwen2.5-0.5B-Instruct from Hugging Face on the first run)

### Installation

```bash
git clone https://github.com/eliadeini/TechnionGenAIProject-Barak-Eliad-Roey.git
cd TechnionGenAIProject-Barak-Eliad-Roey
python -m venv .venv
.venv\Scripts\activate        # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project folder (it is in `.gitignore`):

```text
OPENAI_API_KEY=sk-...
# only if the Tech database is not on (localdb)\MSSQLLocalDB, e.g. a local SQL Server:
TECH_DB_CONNECTION_STRING=DRIVER={ODBC Driver 17 for SQL Server};SERVER=localhost;DATABASE=Tech;Trusted_Connection=yes;
```

---
<br></br>


## Usage

Once, before the first run: the offline embedding step (the job description PDF into Chroma):

```bash
python -m app.embedding.embedding
```

Then:

```bash
streamlit run streamlit_app/streamlit_main.py
```

The sidebar sets the time of the conversation's first SMS: now by default, or a day in 2024 for the time of the
course's conversations. Every later SMS is that time plus the real time that passed since the first one.

db_Tech.sql holds the days of 2024 only. To talk with the bot about dates from today on, add the days up to a year
from today to `dbo.Schedule`, by the same rules, once (it only inserts rows, and only when less than 30 days are left;
the app never does this by itself):

```bash
python -m app.tools.extend_calendar
```

### Or run the CLI:

```bash
python -m app.main
```

### Tests

```bash
python -m pytest -q
```

The tests need no API key, no internet and no SQL Server: the Advisors get fake models, and the calendar search
runs on a calendar built in SQLite by the rules of db_Tech.sql.

### Fine-tuning the Exit Advisor

```bash
python -m app.fine_tuning.fine_tune          # train (SFT + LoRA, on the CPU), save the adapter, run the eval
python -m app.fine_tuning.fine_tune eval     # the eval only: the base model vs the fine-tuned model
```

Training takes about 70 minutes on a CPU (no GPU needed) and about 4 GB of memory. The eval prints the accuracy,
the confusion matrix and the mistakes of each model, and saves the confusion matrix images in
`~/.cache/recruiting-chatbot/exit_training`.

---
<br></br>


## Code Examples

```python
from datetime import datetime
from app.main import handle_message

decision = handle_message("candidate-1", "Hi, I have 4 years of Python and I build Django APIs at work.",
                          datetime(2024, 4, 3, 15, 12))
print(decision.action.value, decision.reply_text)   # an AgentDecision of app/schemas.py
```

---
<br></br>


## Project Structure

```text
app/
├── main.py                     # handle_message: the conversation store, the Advisors and the MainAgent
├── advisors_common.py          # what the three Advisors share: AdvisorAgent (a BaseAgent), the OpenAI model
├── base_agent/base_agent.py    # BaseAgent: an agent that can be another agent's tool (as_tool)
├── main_agent/main_agent.py    # MainAgent: routes to the Advisors and books the agreed slot
├── scheduling_advisor/         # the Scheduling Advisor, its prompt, its result and the calendar search
├── info_advisor/               # the Info Advisor, its prompt, its result and the search in Chroma
├── exit_advisor/               # the Exit Advisor: the local fine-tuned model
├── embedding/embedding.py      # the offline embedding step: the job description PDF -> Chroma
├── fine_tuning/                # fine_tune.py (SFT with TRL + LoRA, and the eval) and its JSONL train / test files
├── tools/calendar_tools.py     # the SQL Server calendar: book_slot, release_slot
├── tools/extend_calendar.py    # adds the days after 2024 to dbo.Schedule, run on purpose
├── schemas.py                  # AgentDecision and the Advisors' results
└── consts.py                   # DEFAULT_MODEL, REASONING_EFFORT
data/                           # the job description PDF and sms_conversations.json (the course's labelled conversations)
models/exit_advisor_lora/       # the LoRA adapter of the Exit Advisor
streamlit_app/                  # __init__.py, streamlit_main.py
tests/test_advisors.py          # the unit tests (pytest)
tests/test_evals.ipynb          # Accuracy and Confusion Matrix of the whole system on the 20 test points
NOTES_FOR_THE_AGENTS.md         # review notes on base_agent and main_agent
```

Where this differs from the suggested structure of the assignment ("it may vary and be adjusted as needed"):
the modules sit directly in `app/` and are named by what they do, as in the team's skeleton (`app/main_agent`,
`app/exit_advisor`, ...), instead of `app/modules/module_1/m_1.py`; `advisors_common.py` holds what the three
Advisors share; the unit tests are `tests/test_advisors.py`; there is no `LICENSE` and no `streamlit_app/utils.py`
(the Streamlit app is one file).

### How the Advisors work

- **Every Advisor reads the whole conversation.** `app/main.py` keeps each session's turns (the format of
  sms_conversations.json) in a `ConversationStore`; an Advisor called as a tool reads its session from there,
  not only the question the Main Agent wrote.
- **The SMS goes out in English.** The candidate may write in any language. `app/main.py` adds `ENGLISH_ONLY` after
  the candidate's SMS in the user message of the Main Agent's prompt (`reply_in_english`), and the Info Advisor writes
  its suggested message in English too.
- **Scheduling Advisor.** The model only translates the candidate's wish into arguments of one of two functions
  (`sched` or `dont_sched`). It never sees the calendar: one SQL query finds the three free slots nearest to the
  wish, or confirms the exact slot the candidate agreed to. Every search reads the current slots of
  `dbo.Schedule` (the same table `book_slot` writes) and runs the query on a copy in memory. When the candidate
  agreed to a free slot, the result has `confirmed=True` with `confirmed_date` and `confirmed_time`, and the Main
  Agent books it. A first message gets times only if it describes the candidate's work with Python.
- **Info Advisor.** Offline, separately from the chatbot, `app/embedding/embedding.py` splits the job description
  into chunks with LangChain's `RecursiveCharacterTextSplitter` and keeps them in Chroma, which embeds them with
  `OpenAIEmbeddings` (`text-embedding-3-small`), outside the repository in `~/.cache/recruiting-chatbot`
  (`CHROMA_DIR` changes it). The Info Advisor's model searches that collection as a tool
  (`search_position_and_company`) and answers only from what it found.
- **Exit Advisor.** Qwen2.5-0.5B-Instruct, fine-tuned locally with Supervised Fine-Tuning (TRL's `SFTTrainer`)
  and LoRA (PEFT: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules="all-linear"`; 10 epochs,
  batch size 4, learning rate 2e-4). It answers End or Stay.
  - Data (JSONL, the `messages` format): `app/fine_tuning/exit_train.jsonl` has 122 rows, the decision points of
    8 conversations of sms_conversations.json and 98 synthetic rows. `exit_test.jsonl` has the 20 decision points
    of the 7 other conversations, never used in training (the split is by conversation).
  - Only the adapter is saved (`models/exit_advisor_lora`, the A and B matrices). When the advisor loads, it merges
    the adapter into the base model (`merge_and_unload`) and answers through a `text-generation` pipeline, with
    the same system prompt the model was trained with.
  - Eval on the 20 test rows, the same grader for both models: base model 65% (it answered Stay every time),
    fine-tuned model 100% (End 7/7, Stay 13/13).

---
<br></br>


## To-Do List

- [x] Initial project setup
- [x] The three Advisors, the Main Agent, the Streamlit UI
- [x] The evaluation notebook (Accuracy, Confusion Matrix) on this version of the Main Agent
- [x] The Main Agent: reasoning_effort, LangChain 1.x imports, the action from every Advisor consulted, booking and rescheduling
- [ ] Re-run tests/test_evals.ipynb on the fixed Main Agent


---
<br></br>


## Contributing

Contributions are **welcome**! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---
<br></br>



## License

Distributed under the XXX License. See `LICENSE` for more information.

---
<br></br>


## Contact

**Your Name** - [@yourtmail@gmail.com](yourmail@gmail.com)  
Project Link: [https://github.com/yourusername/python-project](https://github.com/yourusername/python-project)

---
<br></br>


## Acknowledgments

- [Python](https://www.python.org/)
- [Pandas](https://pandas.pydata.org/)
- [OpenAI API](https://platform.openai.com/docs/overview)


---
