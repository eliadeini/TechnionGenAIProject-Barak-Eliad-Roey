<!-- PROJECT LOGO -->
<p align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/c/c3/Python-logo-notext.svg" alt="Logo" width="120" height="120">
</p>

<h1 align="center">Recruiting Chatbot: a Multi-Agent System for a Python Developer Position</h1>

<p align="center">
  An SMS chatbot that screens job candidates, answers their questions and books an interview with a recruiter<br>
  GenAI course, final project<br>
  <a href="https://github.com/eliadeini/TechnionGenAIProject-Barak-Eliad-Roey">GitHub repository</a>
  ·
  <a href="https://techniongenaiproject-barak-eliad-roey-dhj733do8q2ofawzinau9y.streamlit.app/">Live demo (Streamlit Community Cloud)</a>
  ·
  <a href="https://huggingface.co/SanityForFree/exit-advisor-qwen2.5-0.5b-lora">Exit Advisor model (Hugging Face)</a>
  ·
  <a href="https://github.com/eliadeini/TechnionGenAIProject-Barak-Eliad-Roey/issues">Report Bug</a>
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

> An SMS recruiting chatbot for the course's Python Developer position
> (`data/Python Developer Job Description.pdf`). A Main Agent talks with the candidate and consults
> three Advisors as tools: the Scheduling Advisor finds interview slots in the recruiters' SQL calendar, the Info
> Advisor answers questions about the job from its description (RAG), and the Exit Advisor, a small local
> fine-tuned model, says whether the conversation should end. When the candidate agrees to a free slot, the Main
> Agent books it in that job's calendar.<br>

<div style="background: #272822; color: #f8f8f2; padding: 10px; border-radius: 8px;">
  <b> Technologies:</b> Python, LangChain, OpenAI API (gpt-6-luna, text-embedding-3-small), Chroma, SQL Server (pyodbc), SQLite, Hugging Face Transformers + TRL (SFT) + PEFT (LoRA), Streamlit
</div>

---
<br></br>


## Features

- [x] Main Agent with the three Advisors as tools (`BaseAgent.as_tool`)
- [x] Scheduling Advisor: function calling (Sched / Don't Sched); the model reads the wish, SQL decides what is free
- [x] Screening by the job's main skill and technologies (`app/jobs.py`, from the job description): the bot asks only
  whether the candidate worked with them; what they built is left to the interview
- [x] Info Advisor: RAG over the job description PDF (embeddings in Chroma, cosine distance, filtered by the
  conversation's job)
- [x] Exit Advisor: Qwen2.5-0.5B-Instruct fine-tuned with SFT (TRL) and LoRA (PEFT), run locally (End / Stay)
- [x] Booking in the recruiters' calendar (`dbo.Schedule` of db_Tech.sql) by the Main Agent
- [x] Streamlit chat
- [x] Deployed to Streamlit Community Cloud: [the live app](https://techniongenaiproject-barak-eliad-roey-dhj733do8q2ofawzinau9y.streamlit.app/) (without SQL Server the calendar is a SQLite
  file); the steps are in `RUN_STREAMLIT.md`

---
<br></br>


##  Getting Started

### Prerequisites

- Python >= 3.11 (tested on 3.13), pip
- SQL Server with the `Tech` database of `db_Tech.sql` (the file of appendix C of the assignment, unchanged: the app
  uses only its `dbo.Schedule` table), and the "ODBC Driver 17 for SQL Server". Without them (not on Windows, or with
  `CALENDAR_DB`), the same table is a SQLite file built by the rules of `db_Tech.sql`, as on Streamlit Community Cloud
- An OpenAI API key
- About 3 GB of free memory for the local Exit Advisor model (it downloads Qwen2.5-0.5B-Instruct from Hugging Face on the first run, and, from the submission ZIP, the weights of our LoRA adapter too: see "How the Advisors work", Exit Advisor)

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

The embedding step puts the job description PDF into Chroma. The app runs it when it starts (it embeds only what
changed); it can also run alone:

```bash
python -m app.embedding.embedding
```

Then:

```bash
streamlit run streamlit_app/streamlit_main.py
```

The candidate sees the conversation only, and the first SMS is dated now. The recruiters' view
(`streamlit run streamlit_app/streamlit_main.py -- --recruiter`) adds a sidebar that sets the time of the
conversation's first SMS (now by default, or a day in 2024 for the time of the course's conversations), and shows the
action and reasoning of every reply. Every later SMS is the first one's time plus the real time that passed since it.

db_Tech.sql holds the days of 2024 only. When the app starts (`warm_up`), it adds to `dbo.Schedule` the days up to
35 days from today (the days the search covers), by the same rules, if they are missing. It only inserts rows; the
2024 rows and every booking stay. A conversation dated before today (a test on the course's 2024 days) books only in
the app's memory: the course's rows in `dbo.Schedule` never change.

The app listens on this computer only (`.streamlit/config.toml`: `server.address = "localhost"`). Several candidates
can write at the same time: each conversation has its own turn, and they do not wait for each other.

### Or deploy it to Streamlit Community Cloud

The team's deployment: [https://techniongenaiproject-barak-eliad-roey-dhj733do8q2ofawzinau9y.streamlit.app/](https://techniongenaiproject-barak-eliad-roey-dhj733do8q2ofawzinau9y.streamlit.app/). The steps, and what changes on the cloud (a SQLite calendar, the documents embedded on the first start, the CPU build
of torch), are in `RUN_STREAMLIT.md`, section "Deploying to Streamlit Community Cloud".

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

The same training as a notebook: `app/fine_tune_exit_advisor.ipynb` (kernel: `.venv`). It builds the training rows
from `data/sms_conversations.json` itself (the 24 decision points of the 8 train conversations; the script's 98
synthetic rows with `ADD_SYNTHETIC_ROWS = True`), trains with the loss on the answer only, compares the base model and
the fine-tuned model on the 20 test points, and copies the adapter to `models/exit_advisor_lora`
(`SAVE_FOR_APP = False` keeps the app's adapter).

**The notebook's model vs the app's adapter.** The notebook's last section runs both on the same points:

| | training data | steps | test points (20) | new messages (5) |
|---|---|---|---|---|
| the notebook's model (`ADD_SYNTHETIC_ROWS = False`) | 24 decision points of sms_conversations.json | 60 | 95% | 3 of 5 |
| the app's adapter (`python -m app.fine_tuning.fine_tune`) | the same 24 points + 98 synthetic conversations (122 rows) | about 310 | 100% | 5 of 5 |

The app's adapter was trained on about five times as many conversations. The 98 synthetic conversations, written by
the team from templates, are in `data/synthetic_exit_conversations.json` (each one up to a decision point, with its End
or Stay label; the same rows as in `app/fine_tuning/exit_train.jsonl`). The likely reason for the gap: 24 examples are
few, and the notebook's training loss drops to almost 0 halfway through, so the model learns them by heart. All its
mistakes are a candidate who declines or asks not to be contacted ("Please remove me from your list", "Please stop
texting me", "I found another job"), which it answers Stay; the synthetic conversations have many more ways of
declining and accepting. We did not test this by running the notebook with `ADD_SYNTHETIC_ROWS = True`.

**Letting the app use the notebook's model.** By default the notebook does not touch the app (`SAVE_FOR_APP = False`):
its adapter stays in `~/.cache/recruiting-chatbot/exit_training/notebook_adapter`, and the app keeps the adapter in
`models/exit_advisor_lora`. To have the app load the notebook's model instead:

1. In the notebook's **Settings** cell, set `SAVE_FOR_APP = True`. To train on the synthetic conversations too, as
   the app's adapter was, also set `ADD_SYNTHETIC_ROWS = True` (122 rows instead of 24; we estimate the training at
   70 to 90 minutes on a CPU, not measured in the notebook).
2. **Run All.** Section 6 copies `adapter_config.json` and `adapter_model.safetensors` to `models/exit_advisor_lora`
   (`EXIT_ADAPTER_DIR` of `app/exit_advisor/exit_advisor.py`, the folder the Exit Advisor loads), loads it the way
   the app does and checks that it answers the test points as in section 5. The comparison cell after it then has
   nothing to compare.
3. Restart the app (`streamlit run streamlit_app/streamlit_main.py`): it loads the Exit Advisor's model only once
   per run.

With `ADD_SYNTHETIC_ROWS = False` the app gets the weaker model of the table above. To go back to the team's adapter,
delete `models/exit_advisor_lora/adapter_model.safetensors` (the next start downloads it again from Hugging Face), or
in a clone of the repository run `git checkout -- models/exit_advisor_lora`.

---
<br></br>


## Screenshots

**The chat on Streamlit Community Cloud** ([the live app](https://techniongenaiproject-barak-eliad-roey-dhj733do8q2ofawzinau9y.streamlit.app/), 10.12.2026). The candidate asks about the job; the
bot answers from the job description and asks whether they worked with Python; after the answer it offers interview
times from the calendar.

![The recruiting chatbot in the Streamlit app](docs/screenshots/chat.png)

**The evaluation (`tests/test_evals.ipynb`).** The whole system's action against the recruiters' labels on the 20 test
points, in 3 runs (rows: the recruiter's label, columns: the system's action).

![Confusion matrices of the whole system on the 20 test points](docs/screenshots/confusion_matrix.png)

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
├── embedding/embedding.py      # the embedding step: the job description PDF -> Chroma
├── fine_tuning/                # fine_tune.py (SFT with TRL + LoRA, and the eval) and its JSONL train / test files
├── fine_tune_exit_advisor.ipynb  # the Exit Advisor's training as a notebook, from data/sms_conversations.json
├── tools/calendar_tools.py     # the calendar (SQL Server, or a SQLite file without it): book_slot, release_slot, get_slots
├── schemas.py                  # AgentDecision and the Advisors' results
└── consts.py                   # DEFAULT_MODEL, REASONING_EFFORT
data/                           # the job description PDF, sms_conversations.json (the course's labelled conversations)
                                # and synthetic_exit_conversations.json (the Exit Advisor's 98 synthetic training rows)
models/exit_advisor_lora/       # the LoRA adapter of the Exit Advisor (in the submission ZIP: its config only; see below)
streamlit_app/                  # __init__.py, streamlit_main.py
tests/test_advisors.py          # the unit tests (pytest)
tests/test_evals.ipynb          # Accuracy and Confusion Matrix of the whole system on the 20 test points
docs/screenshots/               # the images of the Screenshots section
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
- **The SMS goes out in the candidate's language.** The Main Agent's prompt asks for it, and the Info Advisor writes
  its suggested message in the candidate's language too. The UI stays in English.
- **Scheduling Advisor.** The model only translates the candidate's wish into arguments of one of two functions
  (`sched` or `dont_sched`). It never sees the calendar: one SQL query finds the three free slots nearest to the
  wish, or confirms the exact slot the candidate agreed to. Every search reads the current slots of
  `dbo.Schedule` (the same table `book_slot` writes) and runs the query on a copy in memory. When the candidate
  agreed to a free slot, the result has `confirmed=True` with `confirmed_date` and `confirmed_time`, and the Main
  Agent books it.
- **Info Advisor.** `app/embedding/embedding.py` (the app runs it when it starts) splits the job description PDF
  into chunks with LangChain's `RecursiveCharacterTextSplitter` and keeps them in Chroma, which embeds them with
  `OpenAIEmbeddings` (`text-embedding-3-small`), outside the repository in `~/.cache/recruiting-chatbot`
  (`CHROMA_DIR` changes it). The Info Advisor's model searches that collection as a tool
  (`search_position_and_company`) and answers only from what it found.
- **Exit Advisor.** Qwen2.5-0.5B-Instruct, fine-tuned locally with Supervised Fine-Tuning (TRL's `SFTTrainer`)
  and LoRA (PEFT: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules="all-linear"`; 10 epochs,
  batch size 4, learning rate 2e-4). It answers End or Stay.
  - Data (JSONL, the `messages` format): `app/fine_tuning/exit_train.jsonl` has 122 rows, the decision points of
    8 conversations of sms_conversations.json and 98 synthetic rows (also in `data/synthetic_exit_conversations.json`,
    in the turns format). `exit_test.jsonl` has the 20 decision points
    of the 7 other conversations, never used in training (the split is by conversation).
  - Only the adapter is saved (`models/exit_advisor_lora`, the A and B matrices). When the advisor loads, it merges
    the adapter into the base model (`merge_and_unload`) and answers through a `text-generation` pipeline, with
    the same system prompt the model was trained with.
  - **The adapter in the submission ZIP.** The ZIP is limited to 10 MB, so it leaves out the adapter's weights file,
    `models/exit_advisor_lora/adapter_model.safetensors` (35 MB). The same adapter is on Hugging Face:
    [SanityForFree/exit-advisor-qwen2.5-0.5b-lora](https://huggingface.co/SanityForFree/exit-advisor-qwen2.5-0.5b-lora).
    On the first run the advisor downloads it from there by itself into `models/exit_advisor_lora`
    (`ensure_adapter` in `app/exit_advisor/exit_advisor.py`, at a fixed commit of the Hub repository), so it needs
    internet once, as the base model does. A clone of the GitHub repository has the file and downloads nothing.
  - Eval on the 20 test rows, the same grader for both models: base model 65% (it answered Stay every time),
    fine-tuned model 100% (End 7/7, Stay 13/13).

---
<br></br>


## To-Do List

- [x] Initial project setup
- [x] The three Advisors, the Main Agent, the Streamlit UI
- [x] The evaluation notebook (Accuracy, Confusion Matrix) on this version of the Main Agent
- [x] The Main Agent: reasoning_effort, LangChain 1.x imports, the action from every Advisor consulted, booking and rescheduling
- [x] Re-run tests/test_evals.ipynb on the fixed Main Agent


---
<br></br>


## Contributing

A course project of a team of three. Changes were made on branches and merged into `main` through pull requests.
Bugs and questions: the repository's [issues](https://github.com/eliadeini/TechnionGenAIProject-Barak-Eliad-Roey/issues).

---
<br></br>



## License

No open-source license: this is a course project, and there is no `LICENSE` file. The course's files (the job
description, `db_Tech.sql` and `sms_conversations.json`) belong to the course. The Exit Advisor's base model,
Qwen2.5-0.5B-Instruct, is under the Apache 2.0 license.

---
<br></br>


## Contact

**Team** (GenAI course, final project):

- Eliad Eini - ID 129179852
- Barak Ben-Zvi - ID 129179885
- Roey Eisen - ID 129179706

Project Link: [https://github.com/eliadeini/TechnionGenAIProject-Barak-Eliad-Roey](https://github.com/eliadeini/TechnionGenAIProject-Barak-Eliad-Roey)<br>
Live app: [https://techniongenaiproject-barak-eliad-roey-dhj733do8q2ofawzinau9y.streamlit.app/](https://techniongenaiproject-barak-eliad-roey-dhj733do8q2ofawzinau9y.streamlit.app/)

---
<br></br>


## Acknowledgments

- The GenAI course: the assignment, the Python Developer job description, `db_Tech.sql` and the labelled
  conversations of `sms_conversations.json`
- [LangChain](https://www.langchain.com/) and the [OpenAI API](https://platform.openai.com/docs/overview): the agents
  and the embeddings
- [Chroma](https://www.trychroma.com/): the vector store of the Info Advisor
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), and Hugging Face
  [Transformers](https://github.com/huggingface/transformers), [TRL](https://github.com/huggingface/trl) and
  [PEFT](https://github.com/huggingface/peft): the Exit Advisor and its fine-tuning
- [Streamlit](https://streamlit.io/): the chat
- [Python](https://www.python.org/), [Pandas](https://pandas.pydata.org/), [scikit-learn](https://scikit-learn.org/)
  and [Matplotlib](https://matplotlib.org/): the evaluation

---
