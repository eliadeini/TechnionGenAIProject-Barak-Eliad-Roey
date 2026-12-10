# Running the Streamlit app locally (Windows)

Instructions for a coding assistant (Claude) helping a teammate run the SMS recruiting chatbot on their own PC.
Follow the steps in order. Run every command from the **project root** (the folder that has `app/`, `streamlit_app/`
and `requirements.txt`). To put the app on the web, see
[Deploying to Streamlit Community Cloud](#deploying-to-streamlit-community-cloud) at the end.

## Rules for the assistant

- **Never read, print or commit `.env`.** Check only that it exists. Ask the person to add a key themselves.
- Don't change the database or project files just to make the app start. If a step fails, report the error and the
  fix from "Common problems" below.
- Say clearly which steps you ran and which the person must run (e.g. installing ODBC or SQL Server needs admin rights).

## What you need

| Item | Notes |
|---|---|
| Python 3.11 or newer | Tested on 3.13. Check with `python --version`. |
| An OpenAI API key | Used for the Main Agent, the Scheduling and Info Advisors (model `gpt-6-luna`) and embeddings (`text-embedding-3-small`). |
| SQL Server with the `Tech` database | SQL Server Express LocalDB is the default. The calendar lives in `dbo.Schedule`. |
| ODBC Driver 17 for SQL Server | `pyodbc` does not include it. |
| Internet on the first start | The Exit Advisor downloads `Qwen/Qwen2.5-0.5B-Instruct` (about 1 GB) from Hugging Face. |
| About 2.5 GB of free RAM | For the local Exit Advisor model. |

## Steps

### 1. Virtual environment and requirements (once)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The install is large (torch, transformers). If PowerShell refuses to run `activate`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `cmd` and `.venv\Scripts\activate.bat`.

### 2. The `.env` file (once)

Create `.env` in the project root (it is in `.gitignore`). Key names:

```text
OPENAI_API_KEY=...
# only if the database is NOT on (localdb)\MSSQLLocalDB, for example a full local SQL Server:
TECH_DB_CONNECTION_STRING=DRIVER={ODBC Driver 17 for SQL Server};SERVER=localhost;DATABASE=Tech;Trusted_Connection=yes;
```

Optional keys:
- `EXIT_DTYPE=bfloat16`: the Exit model uses about 1.6 GB instead of 2.5 GB.
- `CHROMA_DIR=...`: where the embeddings are kept. The default is `%USERPROFILE%\.cache\recruiting-chatbot\chroma_db`, outside the repository.
- `CALENDAR_DB=...`: a SQLite file for the calendar instead of SQL Server, as on Streamlit Community Cloud. The first
  start creates it by the rules of `db_Tech.sql` (`app/tools/calendar_tools.py`). It is the default where there is no
  `TECH_DB_CONNECTION_STRING` and the computer is not Windows (`~/.cache/recruiting-chatbot/tech.db`). Bookings go to
  this file, never to SQL Server, so it is also a safe way to try the app with real messages.

### 3. SQL Server and the `Tech` database (once)

1. Install "ODBC Driver 17 for SQL Server" from Microsoft.
2. Have SQL Server running: LocalDB (`sqllocaldb info` lists `MSSQLLocalDB`) or a full SQL Server.
3. Run `db_Tech.sql` once (SSMS, Azure Data Studio, or `sqlcmd -S "(localdb)\MSSQLLocalDB" -i db_Tech.sql`). It is
   the file of the assignment's appendix C, unchanged: the `dbo.Schedule` table with four positions.
   It **drops and recreates** the `Tech` database, so warn the person before running it again on a database that
   already has bookings.

The script fills `dbo.Schedule` with the days of 2024 only, for four positions. When the app starts, it adds the days
up to 35 days from today by the same rules, for the job of `app/jobs.py` (it only inserts rows; existing rows and
bookings stay). For more days, run
`python -m app.tools.extend_calendar` (a year from today) or `python -m app.tools.extend_calendar 90`.

### 4. The embedding step

```powershell
python -m app.embedding.embedding
```

It splits `data/Python Developer Job Description.pdf` into chunks and stores them in Chroma with OpenAI embeddings,
each with its job, and prints the number of chunks. The app also runs this step when it starts, so it is optional: it
embeds only what changed, and deletes chunks that are no longer in the PDF (a folder built from older documents loses
them).

### 5. Tests (optional but recommended)

```powershell
python -m pytest -q
```

Expected: all tests pass. They need no API key, no internet and no SQL Server.

### 6. Start the app

```powershell
streamlit run streamlit_app/streamlit_main.py
```

The browser opens at http://localhost:8501. The app listens on this computer only (`server.address` in
`.streamlit/config.toml`), so other computers on the network cannot open it. The first start shows "Loading the agents and the local Exit Advisor
model" for a while: it downloads the base model the first time, extends the calendar, and loads the model.

## Using the app

- You play the candidate: write the first SMS. The bot answers in the language you write in (the UI is in English).
  The candidate's screen has the conversation only: no Deploy button or menu (`client.toolbarMode` in
  `.streamlit/config.toml`) and no sidebar. The first SMS is dated now. To start a new conversation, reload the page.
  The page looks like a WhatsApp chat, light also on a computer set to dark mode (`theme.base` in the same file).
- The recruiters' view adds a sidebar and, under every reply, its action (continue / schedule / end) and reasoning:

  ```powershell
  streamlit run streamlit_app/streamlit_main.py -- --recruiter
  ```

  The sidebar sets the time of the conversation's first SMS: now by default, or a day in 2024 to replay the course's
  conversations (`data/sms_conversations.json`). Later SMS add the real time that has passed. It also has "New
  conversation" and the message count.
- An agreed slot is booked in `dbo.Schedule` (available = 0), and the UI shows "Interview booked". On a date before
  today (a test on the course's 2024 days) the booking stays in the app's memory, `dbo.Schedule` does not change, and
  the UI says "a test date".

## Common problems

| Symptom | Cause and fix |
|---|---|
| "The chatbot is not available right now" | The details are in the terminal running Streamlit. Usually `OPENAI_API_KEY` is missing in `.env`. It can also be SQL Server or the Exit model. |
| `pyodbc ... Data source name not found` or `IM002` | ODBC Driver 17 is not installed, or the driver name in `TECH_DB_CONNECTION_STRING` is wrong. |
| `Login failed` / `Cannot open database "Tech"` / LocalDB errors | `db_Tech.sql` was not run, LocalDB is not installed, or the server name is wrong. Set `TECH_DB_CONNECTION_STRING`. |
| `The job description is not in Chroma yet` | Run step 4. |
| `400 ... reasoning_effort ... gpt-6-luna` | An old copy of `app/base_agent/base_agent.py`. Pull the latest `main`. |
| Very slow first start, or out of memory | First-time model download, or too little RAM. Set `EXIT_DTYPE=bfloat16`. |
| No free slots offered | The search covers 35 days from the date of the conversation (set in the recruiters' sidebar). `dbo.Schedule` has 2024 and the days up to 35 days from the app's last start: restart the app to extend it again. |
| `ModuleNotFoundError: No module named 'app'` | The command was not run from the project root, or the virtual environment is not active. |

## Other entry points

- Terminal chat without Streamlit: `python -m app.main`
- Evaluation notebook (calls OpenAI, about $0.08): `tests/test_evals.ipynb`. Its section 0 does steps 1, 2 and 5 from
  inside Jupyter: it creates `.venv`, installs the requirements, registers `.venv` as a Jupyter kernel, checks that
  `.env` has `OPENAI_API_KEY` and runs the tests. It needs no SQL Server (the notebook has its own calendar). Its cell
  0d starts the app as the cloud runs it: the calendar in a SQLite file in the temp folder (`CALENDAR_DB`), so test
  conversations book nothing in SQL Server, and the Exit model in bfloat16.

## Deploying to Streamlit Community Cloud

The assignment's proof of concept runs on [Streamlit Community Cloud](https://share.streamlit.io). A person does the
steps below in the browser, with a GitHub account that has admin rights on the repository. An assistant cannot.

### What is different on the cloud (already in the code)

- **The calendar is a SQLite file.** The cloud runs Linux: there is no ODBC driver for SQL Server, and it cannot reach
  a LocalDB. Without `TECH_DB_CONNECTION_STRING`, `app/tools/calendar_tools.py` keeps `dbo.Schedule` in
  `~/.cache/recruiting-chatbot/tech.db`. The first start creates it by the rules of `db_Tech.sql` (the 2024 slots of its
  four positions, with the same seed as the tests). Then `warm_up` adds the next 35 days (`SqlServerCalendar.extend`,
  as on SQL Server), so a conversation of today finds free slots. Booking and releasing work as on SQL Server, a 2024
  date included. The cloud does not keep files: after a reboot, a new deploy or a wake-up after 12 hours without
  visitors, the calendar starts again from the same free slots, without the bookings.
- **The job description is embedded on the first start.** `warm_up` runs the embedding step (`build_store` in
  `app/embedding/embedding.py`), with the key from the secrets. It costs less than a cent, and a start that finds the
  chunks already there embeds nothing.
- **torch is the CPU build.** On Linux, `requirements.txt` installs torch from PyTorch's CPU wheels (for Python 3.12 and
  3.13). PyPI's Linux torch brings several GB of CUDA libraries.
- **A new SQLite.** Chroma needs SQLite 3.35 and the calendar search needs 3.38. The cloud's Debian 11 has 3.34, so on
  Linux `pysqlite3-binary` is installed, and `app/__init__.py` uses it when the system's SQLite is older.
- **Memory.** The cloud gives an app up to 2.7 GB. With `EXIT_DTYPE=bfloat16` the whole back end (the agents, the
  calendar, Chroma and the Exit model) used 1.6 GB in a local test. In bfloat16 the Exit model still got 20 of 20 right
  on `app/fine_tuning/exit_test.jsonl`. In float32 it would be close to the limit.

### Steps

1. **Push the code to GitHub** on the branch you will deploy (`main`, once these changes are merged).
2. **Sign in** at https://share.streamlit.io with GitHub, and let Streamlit see the repository.
3. **Create the app.** Click **Create app** (top right), then **Yup, I have an app**, and fill in:
   - Repository: `eliadeini/TechnionGenAIProject-Barak-Eliad-Roey`
   - Branch: `main`
   - Main file path: `streamlit_app/streamlit_main.py`
   - App URL (optional): a short name, e.g. `tech-recruiting-chatbot`.
4. **Click Advanced settings:**
   - Python version: **3.12** or **3.13**. `requirements.txt` has the CPU torch for these two versions only. With another
     version, the install takes the CUDA torch from PyPI. The default is neither (it was 3.14 in December 2026), so
     choose it here: the version cannot be changed later without deleting the app and deploying again.
   - Secrets: paste the lines below, with your key. Do not add `TECH_DB_CONNECTION_STRING`: the cloud cannot reach
     SQL Server.

     ```toml
     OPENAI_API_KEY = "sk-..."
     EXIT_DTYPE = "bfloat16"
     ```

     Streamlit turns each line into an environment variable before the app starts, as `.env` does locally.
5. **Click Save, then Deploy.** The first build installs `requirements.txt` and takes several minutes. Then the first
   visit shows "Loading the agents and the local Exit Advisor model" for a minute or two. During that time the app
   downloads Qwen2.5-0.5B-Instruct (about 1 GB), creates the calendar and embeds the documents. Later visits are fast.
6. **Check it.** Write a first SMS, e.g. "Hi, I have 4 years of Python. Can we meet next week?", and accept a time.
   This is safe on the cloud: the booking goes to the cloud's SQLite file, not to the team's SQL Server. If something
   fails, the details are in **Manage app** (bottom right of the app) → the logs.
7. **Mind the key.** Every SMS spends the OpenAI key (a conversation stops at 30 messages, `MAX_MESSAGES`). Share
   the link only with the people who need it, and set a monthly budget for the key in the OpenAI dashboard.

Every push to the deployed branch updates the app. The candidate's view is the only view on the cloud: Community Cloud
passes no command-line arguments, so `-- --recruiter` is not available there.

### If the cloud app fails

| Symptom | Cause and fix |
|---|---|
| The build log installs `nvidia-...` packages, or takes very long | The Python version is not 3.12 or 3.13: delete the app and deploy again with one of them (Advanced settings). |
| "This app has gone over its resource limits" | `EXIT_DTYPE = "bfloat16"` is missing in the secrets (app menu → Settings → Secrets), so the Exit model loads in float32. |
| "The chatbot is not available right now" | The logs (Manage app) have the details. Usually `OPENAI_API_KEY` is missing or wrong in the secrets. |
| `Your system has an unsupported version of sqlite3` | `pysqlite3-binary` was not installed: the Python version is not 3.12 or 3.13, or the machine is not x86_64. |
| The logs say the app started, but the page never loads | Not seen yet, but possible: `.streamlit/config.toml` sets `server.address = "localhost"` (bug 23: a local run stays on this computer), and Community Cloud does not override it. If its proxy reaches the app over the network rather than over localhost, delete that line in the deployed branch. A local run then needs `--server.address localhost` to stay private. |
