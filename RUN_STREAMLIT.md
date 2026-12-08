# Running the Streamlit app locally (Windows)

Instructions for a coding assistant (Claude) helping a teammate run the SMS recruiting chatbot on their own PC.
Follow the steps in order. Run every command from the **project root** (the folder that has `app/`, `streamlit_app/`
and `requirements.txt`).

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

### 3. SQL Server and the `Tech` database (once)

1. Install "ODBC Driver 17 for SQL Server" from Microsoft.
2. Have SQL Server running: LocalDB (`sqllocaldb info` lists `MSSQLLocalDB`) or a full SQL Server.
3. Run `db_Tech.sql` once (SSMS, Azure Data Studio, or `sqlcmd -S "(localdb)\MSSQLLocalDB" -i db_Tech.sql`).
   It **drops and recreates** the `Tech` database, so warn the person before running it again on a database that
   already has bookings.

The script fills `dbo.Schedule` with the days of 2024 only. When the app starts, it adds the days up to 30 days from
today by the same rules (it only inserts rows; existing rows and bookings stay).

### 4. The embedding step (once)

```powershell
python -m app.embedding.embedding
```

It splits `data/Python Developer Job Description.pdf` into chunks and stores them in Chroma with OpenAI embeddings.
It prints the number of chunks. Run it again only if the Chroma folder was deleted.

### 5. Tests (optional but recommended)

```powershell
python -m pytest -q
```

Expected: all tests pass (58 at the time of writing). They need no API key, no internet and no SQL Server.

### 6. Start the app

```powershell
streamlit run streamlit_app/streamlit_main.py
```

The browser opens at http://localhost:8501. The first start shows "Loading the agents and the local Exit Advisor
model" for a while: it downloads the base model the first time, extends the calendar, and loads the model.

## Using the app

- You play the candidate: write the first SMS. The bot answers in the language you write in (the UI is in English).
- The sidebar sets the time of the conversation's first SMS: now by default, or a day in 2024 to replay the
  course's conversations (`data/sms_conversations.json`). Later SMS add the real time that has passed.
- "New conversation" starts a new session. "Show the agents' work" shows the action (continue / schedule / end) and
  which advisors were consulted.
- An agreed slot is booked in `dbo.Schedule` (available = 0), and the UI shows "Interview booked".

## Common problems

| Symptom | Cause and fix |
|---|---|
| "The chatbot could not start" | The details are in the terminal running Streamlit. Usually `OPENAI_API_KEY` is missing in `.env`. It can also be SQL Server or the Exit model. |
| `pyodbc ... Data source name not found` or `IM002` | ODBC Driver 17 is not installed, or the driver name in `TECH_DB_CONNECTION_STRING` is wrong. |
| `Login failed` / `Cannot open database "Tech"` / LocalDB errors | `db_Tech.sql` was not run, LocalDB is not installed, or the server name is wrong. Set `TECH_DB_CONNECTION_STRING`. |
| `The job description is not in Chroma yet` | Run step 4. |
| `400 ... reasoning_effort ... gpt-6-luna` | An old copy of `app/base_agent/base_agent.py`. Pull the latest `main`. |
| Very slow first start, or out of memory | First-time model download, or too little RAM. Set `EXIT_DTYPE=bfloat16`. |
| No free slots offered | The search covers up to 30 days from today (or 2024, if the sidebar date is in 2024). Restart the app to extend the calendar again. |
| `ModuleNotFoundError: No module named 'app'` | The command was not run from the project root, or the virtual environment is not active. |

## Other entry points

- Terminal chat without Streamlit: `python -m app.main`
- Evaluation notebook (calls OpenAI, about $0.08): `tests/test_evals.ipynb`
