"""The open jobs: data/jobs/jobs.csv, and a Markdown file per job. A conversation is about one job: the one the
candidate named (the Main Agent's choose_job tool, kept in ConversationStore.jobs of app/main.py), or DEFAULT_JOB.
No prompt names a job, a skill or a technology itself: they take them from the conversation's job (fill)."""
import csv
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS_TABLE = ROOT / "data" / "jobs" / "jobs.csv"
# The job of the course's conversations (data/sms_conversations.json) and of the job description PDF. A candidate who
# names no job applies to it
DEFAULT_CODE = "Python Dev"


@dataclass(frozen=True)
class Job:
    code: str         # the position in dbo.Schedule (db_Tech.sql has Python Dev, Sql Dev, Analyst and ML)
    title: str
    field: str
    seniority: str
    location: str
    work_model: str
    salary_min: int
    salary_max: int
    file: Path        # the job's Markdown page, embedded for the Info Advisor (app/embedding)
    skill: str        # the main skill: a candidate who worked with it, or with the stack, is offered interview times
    stack: str        # the technologies of the job: the "Tech stack" section of its page

    def line(self):
        """'AppSec Eng: Application Security Engineer (Senior, Tel Aviv)', for the list of open jobs"""
        return f"{self.code}: {self.title} ({self.seniority}, {self.location})"


def section(page, name):
    """The text under '## name' in a job page, up to the next heading."""
    lines = page.splitlines()
    start = lines.index(f"## {name}") + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    return " ".join(line.strip() for line in lines[start:end] if line.strip())


def load_jobs(table=JOBS_TABLE):
    """code -> Job, in the order of the table."""
    jobs = {}
    with open(table, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            page = ROOT / row["file"]
            jobs[row["job_code"]] = Job(
                code=row["job_code"], title=row["title"], field=row["field"], seniority=row["seniority"],
                location=row["location"], work_model=row["work_model"], salary_min=int(row["salary_min"]),
                salary_max=int(row["salary_max"]), file=page, skill=row["main_skill"],
                stack=section(page.read_text(encoding="utf-8"), "Tech stack"))
    return jobs


JOBS = load_jobs()
DEFAULT_JOB = JOBS[DEFAULT_CODE]


def fill(prompt, job=DEFAULT_JOB):
    """The prompt with {position}, {skill} and {stack} of the job. Other {...} fields stay for the prompt template."""
    return prompt.replace("{position}", job.title).replace("{skill}", job.skill).replace("{stack}", job.stack)
