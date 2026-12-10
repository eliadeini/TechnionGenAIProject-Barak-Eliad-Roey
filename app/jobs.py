"""The open job: the course's Python Developer (data/Python Developer Job Description.pdf). A conversation is about
one job: the one the candidate named (the Main Agent's choose_job tool, kept in ConversationStore.jobs of app/main.py),
or DEFAULT_JOB. No prompt names a job, a skill or a technology itself: they take them from the conversation's job
(fill)."""
from dataclasses import dataclass

# The job of the course's conversations (data/sms_conversations.json) and of the job description PDF. A candidate who
# names no job applies to it
DEFAULT_CODE = "Python Dev"


@dataclass(frozen=True)
class Job:
    code: str         # the position in dbo.Schedule (db_Tech.sql has Python Dev, Sql Dev, Analyst and ML)
    title: str
    skill: str        # the main skill: a candidate who worked with it, or with the stack, is offered interview times
    stack: str        # the technologies of the job, from its job description

    def line(self):
        """'Python Dev: Python Developer', for the list of open jobs"""
        return f"{self.code}: {self.title}"


# Only what the PDF says: its title, and the tools of its "Required skills" (it names no location, work model or salary,
# so the Info Advisor answers those from the PDF itself)
JOBS = {DEFAULT_CODE: Job(code=DEFAULT_CODE, title="Python Developer", skill="Python",
                          stack="Python, NumPy, SciPy, pandas, Dask, spaCy, NLTK, scikit-learn, PyTorch, HTML, CSS, "
                                "JavaScript, SQL, NoSQL")}
DEFAULT_JOB = JOBS[DEFAULT_CODE]


def fill(prompt, job=DEFAULT_JOB):
    """The prompt with {position}, {skill} and {stack} of the job. Other {...} fields stay for the prompt template."""
    return prompt.replace("{position}", job.title).replace("{skill}", job.skill).replace("{stack}", job.stack)
