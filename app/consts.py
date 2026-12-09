DEFAULT_MODEL = "gpt-6-luna"

# gpt-6-luna calls tools in Chat Completions only with reasoning_effort="none"; gpt-4o rejects the parameter,
# so a model that is not listed here gets no reasoning_effort at all
REASONING_EFFORT = {"gpt-6-luna": "none"}

# The open jobs, their main skills and technologies: app/jobs.py
