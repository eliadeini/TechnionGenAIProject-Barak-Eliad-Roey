DEFAULT_MODEL = "gpt-6-luna"

# gpt-6-luna calls tools in Chat Completions only with reasoning_effort="none"; gpt-4o rejects the parameter,
# so a model that is not listed here gets no reasoning_effort at all
REASONING_EFFORT = {"gpt-6-luna": "none"}

# The open position. No prompt names a position or a skill itself: they all take them from here (for_the_position).
# For another position change these two, the job description (app/embedding), the position in the calendar
# (app/tools/calendar_tools.py) and the Exit Advisor's training data (app/fine_tuning), whose system message must
# stay identical to the Exit Advisor's prompt.
POSITION_TITLE = "Python Developer"
MAIN_SKILL = "Python"   # a candidate gets interview times only after describing work of their own with it


def for_the_position(prompt):
    """The prompt with {position} and {skill} filled in. Other {...} fields stay for the prompt template."""
    return prompt.replace("{position}", POSITION_TITLE).replace("{skill}", MAIN_SKILL)
