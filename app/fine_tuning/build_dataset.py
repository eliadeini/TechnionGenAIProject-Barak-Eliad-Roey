"""Builds the train / test files of the Exit Advisor.

Rows are split by CONVERSATION, so two messages of the same conversation never end up on both sides.
The test file holds only original, human-labelled conversations. Synthetic rows go to train only.

Run:  python -m app.fine_tuning.build_dataset
"""
import json
import random
from collections import Counter

from app.consts import PROCESSED_DIR
from app.evaluation.evaluation import decision_points, load_conversations
from app.exit_advisor.exit_advisor import INSTRUCTIONS
from app.memory import format_history

SEED = 42


def exit_label(action):
    return "End" if action == "end" else "Stay"


def split_conversations(conversations):
    """8 train / 7 test conversations, keeping the mix of booked interviews and drop-outs."""
    booked_words = ("confirmed", "booked", "reserved", "looking forward")

    def dropped_out(c):
        return not any(w in c["turns"][-1]["text"].lower() for w in booked_words)

    rng = random.Random(SEED)
    dropouts = [c["conversation_id"] for c in conversations if dropped_out(c)]
    booked = [c["conversation_id"] for c in conversations if not dropped_out(c)]
    rng.shuffle(dropouts)
    rng.shuffle(booked)
    return sorted(booked[:6] + dropouts[:2]), sorted(booked[6:] + dropouts[2:])


# ---------- synthetic rows (train only) ----------

OPENERS = [
    "Hi, thanks for applying for the Python Developer role. Could you tell me about your Python background?",
    "Hello, this is the recruiting team at Tech. What have you built with Python so far?",
    "Good morning! We received your CV for the Python opening. How many years have you worked with Python?",
]
EXPERIENCE = [
    "About six years, mostly FastAPI services.", "Two years with Pandas and a bit of PyTorch.",
    "I build data pipelines in Python, four years now.", "I am a junior, one year of Django so far.",
    "Seven years, half of them leading a small team.", "I automate QA with Python and pytest.",
]
OFFERS = [
    "Would Sunday at 12 PM or Tuesday at 4 PM suit you for an interview?",
    "Our team lead is free Thursday at 9 AM or Friday at 1 PM. Which do you prefer?",
    "Can we meet on Wednesday at 3 PM?",
    "I can offer you Tuesday at 9 AM, Wednesday at 12 PM or Thursday at 5 PM.",
]
ACCEPT = [
    "Thursday at 9 is perfect, thanks.", "Let's go with the second option, 4 PM Tuesday.", "Yes, 3 PM on Wednesday suits me.",
    "Great, put me down for Friday 1 PM.", "Sunday noon it is.", "Wed 12 PM please, see you there.",
    "OK, I'll be there Tuesday at 9.", "Could we do Friday at 2 PM instead? I am free then.",
    "I'd rather come on Sunday at 10 AM.", "The first one is good for me.", "Confirmed, thank you!", "That time is fine with me.",
]
DECLINE = [
    "I accepted another offer last week, so I am out.", "Thanks, but I decided to stay at my current job.",
    "Please delete my number and don't write to me again.", "Not relevant anymore, sorry.", "I'd like to withdraw my application.",
    "STOP", "I found a job already, good luck with the search.", "This role is not for me, thank you anyway.",
    "I asked you before to leave me alone.", "I am moving abroad next month so I have to drop out.",
    "I'll pass, the role is too junior for me.", "Unsubscribe me please.",
]
QUESTIONS = [
    "Before we set a time, is the position remote?", "What is the salary range?", "Which frameworks does the team use?",
    "How big is the team?", "Is a degree mandatory?", "Do you help with relocation?", "Will I work with machine learning models?",
    "Thursday works, but first tell me what the job includes.", "Sounds good. What does the interview look like?",
    "Is knowledge of JavaScript required?", "Who would I report to?", "Can a student apply?",
]
RESCHEDULE = [
    "None of these hours fit me, anything later in the week?", "I work mornings, do you have an afternoon slot?",
    "I can't do Thursday. What else is open?", "Sorry, I am on vacation that week. Maybe the one after?",
    "Both are taken for me.", "Wednesday is a problem, I have an exam.", "I'm busy then, please suggest other times.",
    "Not those days. Any chance for next week?",
]
INTEREST = [
    "I'd be glad to meet the team.", "Yes, I'm interested, when can we talk?", "Sure, please send me the available times.",
    "Happy to continue the process.", "I stopped working with Java and moved fully to Python.", "I ended my last project in March.",
    "I left my previous job two months ago and I'm looking for a new one.", "I also know SQL and MongoDB.",
]

# (messages, label, number of rows, does the last message come after an interview offer? None = sometimes)
PLAN = [
    (ACCEPT, "End", 24, True), (DECLINE, "End", 24, None), (QUESTIONS, "Stay", 18, None),
    (RESCHEDULE, "Stay", 16, True), (INTEREST, "Stay", 12, False), (EXPERIENCE, "Stay", 10, False),
]


def synthetic_rows():
    rng = random.Random(SEED)
    rows = {}

    for bank, label, n, after_offer in PLAN:
        for i in range(n):
            turns = [("Recruiter", rng.choice(OPENERS))]
            if (rng.random() < 0.6) if after_offer is None else after_offer:
                turns += [("Candidate", rng.choice(EXPERIENCE)), ("Recruiter", rng.choice(OFFERS))]
            turns.append(("Candidate", bank[i % len(bank)]))

            text = "\n".join(f"{speaker}: {t}" for speaker, t in turns)
            rows[text] = {"conversation_id": None, "text": text, "label": label}

    rows = list(rows.values())
    rng.shuffle(rows)
    return rows


# ---------- files ----------

def original_rows(conversations, ids):
    return [
        {"conversation_id": p["conversation_id"], "turn_id": p["turn_id"], "text": format_history(p["history"]),
         "last_message": p["last_message"], "label": exit_label(p["label"])}
        for c in conversations if c["conversation_id"] in ids for p in decision_points(c)
    ]


def to_chat(row):
    return {"messages": [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": row["text"]},
        {"role": "assistant", "content": row["label"]},
    ], "conversation_id": row["conversation_id"]}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    conversations = load_conversations()
    train_ids, test_ids = split_conversations(conversations)

    train = original_rows(conversations, train_ids) + synthetic_rows()
    test = original_rows(conversations, test_ids)

    write_jsonl(PROCESSED_DIR / "exit_train.jsonl", [to_chat(r) for r in train])
    write_jsonl(PROCESSED_DIR / "exit_test.jsonl", [{"item": r} for r in test])
    (PROCESSED_DIR / "split.json").write_text(json.dumps({"train": train_ids, "test": test_ids}), encoding="utf-8")
    return train, test, train_ids, test_ids


if __name__ == "__main__":
    train, test, train_ids, test_ids = build()
    original = sum(r["conversation_id"] is not None for r in train)
    seen = {r["text"].split("Candidate: ")[-1] for r in train}

    print("train conversations:", train_ids)
    print("test conversations: ", test_ids)
    print("train:", len(train), dict(Counter(r["label"] for r in train)), f"({original} original + {len(train) - original} synthetic)")
    print("test: ", len(test), dict(Counter(r["label"] for r in test)))
    print("identical rows in train and test:", len({r["text"] for r in train} & {r["text"] for r in test}))
    print("test rows whose last message also appears in train:", sum(r["last_message"] in seen for r in test))
