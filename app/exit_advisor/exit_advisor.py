"""Conversation Exit Advisor.

Evaluates whether it is appropriate to end the conversation, so that
uninterested candidates (e.g. already found a job) are not unnecessarily
followed up with. Backed by a fine-tuned model trained to detect conversation
scenarios that are expected to conclude.

The model is a local Qwen2.5-0.5B-Instruct with our LoRA adapter, trained with TRL's SFTTrainer
(app/fine_tuning/fine_tune.py): it runs on the CPU and costs nothing per message. Like the other advisors it inherits BaseAgent: LocalExitModel wraps
the fine-tuned model as a LangChain chat model, so it runs through the same AgentExecutor.
"""
import os
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.advisors_common import (BASE_MODEL_ID, BASE_MODEL_REVISION, EXIT_ADAPTER_DIR, AdvisorAgent,
                                 ExitAdvisorResult, format_history)

INSTRUCTIONS = """# Identity
You are the Exit Advisor of an SMS recruiting chatbot for a Python Developer position.

# Instructions
* Read the conversation and decide whether the recruiter's next message should end the conversation.
* Answer End if the candidate agreed to or named a specific interview time, or is not interested, or asked not to be contacted.
* Answer Stay in every other case: the candidate asked a question, described experience, or turned down the offered times.
* Respond with only one word: End or Stay.
"""
LABELS = ["End", "Stay"]


def normalize(text):
    """Pull one of our labels out of the model's answer."""
    for label in LABELS:
        if label.lower() in text.lower():
            return label
    return text.strip()


def load_pipeline(adapter_dir=EXIT_ADAPTER_DIR):
    """The model as a text-generation pipeline, as in the lesson. adapter_dir=None = the base model (the baseline).

    The adapter is kept separate (a few MB in Git) and merged into the base model here with merge_and_unload(),
    so the pipeline runs a normal model. The base model download is pinned to one revision."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    from transformers.utils import logging

    logging.set_verbosity_error()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REVISION)
    # EXIT_DTYPE=bfloat16 needs less memory (measured on Windows: about 2.5 GB -> 1.6 GB), for small hosts
    dtype = getattr(torch, os.getenv("EXIT_DTYPE", "float32"))
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REVISION, dtype=dtype)
    if adapter_dir is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    return pipeline("text-generation", model=model.eval(), tokenizer=tokenizer)


def predict(pipe, text):
    """One greedy answer for one conversation. Used by the advisor and by the eval in app/fine_tuning/fine_tune.py.
    The system message must be IDENTICAL to the one in the training file (app/fine_tuning/exit_train.jsonl)."""
    messages = [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": text}]
    output = pipe(messages, max_new_tokens=5, do_sample=False)
    return normalize(output[0]["generated_text"][-1]["content"])


class LocalExitModel(BaseChatModel):
    """The fine-tuned model as a LangChain chat model. It answers the last user message (the conversation)
    exactly like predict(): the same instructions as the system message, greedy decoding, 5 new tokens."""

    advisor: Any = None   # the ExitAdvisor, which loads the model on its first call

    @property
    def _llm_type(self):
        return "qwen2.5-0.5b-lora-local"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = next(m.content for m in reversed(messages) if m.type == "human")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.advisor.predict_text(text)))])


class ExitAdvisor(AdvisorAgent):
    """Confirms whether ending the conversation is the right call."""

    def __init__(self, adapter_dir=EXIT_ADAPTER_DIR, predict=None, memory=None):
        """adapter_dir=None loads the base model without fine-tuning (the baseline).
        predict: tests pass a function text -> label instead of loading the model."""
        self.adapter_dir = adapter_dir
        self.pipe = None
        self._predict = predict
        super().__init__(tools=[], system_prompt=INSTRUCTIONS, use_memory=False, llm=LocalExitModel(advisor=self),
                         memory=memory)

    def _load(self):
        # set only when it loaded: if the adapter failed to load, the next call tries again instead of using the base model
        self.pipe = load_pipeline(self.adapter_dir)

    def predict_text(self, text):
        """One greedy answer for one conversation."""
        if self._predict:
            return self._predict(text)
        if self.pipe is None:
            self._load()   # loaded on the first call, so the app starts fast
        return predict(self.pipe, text)

    def ask(self, question, session_id="default"):
        """The Main Agent's tool call (as_tool): decides from the complete conversation of the session."""
        return self.consult(session_id, lambda: self.evaluate(self.conversation(session_id, question)))

    def evaluate(self, conversation) -> ExitAdvisorResult:
        """Decide whether ending the conversation is appropriate. Reads the complete conversation."""
        label = normalize(self.runnable.invoke({"input": format_history(conversation)})["output"])
        return ExitAdvisorResult(reply_text=label, should_end=label == "End")
