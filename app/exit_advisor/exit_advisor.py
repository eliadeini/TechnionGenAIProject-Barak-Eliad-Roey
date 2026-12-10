"""The Exit Advisor: should the recruiter's next message end the conversation (End / Stay)?
A local Qwen2.5-0.5B-Instruct with our LoRA adapter (app/fine_tuning/fine_tune.py) runs on the CPU at no cost per
message. LocalExitModel wraps it as a LangChain chat model, so it runs through the AgentExecutor like the others."""
import os
import re
import threading
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.advisors_common import ROOT, AdvisorAgent, format_history
from app.jobs import DEFAULT_JOB, fill
from app.schemas import ExitAdvisorResult

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
# the Hub snapshot the adapter was trained on: a later update of the model does not change it
BASE_MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
EXIT_ADAPTER_DIR = ROOT / "models" / "exit_advisor_lora"   # written by app/fine_tuning/fine_tune.py
# The same adapter on the Hugging Face Hub, at the commit of its upload. The submission ZIP leaves out the weights
# file (35 MB; the ZIP is limited to 10 MB), so the first load downloads it from there into EXIT_ADAPTER_DIR
ADAPTER_REPO_ID = "SanityForFree/exit-advisor-qwen2.5-0.5b-lora"
ADAPTER_REVISION = "c8736d87661c031e7e6c9a2a2bdca130a52d1815"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")

# The system message of the training data too (app/fine_tuning), whose conversations are all about DEFAULT_JOB: the
# adapter learned it with this text, so it stays the same for every job. End / Stay depends on the conversation only
INSTRUCTIONS = fill("""# Identity
You are the Exit Advisor of an SMS recruiting chatbot for a {position} position.

# Instructions
* Read the conversation and decide whether the recruiter's next message should end the conversation.
* Answer End if the candidate agreed to or named a specific interview time, or is not interested, or asked not to be contacted.
* Answer Stay in every other case: the candidate asked a question, described experience, or turned down the offered times.
* Respond with only one word: End or Stay.
""", DEFAULT_JOB)
LABELS = ["End", "Stay"]


def normalize(text):
    """Pull one of our labels out of the model's answer."""
    for label in LABELS:
        if re.search(rf"\b{label}\b", text, re.IGNORECASE):   # a whole word: not the "end" of "depends"
            return label
    return text.strip()


def ensure_adapter(adapter_dir=EXIT_ADAPTER_DIR):
    """Downloads our adapter from the Hub into adapter_dir if its weights file is not there; nothing to do otherwise
    (a clone of the repository has it)."""
    if (Path(adapter_dir) / "adapter_model.safetensors").exists():
        return
    from huggingface_hub import hf_hub_download
    for name in ADAPTER_FILES:
        hf_hub_download(ADAPTER_REPO_ID, name, revision=ADAPTER_REVISION, local_dir=adapter_dir)


def load_pipeline(adapter_dir=EXIT_ADAPTER_DIR):
    """The model as a text-generation pipeline, as in the lesson. adapter_dir=None = the base model (the baseline);
    otherwise the LoRA adapter is merged into it (merge_and_unload), so the pipeline runs a plain model."""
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
        if Path(adapter_dir) == EXIT_ADAPTER_DIR:
            ensure_adapter(adapter_dir)
        model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    return pipeline("text-generation", model=model.eval(), tokenizer=tokenizer)


def predict(pipe, text):
    """One greedy answer for one conversation (the advisor and the eval of fine_tune.py). The system message must be
    identical to the one in the training file (app/fine_tuning/exit_train.jsonl)."""
    messages = [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": text}]
    output = pipe(messages, max_new_tokens=5, do_sample=False)
    return normalize(output[0]["generated_text"][-1]["content"])


class LocalExitModel(BaseChatModel):
    """The fine-tuned model as a LangChain chat model: it answers the last user message (the conversation) with
    predict(), which adds the instructions itself."""

    advisor: Any = None   # the ExitAdvisor, which loads the model on its first call

    @property
    def _llm_type(self):
        return "qwen2.5-0.5b-lora-local"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = next(m.content for m in reversed(messages) if m.type == "human")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.advisor.predict_text(text)))])


class ExitAdvisor(AdvisorAgent):
    def __init__(self, predict=None, memory=None):
        """predict: tests pass a function text -> label."""
        self.pipe = None
        self._predict = predict
        # one load and one answer at a time: the local model is shared by every conversation, and two candidates'
        # turns can run at the same time (app/main.py). An answer takes well under a second
        self._model_lock = threading.Lock()
        super().__init__(tools=[], system_prompt=INSTRUCTIONS, llm=LocalExitModel(advisor=self), memory=memory)

    def load_model(self):
        """Loads the fine-tuned model now (app.main.warm_up); otherwise the first answer loads it."""
        with self._model_lock:
            if self._predict is None and self.pipe is None:   # stays None if loading fails, so the next call tries again
                self.pipe = load_pipeline()

    def predict_text(self, text):
        """One greedy answer for one conversation."""
        if self._predict:
            return self._predict(text)
        self.load_model()
        with self._model_lock:
            return predict(self.pipe, text)

    def ask(self, question, session_id="default"):
        """The Main Agent's tool call (as_tool): decides from the complete conversation of the session."""
        return self.consult(session_id, lambda: self.evaluate(self.conversation(session_id, question)))

    def evaluate(self, conversation) -> ExitAdvisorResult:
        # the answer of the local model (End / Stay), which predict() already normalized
        label = self.runnable.invoke({"input": format_history(conversation)})["output"]
        return ExitAdvisorResult(reply_text=label, should_end=label == "End")
