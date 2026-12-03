---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:Qwen/Qwen2.5-0.5B-Instruct
- lora
- transformers
---

# Exit Advisor: Qwen2.5-0.5B-Instruct + LoRA

The Exit Advisor of the recruiting chatbot. It reads the SMS conversation with a candidate and answers one word:
**End** (an interview time was agreed, or the candidate is not interested) or **Stay**.

| | |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B-Instruct`, runs on the CPU |
| Adapter | LoRA, r=16, alpha=32, dropout 0.05, on the q/k/v/o and gate/up/down projections. Only the answer tokens are trained |
| Training data | 122 rows: the 24 decision points of the 8 train conversations of `sms_conversations.json`, and 98 synthetic rows (train only). 67 Stay, 55 End |
| Training | 3 epochs, batch 1 with 4 accumulation steps, learning rate 2e-4 (linear), seed 42. The number of epochs was chosen by group 4-fold cross-validation on the train conversations: 66.7%, 95.8% and 100% after 1, 2 and 3 epochs |
| Test | The 20 decision points of the 7 test conversations, never trained on: 95% (TN 12, FP 1, FN 0, TP 7). The base model without the adapter: 65%, like the always-Stay benchmark |

Built by `python -m app.fine_tuning.build_dataset` and `python -m app.fine_tuning.fine_tune`. `app/exit_advisor/exit_advisor.py`
loads it and merges it into the base model. The system message, `app/exit_advisor/exit_advisor.txt`, is the same in training
and in use. `tests/test_evals.ipynb` shows the evaluation with charts.
