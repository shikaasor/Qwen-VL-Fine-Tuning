# Qwen-VL Fine-Tuning Pipeline for Complex Table Extraction

QLoRA fine-tuning of **Qwen3-VL-2B-Instruct** to extract structured JSON from noisy, phone-captured documents — a proxy pipeline for SnapiForm's HMIS forms, demonstrated on CORD-v2. `Qwen3-VL-finetune.ipynb` runs end-to-end on a free-tier T4 (Kaggle/Colab); no HF token needed — model and dataset are public.

## LoRA target modules

`target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]` — the language model's attention projections only. Table extraction is a behavior adaptation, not knowledge injection: the model must learn to relate cells to headers to JSON keys, and that relational routing lives in attention. I verified against the printed module tree that the vision tower names its attention `qkv`/`proj`, so these substrings cannot accidentally attach adapters to it — the pretrained vision encoder already reads documents well; what needs adapting is how its output becomes JSON. The resulting 6.4M trainable parameters (0.30%) match the predicted count exactly, confirming adapters landed only where intended.

## How the data formatting helps Qwen-VL understand tables

Each sample is a two-turn conversation: image plus a fixed **schema-contract prompt** → compact ground-truth JSON. The prompt enumerates every allowed key and the omit-if-absent rule, so model capacity goes to reading tables, not inferring output format from few examples. Targets are nested JSON mirroring table logic — rows become list items, hierarchy becomes nesting — so training supervises structure directly. Images pass through Qwen-VL's dynamic-resolution processor under an explicit pixel budget that preserves native aspect ratio, keeping row/column geometry intact. Labels are masked to −100 outside the JSON completion, concentrating every gradient on structured extraction.

I chose the HF `Trainer` with a custom collator over TRL's `SFTTrainer`: multimodal batching and prompt masking are the core of this task, and I wanted them explicit and verifiable (see the collator sanity-check cell).
