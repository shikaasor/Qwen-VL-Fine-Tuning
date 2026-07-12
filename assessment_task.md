# Qwen-VL Fine-Tuning Pipeline for Complex Table Extraction

## Context

PATH's SnapiForm processes millions of mobile-captured HMIS (Health Management Information System) forms. A major bottleneck is extracting structured data from complex, nested, and sometimes noisy tables.

We are fine-tuning Qwen-VL to accurately parse these specific table structures and output clean JSON/Markdown.

## Objective

Design and write a production-ready fine-tuning pipeline for Qwen-VL using Hugging Face `transformers`, `peft`, and `trl`.

We want to evaluate how you:

- Structure multimodal training data
- Configure parameter-efficient fine-tuning (PEFT)
- Set up the training loop for a multimodal model specialized in understanding complex table structures and extracting structured representations from high-resolution health forms

## Instructions

### 1. Data Formatting

Write the data-loading and formatting logic.

Show exactly how you process the images and ground-truth text into the specific multimodal chat template required by Qwen-VL.

### 2. Model & PEFT Configuration

Load the base Qwen-VL model and configure LoRA/QLoRA.

Explicitly define your `LoraConfig`, including:

- Rank (`r`)
- Alpha (`lora_alpha`)
- Dropout (`lora_dropout`)
- Target modules (`target_modules`)

### 3. Training Setup

Define your training arguments (for example, using `SFTTrainer` or a custom PyTorch training loop).

Include optimizations for memory efficiency, such as:

- 4-bit or 8-bit quantization using `bitsandbytes`
- Gradient checkpointing

### 4. Handling Complex Tables

In your code or comments, explain how your pipeline accounts for complex, high-resolution tables.

Examples include:

- Image resolution limits
- Aspect ratio preservation
- Table tiling or chunking strategies
- Any other approach used to preserve table structure and readability

## Constraints & Deliverables

- **No need to train to convergence.**
  We are evaluating your pipeline architecture, code quality, and architectural decisions—not the final model weights.

- **GPU resources are not required.**
  If you lack GPU resources, a robust, syntactically correct, and logically sound implementation is perfectly acceptable.

## Deliverable

Submit a GitHub repository containing:

- A single Jupyter Notebook implementing the complete pipeline
- A `README.md` (maximum **300 words**) explaining:
  - Your choice of LoRA target modules
  - How your data formatting helps Qwen-VL understand complex table structures
- Any additional files required to run and review the implementation