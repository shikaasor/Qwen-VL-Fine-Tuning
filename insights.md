# Qwen3-VL Fine-Tuning — Interview Prep Notes

Running notes from hands-on practice fine-tuning Qwen3-VL 3B on CORD-v2, as prep for technical interview discussions on the SnapiForm/HMIS Qwen2-VL pipeline.

## Image Preprocessing: Aspect Ratio & Pixel Budget

**Context:** Working with CORD-v2 receipt images (864×1296px — tall, narrow, non-standard aspect ratio typical of document/receipt photography).

**Key insight:** Qwen3-VL (like Qwen2-VL before it) does **not** require fixed-size image inputs. It uses a dynamic-resolution vision encoder — the `AutoProcessor` automatically resizes each image to fit within a pixel budget while **preserving native aspect ratio**, then splits it into patches. No manual resize/pad step needed before training.

**What actually needs controlling:** the pixel budget, via `min_pixels` / `max_pixels` on the processor. This directly determines how many visual tokens each image produces — which eats into context length and VRAM.

```python
from transformers import AutoProcessor

processor = AutoProcessor.from_pretrained(
    "Qwen/Qwen3-VL-3B-Instruct",
    min_pixels=256 * 28 * 28,   # ~200k pixel floor
    max_pixels=1024 * 28 * 28,  # ~800k pixel ceiling
)
```

**Practical trade-off:** A receipt at 864×1296 (~1.12M px) is on the larger side for a 3B model on a free-tier Colab T4. Left uncapped, this produces a lot of visual tokens per sample and risks OOM once batching + gradient accumulation are added. Capping `max_pixels` down loses fine detail on small text, but is the right first move to get a pipeline training end-to-end before optimizing for resolution/accuracy.

**Verification step:** Before writing the full collator, run one image through the processor and inspect `pixel_values.shape` (or the resulting image token count) to know exactly what's being fed to the model.

**Interview angle:** This is a good talking point for contrasting dynamic-resolution ViT architectures (Qwen-VL family) against fixed-input-size vision encoders — relevant to explaining why HMIS form photos (also non-standard, variable aspect ratios, phone-camera captures) don't need a rigid preprocessing pipeline the way older CNN-based OCR systems did.

## Constructing a Document-Extraction Dataset From Scratch (CORD as reference case)

Walking through how a dataset like CORD-v2 would be built, and what changes when applying the same process to HMIS forms.

### 1. Define the target schema first, not last

Decide the exact JSON structure before collecting any images. CORD: `menu` (list), `sub_total` (dict), `total` (dict) — fixed set of *possible* keys, but not every receipt uses all of them.

**Key design decision:** decide up front whether missing fields are *omitted* or *present with null/empty values*. CORD omits them (confirmed by inspecting `sub_total` across samples — some have `service_price`/`etc`/`tax_price`, some don't). This pushes complexity onto extraction/eval code downstream — worth deciding deliberately, not by default.

For HMIS: this is the DHIS2/LAMISPlus field taxonomy. Retrofitting a schema after annotation is painful — lock it down first.

### 2. Collect raw images matching real deployment conditions

CORD's receipts are phone photos, not clean scans — because that's the real-world inference condition. Training on clean scans while deploying against phone photos creates a train/inference mismatch that tanks real-world accuracy.

**Rule:** collect images the same way end users will actually produce them (same lighting variance, angles, devices).

### 3. Annotation: raw OCR layer + clean parse layer, separately

CORD's two-layer structure isn't accidental:

- **`valid_line`** — word + bounding box + category. Useful for detection/OCR-adjacent training or spatial grounding / hallucination-checking later.
- **`gt_parse`** — the clean, aggregated target. This is the actual VLM fine-tuning target.

Typical workflow: OCR the document (semi-automated) → annotators correct/label word groups by field category (produces `valid_line`) → a downstream script aggregates `valid_line` into `gt_parse`. Most of the engineering effort lives in that aggregation step, not manual JSON typing.

### 4. Annotation tooling and guidelines

Need an annotation tool (Label Studio or custom) plus a **written annotation guideline doc** covering edge cases: illegible handwriting, crossed-out values, multiple values in one field, blank fields. Without this, annotators make inconsistent silent decisions and no model can fully learn the resulting noisy ground truth.

### 5. Quality control pass

Multiple annotators per document (or spot-check sampling) with a reconciliation/review step. CORD describes itself as "human-verified" — this step isn't optional for a trustworthy ground truth dataset.

### 6. Split by document diversity, not randomly

Random splitting leaks near-duplicate layouts into train/test when documents share a source template (e.g. same facility, same printer) — inflates eval scores. Split by source/facility/template group when that structure exists.

### Applying this to the HMIS case specifically

- Receipts → scanned/photographed HMIS forms
- `menu`/`sub_total`/`total` → HMIS field taxonomy (patient ID, visit date, test results, etc. — whatever SnapiForm's target schema is)
- **Bootstrap advantage over CORD:** existing DHIS2/LAMISPlus records may already hold partially-structured ground truth. Worth checking whether a first-pass `gt_parse` can be auto-generated from existing database records, with annotators *correcting* rather than *creating from nothing* — much faster than CORD's from-scratch annotation process.
- **Split consideration:** with a limited number of source facilities, splitting by facility (not randomly) is likely necessary to get an honest eval.

## Instruct vs Base/Pretrained Model — Why Instruct for Fine-Tuning

The base/pretrained model has only been trained on next-token prediction over raw text+image data — it's never been taught the conversational chat format (`{"role": "user", ...}`, system/user/assistant turns). Feeding it a chat-templated prompt doesn't reliably work as "answer this" — it often just continues the text pattern rather than producing a clean, on-task response.

The **Instruct** variant has already been through instruction-tuning (usually RLHF/DPO-style alignment on top) specifically to follow the chat format and respond helpfully to a direct instruction.

**Why this matters for extraction tasks (receipts, HMIS forms):** starting from base would mean fighting two problems at once — teaching it to follow instructions *and* teaching it the extraction schema. Starting from Instruct means the fine-tuning budget goes entirely toward the task-specific behavior, since instruction-following is already there.

**When base/pretrained would actually make sense instead:** only for continued pretraining on a large domain corpus (hundreds of thousands+ examples) where you want to reshape the model's foundational knowledge before instruction-tuning it yourself — a much bigger undertaking than a QLoRA fine-tune on a few hundred/thousand labeled examples.

## Official Docs Reference

- **Transformers model docs (API reference):** https://huggingface.co/docs/transformers/model_doc/qwen3_vl
- **Model card (practical usage examples):** https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct — swap the size in the URL for other variants (`-3B-Instruct`, `-8B-Instruct`, etc.)

Model card is best for copy-pasteable usage examples day-to-day; the docs page has the fuller API reference (constructor args, class hierarchy) for anything the model card doesn't cover.

**Correct inference pattern (confirmed from HF docs, corrects an earlier assumption):**

```python
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

model = Qwen3VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-VL-3B-Instruct",
    dtype="auto",
    device_map="auto",
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-3B-Instruct")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": sample["image"]},  # PIL image or URL goes directly here
            {"type": "text", "text": sample["prompt"]},
        ],
    }
]

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
)
```

Key correction from an earlier draft: model class is `Qwen3VLForConditionalGeneration` (not generic `AutoModel`), and the image goes directly in the content dict rather than as a separate `processor(text=..., images=...)` call — `apply_chat_template` with `tokenize=True, return_dict=True` handles both in one step.

**Known gap:** this covers the documented *inference* pattern. Training-specific concerns (e.g. masking prompt tokens so loss only applies to the completion) aren't part of the model card/docs — that's `Trainer`/`SFTTrainer`-side code to write and test separately.

## Label Masking for Causal LM Fine-Tuning (the -100 convention)

### The core concept

Causal language model training works by predicting the next token at every position and comparing against the true next token (`labels`) to compute loss. By default, `labels` is just a copy of `input_ids`.

### Why that breaks for chat-templated instruction data

A templated training sample looks like:

```
<|im_start|>user <|vision_start|><|image_pad|>...<|vision_end|>Extract all line items...<|im_end|>
<|im_start|>assistant {"menu": [...], "sub_total": {...}, "total": {...}}<|im_end|>
```

If `labels = input_ids` unmodified, the model is penalized for failing to predict the **instruction text** ("Extract", "all", "line", "items"...) — which is nonsensical, since that text is input you wrote, never something the model should learn to generate. It also wastes gradient budget: the model spends updates re-learning to reproduce a fixed instruction sentence instead of concentrating entirely on the JSON extraction task.

### The fix: -100 masking

PyTorch's cross-entropy loss has a built-in convention: any label position set to `-100` is ignored — no loss computed, no gradient flows. So:

1. Start with `labels = input_ids.clone()`
2. Set every **prompt** position (system tokens, image tokens, instruction text, `<|im_start|>assistant` role marker) to `-100`
3. Leave the **completion** portion (JSON output + closing `<|im_end|>`) untouched — only these positions actually train the model

### Image tokens are part of the masked prompt too

The `<|image_pad|>` tokens are part of the *input* the model conditions on, not something it's asked to predict. They get masked to `-100` along with the rest of the prompt — the model is trained to predict text *given* the image, not to "predict" the image itself.

### Why this matters especially with a small dataset (600 examples)

Without correct masking, fine-tuning signal gets diluted — gradient steps go toward re-learning the fixed instruction wording instead of concentrating on the actual field-extraction behavior being taught.

### Implementation subtlety

To build the mask correctly, you need the exact token index where the assistant's completion starts. Reliable approach: template the **prompt-only** portion separately (with `add_generation_prompt=True`, no completion included), tokenize it, and use its length as the cutoff index. More reliable than searching for a text pattern like "assistant" inside `input_ids`, since that string could theoretically appear inside the JSON completion itself.

### Masking function

```python
import copy

def create_labels(sample, processor):
    # Full sequence: prompt + completion
    full_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": sample["image"]},
                {"type": "text", "text": sample["prompt"]},
            ],
        },
        {
            "role": "assistant",
            "content": sample["completion"],
        },
    ]

    full_inputs = processor.apply_chat_template(
        full_messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
    )

    # Prompt-only sequence (used purely to find the cutoff length)
    prompt_only_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": sample["image"]},
                {"type": "text", "text": sample["prompt"]},
            ],
        }
    ]

    prompt_only_inputs = processor.apply_chat_template(
        prompt_only_messages,
        tokenize=True,
        add_generation_prompt=True,  # includes the '<|im_start|>assistant' marker, matching where completion begins in the full sequence
        return_dict=True,
        return_tensors="pt",
    )

    prompt_len = prompt_only_inputs["input_ids"].shape[1]

    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100

    full_inputs["labels"] = labels
    return full_inputs
```

### Sequencing: when masking happens relative to templating

Masking happens **after** creating the full input template, not before or as a separate independent step. The order is:

1. Template + tokenize the **full** conversation (prompt + completion) → gives `input_ids`, `attention_mask`, `pixel_values`, `image_grid_thw`
2. Separately template + tokenize the **prompt-only** portion (with `add_generation_prompt=True`) purely to measure its token length — this is a throwaway computation, its `input_ids` aren't used directly, only `.shape[1]`
3. Clone the full sequence's `input_ids` into `labels`, then mask everything up to that measured prompt length with `-100`

The masking function *depends on* the templated output — you can't build `labels` without already having `input_ids` to copy and measure against.

## Collator & Batching Insights

### 1. Patches vs. image tokens (the 2×2 merge)

`pixel_values`/`image_grid_thw` reflect raw vision-encoder **patches**, not the final "image token" count consumed in the language model's sequence. Qwen's vision encoder merges patches in 2×2 blocks before they become image tokens in `input_ids`.

Worked example from a real sample: `image_grid_thw = [1, 68, 44]` → `68 × 44 = 2992` raw patches → `2992 ÷ 4 = 748` actual image tokens in the LLM sequence. A 1452-token total sequence then breaks down as roughly 748 image tokens + ~700 text tokens (prompt + completion).

**Why this matters:** when estimating context length / token budget for batching, patch count alone overstates the real sequence-length cost by 4x — need to divide by 4 to get the true image-token contribution.

### 2. Why images are concatenated, not padded, in a batch

Text sequences (`input_ids`, `attention_mask`, `labels`) get right-padded to the batch's max length — standard approach for variable-length sequences.

**Images work completely differently.** `pixel_values` for a batch is all images' patches flattened and concatenated end-to-end (not padded to a common size), with `image_grid_thw` (one `[t,h,w]` row per image) telling the model where each image's patches start and end so it can reconstruct them internally.

This is a direct consequence of the dynamic-resolution architecture (see earlier note on aspect ratio/pixel budget) — there's no fixed "image size" to pad to, so image batching and text batching need entirely separate handling in the collate function.

Confirmed via shapes on a batch of 3: `pixel_values: [9092, 1536]` (3 images' patches concatenated, different counts per image since receipts have different dimensions), `image_grid_thw: [3, 3]` (one grid-shape row per image).

### 3. Padding in `labels` must use -100, not the tokenizer's pad token id

Same `-100`-ignore mechanism as prompt-masking, but for a different reason: if pad tokens were left in `labels` with their real token id, the model would be trained to "predict padding" — pure noise dragging on the loss.

**General rule:** any position in `labels` the model shouldn't be graded on gets `-100` — this covers both prompt tokens (image + instruction) and pad tokens, for two different but related reasons (one is "not a target," the other is "not real content at all").

### 4. Debugging the chat-template content-format error

Hit `TypeError: string indices must be integers, not 'str'` when passing the assistant message's `content` as a plain string:

```python
{"role": "assistant", "content": sample["completion"]}  # wrong — plain string
```

**Root cause:** the processor's chat-template code iterates over `message["content"]` expecting a list of content dicts (like the user message: `[{"type": "image", ...}, {"type": "text", ...}]`). A plain string, when iterated, yields individual *characters* — then the code tries `content["type"]` on each character, i.e. indexing a string with a string key.

**Fix:**

```python
{"role": "assistant", "content": [{"type": "text", "text": sample["completion"]}]}
```

**Why this is a good interview story:** shows tracing a traceback back to root cause (iterating over string chars instead of a list of dicts) rather than pattern-matching a fix without understanding it.

## LoRA target_modules Risk on Multimodal Models

Qwen3-VL is a composite model: a vision tower + a language model backbone, both bundled under one `Qwen3VLForConditionalGeneration` class. PEFT's `target_modules` matching works by substring match against the full dotted module path (e.g. `model.language_model.layers.12.self_attn.q_proj`), so a target string like `"q_proj"` matches regardless of nesting depth.

**The actual risk:** the vision tower may have its own attention projections, possibly also named `q_proj`/`k_proj`/`v_proj` internally. A naive substring match on `"q_proj"` in `target_modules` would then attach LoRA adapters to the vision encoder's attention too — not necessarily broken, but almost certainly not intended for a task like receipt/form extraction, where the goal is adapting language generation behavior (how the model turns visual understanding into structured JSON), not visual feature extraction itself (how the model sees).

**Mitigation:** before trusting `target_modules`, run `print(model)` on the loaded base model to see the actual module tree — confirm where attention modules live and whether the vision tower has similarly-named layers that could get unintentionally swept in. Scope `target_modules` more precisely (e.g. matching only under `language_model.`) if needed, rather than assuming a flat name list is safe on a multimodal model.

## Hardware-Specific Precision Note: T4 and bf16

`bnb_4bit_compute_dtype` should not default to `torch.bfloat16` without checking the training GPU. T4 is Turing-generation and lacks native bf16 tensor core support (introduced with Ampere, e.g. A100/RTX 30-series onward). Running bf16 compute on a T4 either falls back to unaccelerated math or gets upcast, losing the intended speed benefit. On a T4, use `bnb_4bit_compute_dtype=torch.float16` instead.

## What prepare_model_for_kbit_training Actually Does

Does **not** cast the whole model to fp32 — that would defeat the purpose of 4-bit loading. It selectively:

- Casts only **normalization layers** (a tiny fraction of total parameters) to fp32 — norm layers are numerically sensitive (division, small variance terms), and running them in low precision during training risks instability/NaN losses.
- Enables gradient checkpointing compatibility and ensures the embedding layer output requires gradients — necessary because base weights are frozen in kbit training, and backprop needs *some* upstream tensor requiring grad for the LoRA adapters to receive gradients at all.

4-bit weights stay 4-bit, LoRA adapter weights stay in the compute dtype — only norm layers get the fp32 treatment.

## Normalization Layers — What They Actually Do

As data flows through a deep network, the scale of numbers can drift layer to layer, causing training instability (exploding/vanishing gradients). A **normalization layer** re-centers and re-scales values to a consistent range between "real" computation layers — it's numerical bookkeeping, not where the model's learned knowledge lives.

Two common variants: **LayerNorm** (re-centers + rescales; original Transformer) vs **RMSNorm** (rescales only, cheaper; used by LLaMA/Qwen and most modern LLMs).

**Why this connects to kbit training:** normalization involves division/variance on small numbers — numerically sensitive. In 4-bit/16-bit precision this can lose enough accuracy to cause instability or NaNs. Since norm layers are a tiny fraction of total parameters, keeping just these in fp32 costs almost nothing in memory while avoiding instability (this is what `prepare_model_for_kbit_training` handles automatically).

## Attention Projections (Q/K/V/O) — What the Names Mean

Attention lets the model decide, per token, which other tokens to weight when interpreting it. Three representations are computed per token:

- **Query (Q)** — "what am I looking for" (a search request)
- **Key (K)** — "what do I contain" (matched against queries)
- **Value (V)** — "what information do I carry" (pulled forward when a query matches a key)

A **projection** = multiplying by a weight matrix to transform a vector into a different representation. So:

- `q_proj` / `k_proj` / `v_proj` — transform a token's base representation into its Query / Key / Value version
- `o_proj` ("output projection") — after attention blends Values together, projects the result back into the model's main representation space before the next layer

**Why LoRA typically targets these four:** they're where most of the model's "how do I relate one piece of information to another" behavior lives — higher leverage for small adapters than e.g. feedforward layers, which do more generic per-token computation.

## kbit Training and QLoRA

"kbit" = generic term for reduced-bit-width training (4-bit, 8-bit, etc.) — not a specific number, just the category. Quantized weights (e.g. `Linear4bit`) are fine for frozen inference (only *read*), but gradients need finer precision than a handful of discrete quantized buckets can represent — training directly on quantized weights breaks or degrades badly.

**Why LoRA + quantization work together:** the frozen 4-bit base weights are never touched by gradients (only dequantized on the fly during the forward pass). The small LoRA adapter matrices are stored/trained in normal fp16/bf16 precision — all actual learning happens there.

`prepare_model_for_kbit_training` sets up this split: marks frozen 4-bit weights non-trainable, handles the norm-layer fp32 casting, ensures gradients can flow into the LoRA adapters despite the frozen quantized base underneath.

**QLoRA = kbit training done via the LoRA method** — exactly what this project uses: 4-bit frozen base + fp16/bf16 trainable LoRA adapters on top.

## Confirmed: No target_modules Collision (resolves earlier flagged risk)

Actual `print(model)` output on the loaded Qwen3-VL-2B confirmed the vision tower and language model use **different attention naming**, so the earlier-flagged risk didn't materialize:

- **Vision tower** (`Qwen3VLVisionAttention`): `qkv` (single combined projection) + `proj`
- **Language model** (`Qwen3VLTextAttention`): `q_proj` / `k_proj` / `v_proj` / `o_proj`

A `target_modules=["q_proj","k_proj","v_proj","o_proj"]` substring match therefore only hits the language model — no accidental LoRA adapters on visual feature extraction. Confirmed via inspection rather than assumed — the right call even though this particular architecture turned out safe.

Also visible in the printout: `q_norm`/`k_norm` (RMSNorm layers specific to Qwen3's attention design, not present in Qwen2-VL) — not LoRA targets since LoRA only wraps `Linear` layers, just worth recognizing as intentional architecture in the module tree.

## Reading print_trainable_parameters() Output

```
trainable params: 6,422,528 || all params: 2,133,954,560 || trainable%: 0.3010
```

0.30% trainable confirms two things at once: LoRA attached successfully, AND `target_modules` was scoped correctly. If the vision tower had been accidentally swept in, or LoRA had attached to unintended layers, this percentage would be noticeably higher than what the math predicts for "4 projections × 28 layers at r=16." A useful cross-check to run every time before trusting a LoRA setup, not just once.

## Debugging Saga: bitsandbytes / CUDA 13 on Colab (T4)

Multi-round environment debugging story, worth condensing for an interview as an example of methodical diagnosis rather than guess-and-check:

1. **Initial error:** `ImportError: bitsandbytes not installed` — straightforward, fixed with `pip install bitsandbytes`.
2. **Second error:** `OSError: libnvJitLink.so.13: cannot open shared object file` — looked like a missing file, but the file existed on disk; the real issue was it wasn't on the dynamic linker's search path (`LD_LIBRARY_PATH`).
3. **Root cause reasoning:** the installed `torch` build was linked against CUDA 13.0. Native CUDA libraries are versioned by ABI compatibility, not just release number — a `.so.12` file (from a separate CUDA 12.8 toolkit also present on the Colab image) is NOT interchangeable with `.so.13`, even though both are "the same library" conceptually. The version number in the filename has to match what the calling code was compiled against.
4. **First fix attempt (path export) failed silently** because `bitsandbytes` had already been imported earlier in the same kernel session — a native library's failed load gets cached by Python; setting the env var afterward doesn't retroactively fix it. Lesson: environment variables affecting native library loading must be set **before** any import that touches that library, in a clean process.
5. **Version-pin attempt backfired**: pinning `bitsandbytes` to an older version (0.45.5) avoided the CUDA-13 requirement but was then *too old* for the installed `transformers` version, which required ≥0.46.1 — same error message, different root cause. Lesson: an identical error message can have different causes at different points in a debugging sequence; don't assume a repeated error is the same bug.
6. **Colab runtime resets silently wiped all installed packages** multiple times (fresh VM assigned, not just variable reset) — confirmed by `find` no longer showing previously-installed files. Lesson: distinguish "kernel restart" (clears variables, keeps packages) from "fresh runtime/VM" (clears everything) when debugging environment issues that mysteriously regress.
7. **Side-effect dependency resolution:** reinstalling `torchvision` sometimes pulled in the CUDA-13 toolkit as a transitive dependency of `torch`, and sometimes didn't — depending on whether Colab's pre-installed `torch` already satisfied the version constraint (in which case pip skipped the upgrade and never triggered the CUDA-13 dependency chain). Lesson: relying on a side effect of an unrelated package install is fragile; installing the actually-needed package directly (`nvidia-nvjitlink-cu13`) is more robust than hoping a bigger reinstall happens to pull it in.
8. **Fallback option kept in reserve:** for a 2-3B model with LoRA (frozen base weights, no full-parameter optimizer state), fp16 without any quantization comfortably fits a T4's 16GB VRAM — 4-bit quantization solves a memory problem this model size doesn't necessarily have. Worth knowing as a deliberate fallback, not just a workaround, when a quantization library fights the environment.

**Eventual resolution:** the torch/torchvision reinstall (done for an unrelated Pillow compatibility fix) happened to pull in the CUDA 13 toolkit correctly this time, `bitsandbytes` loaded cleanly, and the model loaded successfully as 4-bit (`Linear4bit` layers confirmed via `print(model)`, 1.54GB memory footprint).