"""Assistant-only LoRA fine-tuning for Gemma 4 E2B Instruct (text-only data)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_MODEL = "google/gemma-4-E2B-it"
# Shared with llm/action_adapter.py so training and inference use the same system prompt.
ACTION_SYSTEM_PROMPT = ("You are a safe ETL assistant. Reply with one valid JSON object whose \"kind\" is one of "
                        "patch, derive_column, inspection, clarification or refusal. Never invent columns.")


def load_jsonl_dataset(file_path: str) -> List[Dict[str, Any]]:
    """Load JSONL records or convert verified dataset folders to chat records."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {file_path}")
    if path.is_dir():
        records = []
        for folder in sorted(path.glob("dataset_*")):
            requests_file = folder / "requests.json"
            targets_file = folder / "verified_gold_targets.json"
            report_file = folder / "validation_report.json"
            if not (requests_file.exists() and targets_file.exists() and report_file.exists()):
                continue
            report = json.loads(report_file.read_text(encoding="utf-8"))
            if report.get("status") != "complete":
                continue
            schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
            reqs = json.loads(requests_file.read_text(encoding="utf-8"))
            targets = json.loads(targets_file.read_text(encoding="utf-8"))
            if len(reqs) != len(targets):
                raise ValueError(f"Request/target count mismatch in {folder}")
            if len(reqs) != report.get("retained_examples"):
                raise ValueError(f"Validation report count mismatch in {folder}")
            for request, target in zip(reqs, targets):
                if request.get("intent") != target.get("intent"):
                    raise ValueError(f"Request/target intent mismatch in {folder}")
                # The intent is deliberately NOT part of the prompt: at inference time the app does not know it,
                # so the model has to choose the action kind (patch/derive_column/inspection/clarification/refusal).
                user_payload = {"dataset_id": schema["dataset_id"], "schema": schema["columns"],
                                "request": request["request"]}
                records.append({"dataset": folder.name, "messages": [
                    {"role": "system", "content": ACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                    {"role": "assistant", "content": json.dumps(target["target"], ensure_ascii=False)},
                ]})
        if not records:
            raise ValueError(f"No complete verified dataset folders found in {file_path}")
        return records
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError("Training file is empty")
    return records


def split_train_val(records: List[Dict[str, Any]], val_fraction: float = 0.04, val_max: int = 150,
                    seed: int = 13) -> tuple:
    """Hold out whole datasets (every request on a schema together) so validation cannot leak through a shared
    table. Records without a dataset name are split by position. The held-out "Testing Data" is never involved."""
    if val_fraction <= 0 or len(records) < 25:
        return records, []
    import random
    rng = random.Random(seed)
    names = sorted({r.get("dataset", f"#{i}") for i, r in enumerate(records)})
    held = set(rng.sample(names, max(1, round(len(names) * val_fraction))))
    train = [r for i, r in enumerate(records) if r.get("dataset", f"#{i}") not in held]
    val = [r for i, r in enumerate(records) if r.get("dataset", f"#{i}") in held]
    if len(val) > val_max:
        val = rng.sample(val, val_max)
    return train, val


def token_accuracy(pred_ids, labels) -> tuple:
    """(correct, total) over the assistant tokens: pred_ids[t] is the model's guess for labels[t + 1]."""
    import numpy as np
    pred_ids, labels = np.asarray(pred_ids), np.asarray(labels)
    target, guess = labels[:, 1:], pred_ids[:, :-1]
    mask = target != -100
    return int(((guess == target) & mask).sum()), int(mask.sum())


def train_lora_adapter(
    base_model_name: str = DEFAULT_MODEL,
    dataset_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    epochs: float = 1,
    max_steps: int = -1,
    batch_size: int = 1,
    learning_rate: float = 1.5e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    dry_run: bool = False,
    max_length: int = 2048,
    val_fraction: float = 0.04,
    val_max: int = 150,
    eval_steps: int = 400,
    save_steps: int = 500,
    resume: bool = False,
) -> Dict[str, Any]:
    """Fine-tune a single ETL adapter; only assistant response tokens contribute to loss."""
    dataset_path = dataset_path or "Training Data"
    output_dir = output_dir or "models/gemma4-e2b-etl-lora"
    records = load_jsonl_dataset(dataset_path)
    for record in records:
        messages = record.get("messages")
        if not isinstance(messages, list) or not messages or messages[-1].get("role") != "assistant":
            raise ValueError("Every record must end in an assistant message")
    records, val_records = split_train_val(records, val_fraction, val_max)
    meta = {"base_model_name_or_path": base_model_name, "peft_type": "LORA", "r": lora_r,
            "lora_alpha": lora_alpha, "lora_dropout": lora_dropout,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "task": "ETL", "num_training_samples": len(records), "num_validation_samples": len(val_records),
            "assistant_only_loss": True,
            "text_only": True}
    if dry_run:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "training_config.json"), "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)
        return {"status": "validated", "output_dir": output_dir, "samples": len(records),
                "validation_samples": len(val_records), "weights_created": False}

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:
        raise RuntimeError("Gemma LoRA training requires torch, transformers, datasets, peft, accelerate") from exc

    # Text-only training: load the tokenizer, not AutoProcessor. Gemma 4's processor also builds image/video
    # processors, which pull in torchvision and are not needed for this data.
    processor = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer = processor
    if not getattr(processor, "chat_template", None):
        raise RuntimeError("Gemma tokenizer has no chat template")
    # Gemma 4 is multimodal-capable; use the model class designated by its processor config.
    try:
        from transformers import AutoModelForMultimodalLM
        model = AutoModelForMultimodalLM.from_pretrained(
            base_model_name, torch_dtype="auto", device_map="auto",
            attn_implementation="eager",
        )
    except (ImportError, AttributeError):
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype="auto", device_map="auto")

    # Derive available linear target module suffixes from this exact checkpoint rather than
    # assuming another model's naming scheme; attach LoRA to text attention/MLP projections only.
    # Pass PEFT full module names, not bare suffixes: a suffix like "q_proj" also matches Gemma 4's vision
    # tower, whose projections are Gemma4ClippableLinear wrappers that PEFT cannot adapt. Only plain
    # nn.Linear modules in the text tower are targeted.
    candidate_suffixes = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    target_names = sorted(name for name, module in model.named_modules()
                          if name.rsplit(".", 1)[-1] in candidate_suffixes
                          and isinstance(module, torch.nn.Linear)
                          and ("language_model" in name or "text_model" in name or ".model.layers." in name)
                          and "vision" not in name and "audio" not in name)
    if not target_names:
        raise RuntimeError("No supported Gemma text projection modules were found; inspect model module names before training")
    found_suffixes = sorted({name.rsplit(".", 1)[-1] for name in target_names})
    meta["target_modules"] = found_suffixes
    meta["num_target_modules"] = len(target_names)
    peft_config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=lora_r, lora_alpha=lora_alpha,
                             lora_dropout=lora_dropout, target_modules=target_names)
    peft_model = get_peft_model(model, peft_config)

    def tokenize_batch(batch):
        input_ids_batch, masks_batch = [], []
        for messages in batch["messages"]:
            prefix_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=False)
            full_text = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
            prefix_ids = tokenizer(text=prefix_text, add_special_tokens=False)["input_ids"]
            full_untruncated = tokenizer(text=full_text, add_special_tokens=False)["input_ids"]
            if len(full_untruncated) > max_length:
                raise ValueError("Assistant response was truncated; increase max_length")
            ids = full_untruncated
            if ids[:len(prefix_ids)] != prefix_ids:
                raise ValueError("Chat-template prefix tokenization mismatch; refusing an unsafe loss mask")
            labels = [-100] * len(prefix_ids) + ids[len(prefix_ids):]
            if not ids[len(prefix_ids):]:
                raise ValueError("Assistant response token sequence is empty")
            if not any(label != -100 for label in labels):
                raise ValueError("Assistant response was truncated or token mask is empty")
            input_ids_batch.append(ids)
            masks_batch.append(labels)
        return {"input_ids": input_ids_batch, "labels": masks_batch}

    def tokenize_records(recs):
        ds_part = Dataset.from_dict({"messages": [r["messages"] for r in recs]})
        return ds_part.map(tokenize_batch, batched=True, remove_columns=["messages"])

    tokenized = tokenize_records(records)
    tokenized_val = tokenize_records(val_records) if val_records else None
    base_tokenizer = getattr(processor, "tokenizer", processor)
    pad_id = base_tokenizer.pad_token_id if base_tokenizer.pad_token_id is not None else base_tokenizer.eos_token_id

    class AssistantOnlyCollator:
        def __call__(self, features):
            max_len = max(len(x["input_ids"]) for x in features)
            inputs, labels, attention = [], [], []
            for feature in features:
                pad = max_len - len(feature["input_ids"])
                inputs.append(feature["input_ids"] + [pad_id] * pad)
                labels.append(feature["labels"] + [-100] * pad)
                attention.append([1] * len(feature["input_ids"]) + [0] * pad)
            return {"input_ids": torch.tensor(inputs), "labels": torch.tensor(labels),
                    "attention_mask": torch.tensor(attention)}

    use_cuda = torch.cuda.is_available()
    os.makedirs(output_dir, exist_ok=True)
    metrics_path = os.path.join(output_dir, "metrics.jsonl")
    last_checkpoint = None
    if resume:
        from transformers.trainer_utils import get_last_checkpoint
        last_checkpoint = get_last_checkpoint(output_dir) if os.path.isdir(output_dir) else None
    if last_checkpoint is None:
        open(metrics_path, "w").close()  # fresh run: start the log; a resumed run keeps appending to it
    else:
        print(f"Resuming from {last_checkpoint}", flush=True)
    from transformers import TrainerCallback

    class MetricsLog(TrainerCallback):
        """Append every logged metric (train loss, eval loss, accuracies, lr) to metrics.jsonl as it happens."""
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                with open(metrics_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"step": state.global_step, "epoch": state.epoch, **logs}) + "\n")

    class FreeGpuMemory(TrainerCallback):
        """Hand cached GPU blocks back after each validation pass and every 20 steps. On Windows a GPU that is
        close to full spills into system RAM and training slows from 0.4 s to 4 s per step."""
        def _free(self):
            import gc
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

        def on_train_begin(self, args, state, control, **kwargs):
            # Cap GPU memory only now: model and checkpoint loading (device_map="auto") must see the whole card.
            # Without a cap, a nearly full GPU makes Windows spill into system RAM (steps go from 0.4 s to 5-10 s)
            # and eventually run out of memory. With a cap, PyTorch frees cached blocks instead. 0 disables it.
            fraction = float(os.environ.get("GPU_MEM_FRACTION", "0.96"))
            if use_cuda and 0 < fraction < 1:
                torch.cuda.set_per_process_memory_fraction(fraction)

        def on_evaluate(self, args, state, control, **kwargs):
            self._free()

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % 20 == 0:
                self._free()

    class AccuracyTrainer(Trainer):
        """Trainer that also reports the share of assistant tokens predicted exactly right on training batches."""
        _hits = 0
        _seen = 0

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.get("labels")
            if model.training and labels is not None and labels.shape[0] == 1 and os.environ.get("LOGITS_TRIM", "1") == "1":
                # Only the assistant reply is scored, and it is a suffix of the sequence. Asking the model for the logits
                # of just those positions (plus the one before) avoids a 262k-wide logit row for every prompt token.
                # That is the same loss, with about 5x less memory for logits, which is what a 12 GB card runs out of.
                first = int((labels[0] != -100).nonzero()[0])
                keep = labels.shape[1] - first + 1
                outputs = model(**{k: v for k, v in inputs.items() if k != "labels"}, logits_to_keep=keep)
                logits = outputs.logits[:, :-1].float()
                target = labels[:, first:]
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1),
                                                         ignore_index=-100)
                with torch.no_grad():
                    scored = target != -100
                    self._hits += int(((logits.argmax(-1) == target) & scored).sum())
                    self._seen += int(scored.sum())
                return (loss, outputs) if return_outputs else loss
            loss, outputs = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
            if model.training:
                with torch.no_grad():
                    hits, seen = token_accuracy(outputs.logits.argmax(-1).cpu().numpy(), inputs["labels"].cpu().numpy())
                self._hits += hits
                self._seen += seen
            return (loss, outputs) if return_outputs else loss

        def log(self, logs, *args, **kwargs):
            if "loss" in logs and self._seen:
                logs["train_token_accuracy"] = round(self._hits / self._seen, 5)
                self._hits = self._seen = 0
            if "loss" in logs and use_cuda:
                logs["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                torch.cuda.reset_peak_memory_stats()
            return super().log(logs, *args, **kwargs)

    def preprocess_logits(logits, labels):
        return (logits[0] if isinstance(logits, tuple) else logits).argmax(-1)  # keep ids, not 262k-wide logits

    def compute_metrics(eval_pred):
        hits, seen = token_accuracy(eval_pred.predictions, eval_pred.label_ids)
        return {"token_accuracy": hits / max(seen, 1)}

    eval_kwargs = {}
    if tokenized_val is not None:
        eval_kwargs = dict(eval_strategy="steps", eval_steps=eval_steps, per_device_eval_batch_size=1)
    args = TrainingArguments(output_dir=output_dir, num_train_epochs=epochs,
                             max_steps=max_steps if max_steps > 0 else -1,
                             per_device_train_batch_size=batch_size, learning_rate=learning_rate,
                             logging_steps=10, save_strategy="steps", save_steps=save_steps, save_total_limit=2,
                             report_to="none",
                             gradient_checkpointing=use_cuda, bf16=bool(use_cuda and torch.cuda.is_bf16_supported()),
                             fp16=bool(use_cuda and not torch.cuda.is_bf16_supported()),
                             use_cpu=not use_cuda, **eval_kwargs)
    trainer = AccuracyTrainer(model=peft_model, args=args, train_dataset=tokenized, eval_dataset=tokenized_val,
                              data_collator=AssistantOnlyCollator(), callbacks=[MetricsLog(), FreeGpuMemory()],
                              preprocess_logits_for_metrics=preprocess_logits if tokenized_val is not None else None,
                              compute_metrics=compute_metrics if tokenized_val is not None else None)
    if tokenized_val is not None and last_checkpoint is None:
        trainer.evaluate()  # step-0 point for the curves: how the base model does before any update
    trainer.train(resume_from_checkpoint=last_checkpoint)
    if tokenized_val is not None:
        trainer.evaluate()
    peft_model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    with open(os.path.join(output_dir, "etl_training_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump({**meta, "trained": True, "device": "cuda" if use_cuda else "cpu"}, handle, indent=2)
    return {"status": "success", "output_dir": output_dir, "samples": len(records), "target_modules": found_suffixes}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the Gemma 4 E2B ETL LoRA adapter.")
    parser.add_argument("--base_model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default="Training Data")
    parser.add_argument("--output_dir", default="models/gemma4-e2b-etl-lora")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1.5e-4)
    parser.add_argument("--val_fraction", type=float, default=0.04,
                        help="share of training datasets held out for validation curves (0 disables)")
    parser.add_argument("--val_max", type=int, default=150, help="cap on validation requests")
    parser.add_argument("--eval_steps", type=int, default=400, help="validate every N optimizer steps")
    parser.add_argument("--save_steps", type=int, default=500, help="checkpoint every N steps (last 2 kept)")
    parser.add_argument("--resume", action="store_true", help="continue from the newest checkpoint in --output_dir")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(train_lora_adapter(base_model_name=args.base_model, dataset_path=args.dataset,
                                        output_dir=args.output_dir, epochs=args.epochs,
                                        max_steps=args.max_steps, batch_size=args.batch_size,
                                        learning_rate=args.learning_rate, dry_run=args.dry_run,
                                        val_fraction=args.val_fraction, val_max=args.val_max,
                                        eval_steps=args.eval_steps, save_steps=args.save_steps,
                                        resume=args.resume), indent=2))


if __name__ == "__main__":
    main()
