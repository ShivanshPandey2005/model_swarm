"""Child 3 LoRA fine-tuning, adapter merge, GGUF Q4_K_M quantization, and Ollama build."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import Any

from swarm_common.config import REPO_ROOT


def train_and_export_lora(
    *,
    train_jsonl: Path,
    val_jsonl: Path,
    out_dir: Path,
    base_model: str = "Qwen/Qwen3.5-2B-Instruct",
    rank: int = 16,
    alpha: int = 32,
    lr: float = 2e-4,
    epochs: int = 3,
    max_seq_len: int = 2048,
    use_unsloth: bool = True,
) -> dict[str, Any]:
    """Fine-tune Child 3 with LoRA on GPU server, merge weights, and convert to GGUF Q4_K_M."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    try:
        import mlflow
    except ImportError:
        mlflow = None

    out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = out_dir / "merged_hf"
    ds = load_dataset("json", data_files={"train": str(train_jsonl), "validation": str(val_jsonl)})

    if use_unsloth:
        from trl import SFTTrainer  # type: ignore[import-not-found]
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_model,
            max_seq_length=max_seq_len,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=rank,
            lora_alpha=alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.0,
            bias="none",
        )
    else:
        from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
        from trl import SFTTrainer  # type: ignore[import-not-found]

        tokenizer = AutoTokenizer.from_pretrained(base_model)
        base = AutoModelForCausalLM.from_pretrained(base_model)
        peft_cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.05, task_type="CAUSAL_LM")
        model = get_peft_model(base, peft_cfg)

    def _format(example: dict[str, Any]) -> dict[str, str]:
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}

    train_ds = ds["train"].map(_format)
    val_ds = ds["validation"].map(_format)

    from transformers import TrainingArguments  # type: ignore[import-not-found]

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        dataset_text_field="text",
        max_seq_length=max_seq_len,
        args=TrainingArguments(
            output_dir=str(out_dir / "checkpoints"),
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=lr,
            num_train_epochs=epochs,
            bf16=True,
            logging_steps=25,
            save_strategy="epoch",
        ),
    )
    trainer.train()
    merged = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))

    gguf_f16 = out_dir / "child3-f16.gguf"
    gguf_q4 = out_dir / "child3-qwen35-2b-q4_k_m.gguf"
    convert_script = shutil.which("convert_hf_to_gguf.py")
    quantize_bin = shutil.which("llama-quantize")
    if convert_script and quantize_bin:
        subprocess.run(["python", convert_script, str(merged_dir), "--outfile", str(gguf_f16)], check=True)
        subprocess.run([quantize_bin, str(gguf_f16), str(gguf_q4), "Q4_K_M"], check=True)

    if mlflow is not None:
        with mlflow.start_run(run_name="child3-lora"):
            mlflow.log_params({"base_model": base_model, "rank": rank, "alpha": alpha, "lr": lr, "epochs": epochs})

    return {"merged_dir": str(merged_dir), "gguf_q4": str(gguf_q4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune Child 3 and export GGUF Q4_K_M")
    parser.add_argument("--train-jsonl", type=Path, default=REPO_ROOT / "data" / "child3" / "train.jsonl")
    parser.add_argument("--val-jsonl", type=Path, default=REPO_ROOT / "data" / "child3" / "val.jsonl")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "models" / "child3" / "child3-qwen35-2b-q4km-v1",
    )
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-2B-Instruct")
    parser.add_argument("--no-unsloth", action="store_true")
    args = parser.parse_args()

    train_and_export_lora(
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        out_dir=args.out_dir,
        base_model=args.base_model,
        use_unsloth=not args.no_unsloth,
    )


if __name__ == "__main__":
    main()
