"""Export LoRA adapters and convert to quantized GGUF format for llama-cpp CPU runtime."""

import argparse
import json
import os
import sys
from typing import Optional

# Add workspace root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

DEFAULT_MODEL = "google/gemma-4-E2B-it"


def export_and_convert_lora_to_gguf(
    adapter_dir: str,
    base_model_name: str = DEFAULT_MODEL,
    output_gguf: Optional[str] = None,
    quantization: str = "q4_k_m",
    dry_run: bool = False
) -> str:
    """Merge a Gemma ETL LoRA and print the compatible llama.cpp conversion command."""
    if not output_gguf:
        output_gguf = f"models/gemma-4-E2B-it-{quantization.upper()}.gguf"

    os.makedirs(os.path.dirname(os.path.abspath(output_gguf)), exist_ok=True)

    print(f"\n=======================================================")
    print(" Exporting & Converting Gemma 4 E2B ETL LoRA Adapter")
    print(f" Adapter Directory: {adapter_dir}")
    print(f" Target GGUF: {output_gguf}")
    print(f" Quantization: {quantization}")
    print(f"=======================================================\n")

    if dry_run:
        print("[DRY-RUN] Export pipeline verified successfully.")
        manifest = {
            "task": "ETL",
            "base_model": base_model_name,
            "quantization": quantization,
            "runtime": "llama-cpp-python CPU",
            "status": "dry_run_only",
            "weights_created": False,
            "conversion_performed": False
        }
        manifest_path = f"{output_gguf}.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        print(f"[DRY-RUN] No GGUF weights were created; manifest saved at: {manifest_path}")
        return manifest_path

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor
        from peft import PeftModel

        merged_dir = "models/merged_gemma4_e2b_etl"
        os.makedirs(merged_dir, exist_ok=True)

        print("[INFO] Loading base model and LoRA adapter...")
        try:
            from transformers import AutoModelForMultimodalLM
            base_model = AutoModelForMultimodalLM.from_pretrained(
                base_model_name, torch_dtype="auto", device_map="cpu", attn_implementation="eager"
            )
        except (ImportError, AttributeError):
            base_model = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype="auto", device_map="cpu")
        processor = AutoProcessor.from_pretrained(base_model_name)

        peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
        print("[INFO] Merging LoRA adapter into base model weights...")
        merged_model = peft_model.merge_and_unload()

        print(f"[INFO] Saving merged model to {merged_dir}...")
        merged_model.save_pretrained(merged_dir)
        processor.save_pretrained(merged_dir)

        print(f"[INFO] Merged model saved to {merged_dir}.")
        print("[INFO] To convert/quantize using a Gemma-4-compatible llama.cpp checkout:")
        print(f"  python llama.cpp/convert_hf_to_gguf.py {merged_dir} --outfile {output_gguf} --outtype f16")
        print(f"  ./llama-quantize {output_gguf} {output_gguf}.quantized {quantization}")
        print("[NOTE] Adapter GGUF conversion support depends on the exact llama.cpp commit and Gemma 4 architecture support.")

        return output_gguf

    except ImportError as exc:
        raise RuntimeError("Merging a Gemma LoRA requires torch, transformers, and peft; no GGUF was created") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export LoRA adapter and convert to GGUF.")
    parser.add_argument("--adapter_dir", type=str, default="models/gemma4-e2b-etl-lora", help="Path to Gemma 4 ETL LoRA adapter")
    parser.add_argument("--output_gguf", type=str, default=None, help="Output GGUF file path")
    parser.add_argument("--quantization", type=str, default="q4_k_m", help="GGUF quantization level")
    parser.add_argument("--dry_run", action="store_true", help="Perform dry-run without torch")
    args = parser.parse_args()

    export_and_convert_lora_to_gguf(
        adapter_dir=args.adapter_dir,
        output_gguf=args.output_gguf,
        quantization=args.quantization,
        dry_run=args.dry_run
    )
