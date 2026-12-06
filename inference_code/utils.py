from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable


SYSTEM_PROMPT = (
    "You are Qwen, a multimodal assistant capable of understanding audio-visual inputs "
    "and generating text responses."
)
DEFAULT_MODEL_KEY = "qwen25_omni"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    default_model_path: str
    lazy_imports: Callable[[], tuple[Any, Any, Any, Any]]
    attn_implementation: str = "flash_attention_2"
    disable_talker: bool = True


def _lazy_imports_qwen25_omni():
    import torch
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    from qwen_omni_utils import process_mm_info

    return torch, Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor, process_mm_info


MODEL_REGISTRY = {
    DEFAULT_MODEL_KEY: ModelSpec(
        key=DEFAULT_MODEL_KEY,
        display_name="Qwen2.5-Omni",
        default_model_path="/path/to/models/qwen2.5-omni",
        lazy_imports=_lazy_imports_qwen25_omni,
    )
}


def placeholder_path(*parts: str) -> str:
    normalized_parts = [part.strip("/") for part in parts if part and part.strip("/")]
    if not normalized_parts:
        return "/path/to"
    return "/".join(["/path/to", *normalized_parts])


def build_default_paths(input_filename: str, output_filename: str, *, video_subdir: str = "videos") -> dict[str, str]:
    return {
        "input_json": placeholder_path("data", input_filename),
        "video_dir": placeholder_path(video_subdir),
        "output_json": placeholder_path("outputs", output_filename),
    }


def get_model_spec(model_key: str = DEFAULT_MODEL_KEY) -> ModelSpec:
    if model_key not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"Unknown model key: {model_key}. Available model keys: {available}")
    return MODEL_REGISTRY[model_key]


def build_single_video_conversation(video_path: str, prompt: str, *, system_prompt: str = SYSTEM_PROMPT) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Video:"},
                {"type": "video", "video": video_path},
                {"type": "text", "text": prompt},
            ],
        },
    ]


def build_pair_video_conversation(
    video_a_path: str,
    video_b_path: str,
    prompt: str,
    *,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Video A:"},
                {"type": "video", "video": video_a_path},
                {"type": "text", "text": "Video B:"},
                {"type": "video", "video": video_b_path},
                {"type": "text", "text": prompt},
            ],
        },
    ]


@lru_cache(maxsize=None)
def load_model_bundle(model_key: str, model_path: str) -> dict[str, Any]:
    spec = get_model_spec(model_key)
    torch, model_class, processor_class, process_mm_info = spec.lazy_imports()
    model = model_class.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=spec.attn_implementation,
    )
    if spec.disable_talker and hasattr(model, "disable_talker"):
        model.disable_talker()
    processor = processor_class.from_pretrained(model_path)
    return {
        "torch": torch,
        "process_mm_info": process_mm_info,
        "model": model,
        "processor": processor,
    }


def create_inference_runtime(model_path: str | Path, *, model_key: str = DEFAULT_MODEL_KEY) -> dict[str, Any]:
    return dict(load_model_bundle(model_key, str(model_path)))


def prepare_generation_inputs(runtime: dict[str, Any], conversation: list[dict[str, Any]], *, use_audio: bool = True):
    process_mm_info = runtime["process_mm_info"]
    processor = runtime["processor"]
    model = runtime["model"]

    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio)
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_audio,
    )
    return inputs.to(model.device).to(model.dtype)


def decode_generated_text(runtime: dict[str, Any], inputs, generated_ids) -> str:
    processor = runtime["processor"]
    input_len = inputs["input_ids"].shape[1]
    trimmed_ids = generated_ids[:, input_len:]
    decoded = processor.batch_decode(trimmed_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return decoded[0] if decoded else ""


def generate_text_response(
    runtime: dict[str, Any],
    conversation: list[dict[str, Any]],
    *,
    use_audio: bool = True,
    max_new_tokens: int = 1024,
) -> str:
    torch = runtime["torch"]
    model = runtime["model"]
    inputs = prepare_generation_inputs(runtime, conversation, use_audio=use_audio)
    generated_ids = model.generate(
        **inputs,
        use_audio_in_video=use_audio,
        return_audio=False,
        max_new_tokens=max_new_tokens,
    )
    raw_text = decode_generated_text(runtime, inputs, generated_ids)
    torch.cuda.empty_cache()
    return raw_text
