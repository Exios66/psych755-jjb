"""
vLLM batch inference for digital-twin prompt CSVs.

Reads a CSV with ``caseid`` and ``prompt`` columns, applies a chat template via
the model's tokenizer, runs generation through vLLM's offline ``LLM`` engine,
and writes results to a CSV that supports checkpoint-resume.

CLI usage::

    python -m inference.predict_vllm \
        --prompt_csv prompts.csv --result_csv results.csv

See ``python -m inference.predict_vllm --help`` for all flags.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import yaml

from ca_personas.personas import SYSTEM_PROMPT
from ca_personas.transit_ca import Q26_ORDER
from inference.braintrust_tracing import (
    braintrust_configured,
    resolve_system_prompt,
    start_vllm_run,
)
from inference.wandb_tracing import start_wandb_run, wandb_configured
from inference.utils import (
    convert_prompt_to_messages,
    find_duplicate_caseids,
    normalize_caseid,
    read_completed_caseids,
    resolve_hf_token,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

os.environ.setdefault("HF_HOME", str(_REPO_ROOT / "hf_cache"))

# Launcher structure adapted from ai_terrarium_v2; system text is this repo's
# CA digital-twin instruction (kept in sync via ca_personas.personas.SYSTEM_PROMPT).
DEFAULT_SYSTEM_MSG = SYSTEM_PROMPT.strip()

DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
PRESETS_PATH = _REPO_ROOT / "config" / "vllm_presets.yaml"

# Soft JSON schema for guided decoding (see _structured_json_kwargs).
CA_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "self_reported_group_ca": {"type": "integer", "minimum": 6, "maximum": 30},
        "self_reported_interpersonal_ca": {"type": "integer", "minimum": 6, "maximum": 30},
        "self_reported_band_group": {"type": "string", "enum": ["low", "moderate", "high"]},
        "self_reported_band_interpersonal": {
            "type": "string",
            "enum": ["low", "moderate", "high"],
        },
    },
    "required": [
        "self_reported_group_ca",
        "self_reported_interpersonal_ca",
        "self_reported_band_group",
        "self_reported_band_interpersonal",
    ],
}


# Schema for the transit-focus prompt (ca_personas.transit_focus.TRANSIT_FOCUS_SYSTEM_PROMPT).
TRANSIT_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "regular_transit": {"type": "boolean"},
        "q26_days": {"type": "string", "enum": list(Q26_ORDER)},
        "confidence": {"type": "string", "enum": ["low", "moderate", "high"]},
    },
    "required": ["regular_transit", "q26_days", "confidence"],
}

JSON_SCHEMAS: dict[str, dict] = {"ca": CA_JSON_SCHEMA, "transit": TRANSIT_JSON_SCHEMA}
JSON_SCHEMA_CHOICES = ("auto", "ca", "transit", "none")


def select_json_schema(system_msg: str, choice: str = "auto") -> tuple[str, dict | None]:
    """Pick the guided-JSON schema that matches what the system prompt asks for.

    ``auto`` reads the field names the prompt requests: the transit prompt asks
    for ``regular_transit`` and ``q26_days``, the CA prompt for
    ``self_reported_group_ca``. A prompt that names neither gets no schema, so
    guided decoding can never force fields the prompt did not ask for.
    """
    if choice == "none":
        return "none", None
    if choice in JSON_SCHEMAS:
        return choice, JSON_SCHEMAS[choice]
    if choice != "auto":
        raise ValueError(f"unknown json schema {choice!r}; expected one of {JSON_SCHEMA_CHOICES}")
    text = system_msg or ""
    if '"regular_transit"' in text and '"q26_days"' in text:
        return "transit", TRANSIT_JSON_SCHEMA
    if '"self_reported_group_ca"' in text:
        return "ca", CA_JSON_SCHEMA
    return "none", None


def _structured_json_kwargs(schema: dict) -> dict:
    """SamplingParams kwargs that constrain output to ``schema`` on this vLLM.

    Raises ImportError when the installed vLLM has neither API.
    """
    try:
        from vllm.sampling_params import StructuredOutputsParams  # type: ignore
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams  # type: ignore

        return {"guided_decoding": GuidedDecodingParams(json=schema)}
    return {"structured_outputs": StructuredOutputsParams(json=schema)}


def load_vllm_preset(name: str, *, path: Path = PRESETS_PATH) -> dict:
    """Load a named generation preset from ``config/vllm_presets.yaml``."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    presets = data.get("presets") or {}
    if name not in presets:
        known = ", ".join(sorted(presets)) or "(none)"
        raise SystemExit(f"Unknown vLLM preset {name!r}; known: {known}")
    return dict(presets[name])


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------

def _device_to_cuda_id(device: str | int) -> int:
    if isinstance(device, int):
        return device
    if device.startswith("cuda:"):
        return int(device.split(":")[1])
    return 0


def _apply_cuda_visible_devices(device: str, tensor_parallel_size: int) -> None:
    """Select physical GPUs before vLLM / CUDA initialises.

    When TP > 1 but the environment only exposes one GPU, override to the
    needed consecutive span.  If the env already lists enough GPUs, leave it
    unchanged.
    """
    start = _device_to_cuda_id(device)

    def _count_visible(cvd: str) -> int:
        cvd = (cvd or "").strip()
        if not cvd:
            return 0
        return len([p for p in cvd.split(",") if p.strip()])

    if tensor_parallel_size <= 1:
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(start)
        return

    needed = ",".join(str(start + i) for i in range(tensor_parallel_size))
    cur = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if _count_visible(cur) >= tensor_parallel_size:
        return
    if cur:
        print(
            f"[predict_vllm] CUDA_VISIBLE_DEVICES was {cur!r}; need {tensor_parallel_size} GPUs for TP. "
            f"Setting to {needed!r}. If CUDA already initialized in this process, restart the kernel and run again."
        )
    os.environ["CUDA_VISIBLE_DEVICES"] = needed


# ---------------------------------------------------------------------------
# Prompt preparation
# ---------------------------------------------------------------------------

def _messages_to_prompt(messages: list[dict], tokenizer) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )


def _build_prompts(df: pd.DataFrame, system_msg: str, tokenizer) -> list[str]:
    out: list[str] = []
    for _, row in df.iterrows():
        msgs = convert_prompt_to_messages(row["prompt"], system_msg=system_msg)
        out.append(_messages_to_prompt(msgs, tokenizer))
    return out


def _attach_ground_truth(df: pd.DataFrame, ground_truth_csv: str | None) -> pd.DataFrame:
    """Attach or coalesce answer labels from a ground-truth CSV when provided.

    Unlike the previous behavior, an existing ``answer`` column does **not**
    cause ``--ground_truth_csv`` to be ignored: missing answers are filled from
    the CSV, and completeness is always validated when a GT path is supplied.
    """
    if not ground_truth_csv:
        return df

    truth_path = Path(ground_truth_csv)
    if not truth_path.is_file():
        raise SystemExit(f"Ground-truth CSV not found: {truth_path}")

    truth_df = pd.read_csv(truth_path)
    truth_df = truth_df.copy()
    truth_df["caseid"] = truth_df["caseid"].map(normalize_caseid)
    required = {"caseid", "answer"}
    missing = required - set(truth_df.columns)
    if missing:
        raise SystemExit(
            f"Ground-truth CSV must have columns {sorted(required)}; missing {sorted(missing)}"
        )

    dupes = find_duplicate_caseids(truth_df["caseid"])
    if dupes:
        sample = ", ".join(dupes[:5])
        suffix = " ..." if len(dupes) > 5 else ""
        raise SystemExit(
            "Ground-truth CSV contains duplicate caseid rows "
            f"({len(dupes)} caseids affected; examples: {sample}{suffix}). "
            "Remove or consolidate duplicates before merging."
        )

    truth_cols = ["caseid", "answer"]
    if "raw_answer" in truth_df.columns:
        truth_cols.append("raw_answer")
    truth_slim = truth_df[truth_cols].drop_duplicates("caseid", keep="first")

    out = df.copy()
    out["caseid"] = out["caseid"].map(normalize_caseid)
    if "answer" not in out.columns:
        out = out.merge(truth_slim, on="caseid", how="left")
    else:
        merged = out.merge(truth_slim, on="caseid", how="left", suffixes=("", "_gt"))
        # Fill blanks / NaN from the ground-truth CSV; keep existing non-null answers.
        answer = merged["answer"]
        gt_answer = merged["answer_gt"]
        blank = answer.isna() | answer.astype(str).str.strip().eq("")
        merged.loc[blank, "answer"] = gt_answer.loc[blank]
        if "raw_answer_gt" in merged.columns:
            if "raw_answer" not in merged.columns:
                merged["raw_answer"] = merged["raw_answer_gt"]
            else:
                raw_blank = merged["raw_answer"].isna()
                merged.loc[raw_blank, "raw_answer"] = merged.loc[raw_blank, "raw_answer_gt"]
            merged = merged.drop(columns=["raw_answer_gt"])
        out = merged.drop(columns=["answer_gt"])

    if out["answer"].isna().any() or out["answer"].astype(str).str.strip().eq("").any():
        missing_count = int(
            (out["answer"].isna() | out["answer"].astype(str).str.strip().eq("")).sum()
        )
        raise SystemExit(
            f"Ground-truth CSV missing answers for {missing_count} prompt rows."
        )
    return out


# ---------------------------------------------------------------------------
# HF token resolution
# ---------------------------------------------------------------------------


def _log_model_load_path(model_name: str, token: str | None) -> None:
    try:
        from huggingface_hub import snapshot_download
        local = snapshot_download(repo_id=model_name, token=token, local_files_only=True)
        print(f"[vLLM] Loading weights from local cache: {local}")
    except Exception:
        cache_dir = (
            os.environ.get("HF_HOME")
            or os.environ.get("HUGGINGFACE_HUB_CACHE")
            or "~/.cache/huggingface"
        )
        print(f"[vLLM] Model not in local cache or cache not set; will load from Hub / cache dir: {cache_dir}")


# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------

def vllm_predict(
    df: pd.DataFrame,
    device: str,
    model_cfg,
    result_csv: str,
    *,
    tensor_parallel_size: int = 2,
    gpu_memory_utilization: float = 0.9,
    max_model_len: int | None = None,
    preset_name: str | None = None,
    braintrust_enabled: bool | None = None,
    braintrust_project: str | None = None,
    braintrust_experiment: str | None = None,
    wandb_enabled: bool | None = None,
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
) -> None:
    """Run chat-templated vLLM generation and append results to *result_csv*.

    Parameters
    ----------
    df : DataFrame
        Must contain ``caseid`` and ``prompt`` columns.  Optionally ``answer``
        (ground truth) which is carried through to the output.
    device : str
        E.g. ``"cuda:0"``; combined with *tensor_parallel_size* to set
        ``CUDA_VISIBLE_DEVICES``.
    model_cfg : namespace
        Attributes consumed: ``model_full_name`` or ``model_name``,
        ``system_msg``, ``max_output_tokens``, ``temperature``, ``top_p``,
        ``repetition_penalty``, ``batch_size``, ``save_freq``,
        ``hf_access_token_file``, ``load_mode``, ``quantization``,
        ``tensor_parallel_size``, ``gpu_memory_utilization``, ``max_model_len``.
    result_csv : str
        Output path.  Rows whose ``caseid`` already exists will be skipped
        (checkpoint-resume).
    preset_name : str, optional
        Generation preset label (logged to Braintrust metadata).
    braintrust_enabled : bool, optional
        Force Braintrust on/off; default follows ``BRAINTRUST_API_KEY``.
    braintrust_project / braintrust_experiment : str, optional
        Override Braintrust project / experiment name.
    """
    df = df.copy()
    df["caseid"] = df["caseid"].map(normalize_caseid)

    tp = getattr(model_cfg, "tensor_parallel_size", tensor_parallel_size)
    _apply_cuda_visible_devices(device, tp)
    print(
        f"[predict_vllm] tensor_parallel_size={tp}, "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}"
    )

    # Late imports so CUDA_VISIBLE_DEVICES is set before the CUDA runtime loads,
    # and so `python -m inference.predict_vllm --help` works without [vllm] deps.
    from tqdm import tqdm  # noqa: E402
    from transformers import AutoTokenizer  # noqa: E402
    from vllm import LLM, SamplingParams  # noqa: E402

    # ---- checkpoint resume ------------------------------------------------
    completed_caseids: set[str] = set()
    if os.path.exists(result_csv):
        try:
            completed_caseids = read_completed_caseids(result_csv)
        except ValueError as exc:
            raise SystemExit(
                f"Invalid existing result CSV: {exc}\n"
                "Delete or repair the file before resuming so new generations "
                "are not appended to a corrupt checkpoint."
            ) from exc
        save_freq = getattr(model_cfg, "save_freq", 100)
        print(f"Found existing results: {len(completed_caseids)} samples completed")
        print(f"Resuming from chunk {len(completed_caseids) // save_freq + 1}")

    if completed_caseids:
        before = len(df)
        df = df[~df["caseid"].isin(completed_caseids)].reset_index(drop=True)
        print(f"Filtered out {before - len(df)} completed samples")
        print(f"Remaining samples to process: {len(df)}")
        if len(df) == 0:
            print("All samples already completed!")
            return

    # ---- model setup ------------------------------------------------------
    model_name = (
        getattr(model_cfg, "model_full_name", None)
        or getattr(model_cfg, "model_name", None)
    )
    if not model_name:
        raise ValueError("model_cfg must set model_full_name or model_name")

    token = resolve_hf_token(getattr(model_cfg, "hf_access_token_file", None))
    if token:
        os.environ.setdefault("HF_TOKEN", token)

    _log_model_load_path(model_name, token)
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)

    quantization = getattr(model_cfg, "quantization", None)
    if getattr(model_cfg, "load_mode", None) in ("4bit", "8bit"):
        quantization = "bitsandbytes"

    llm_kwargs: dict = {
        "model": model_name,
        "tensor_parallel_size": tp,
        "gpu_memory_utilization": getattr(
            model_cfg, "gpu_memory_utilization", gpu_memory_utilization,
        ),
    }
    if quantization:
        llm_kwargs["quantization"] = quantization
    resolved_len = (
        max_model_len if max_model_len is not None
        else getattr(model_cfg, "max_model_len", None)
    )
    if resolved_len is not None:
        llm_kwargs["max_model_len"] = resolved_len

    llm = LLM(**llm_kwargs)

    sampling_kwargs: dict = {
        "max_tokens": model_cfg.max_output_tokens,
        "temperature": getattr(model_cfg, "temperature", 0.0),
        "top_p": getattr(model_cfg, "top_p", 1.0),
        "repetition_penalty": getattr(model_cfg, "repetition_penalty", 1.0),
    }
    seed = getattr(model_cfg, "seed", None)
    if seed is not None:
        sampling_kwargs["seed"] = int(seed)

    # Optional guided JSON. Current vLLM takes StructuredOutputsParams through
    # `structured_outputs`; releases before it removed GuidedDecodingParams took
    # `guided_decoding`. Falls back to the prompt-only JSON contract when neither exists.
    schema_name = "none"
    if getattr(model_cfg, "guided_json", False):
        schema_name, schema = select_json_schema(
            getattr(model_cfg, "system_msg", "") or "",
            getattr(model_cfg, "json_schema", "auto") or "auto",
        )
        if schema is None:
            print("[vLLM] Guided JSON off: no schema matches this system prompt; using prompt-only JSON contract")
        else:
            try:
                sampling_kwargs.update(_structured_json_kwargs(schema))
                print(f"[vLLM] Guided JSON decoding enabled ({schema_name} schema)")
            except ImportError as exc:
                schema_name = "none"
                print(f"[vLLM] Guided JSON unavailable ({exc}); using prompt-only JSON contract")

    sampling_params = SamplingParams(**sampling_kwargs)
    print(
        "[vLLM] sampling: "
        f"temp={sampling_kwargs['temperature']} top_p={sampling_kwargs['top_p']} "
        f"rep={sampling_kwargs['repetition_penalty']} seed={seed} "
        f"max_tokens={sampling_kwargs['max_tokens']}"
    )

    # ---- generation -------------------------------------------------------
    batch_size = getattr(model_cfg, "batch_size", 16)
    save_freq = getattr(model_cfg, "save_freq", 200)
    local_system = getattr(model_cfg, "system_msg", DEFAULT_SYSTEM_MSG)
    # Explicit --system_msg(_file) wins (e.g. transit-focus); still log generations.
    if getattr(model_cfg, "system_msg_explicit", False):
        system_msg = local_system
        prompt_meta = {
            "source": "local_override",
            "project": braintrust_project or os.getenv("BRAINTRUST_PROJECT"),
            "slug": None,
        }
    else:
        system_msg, prompt_meta = resolve_system_prompt(
            fallback=local_system,
            use_braintrust=braintrust_enabled,
            project=braintrust_project,
        )
    print(
        f"[braintrust] system_prompt source={prompt_meta.get('source')} "
        f"slug={prompt_meta.get('slug')}"
    )

    run_meta = {
        "result_csv": result_csv,
        "temperature": getattr(model_cfg, "temperature", None),
        "top_p": getattr(model_cfg, "top_p", None),
        "seed": getattr(model_cfg, "seed", None),
        "quantization": quantization,
        "tensor_parallel_size": tp,
        "guided_json": bool(getattr(model_cfg, "guided_json", False)),
        "json_schema": schema_name,
    }
    bt_run = start_vllm_run(
        model=model_name,
        preset=preset_name or "unspecified",
        enabled=braintrust_enabled,
        project=braintrust_project,
        experiment=braintrust_experiment,
        system_prompt_meta=prompt_meta,
        extra_metadata=run_meta,
    )
    if braintrust_configured(enabled=braintrust_enabled) and not bt_run.enabled:
        print("[braintrust] configured but experiment not started; generations still saved locally")

    wb_run = start_wandb_run(
        model=model_name,
        preset=preset_name or "unspecified",
        enabled=wandb_enabled,
        project=wandb_project,
        run_name=wandb_run_name or braintrust_experiment,
        system_prompt_meta=prompt_meta,
        extra_config=run_meta,
    )
    if wandb_configured(enabled=wandb_enabled) and not wb_run.enabled:
        print("[wandb] configured but run not started; generations still saved locally")

    total_samples = len(df)
    t0 = time.perf_counter()
    dataset = df.reset_index(drop=True)
    chunks = [dataset.iloc[i : i + save_freq] for i in range(0, len(dataset), save_freq)]
    run_parse_ok = 0
    run_n = 0
    run_mae: list[float] = []

    try:
        for i, chunk_df in tqdm(enumerate(chunks), total=len(chunks), desc="vLLM chunks"):
            prompts = _build_prompts(chunk_df, system_msg, tokenizer)
            all_texts: list[str] = []
            for j in range(0, len(prompts), batch_size):
                batch_prompts = prompts[j : j + batch_size]
                outputs = llm.generate(batch_prompts, sampling_params)
                for out in outputs:
                    all_texts.append(out.outputs[0].text if out.outputs else "")

            out_df = chunk_df[["caseid"]].copy()
            if "answer" in chunk_df.columns:
                out_df.insert(1, "answer", chunk_df["answer"].values)
            out_df["generated_text"] = all_texts
            out_df["generated_text"] = (
                out_df["generated_text"]
                .astype(str)
                .str.replace("\n", " ", regex=False)
                .str.strip()
            )

            write_header = not os.path.exists(result_csv)
            out_df.to_csv(
                result_csv,
                mode="w" if write_header else "a",
                header=write_header,
                index=False,
            )
            print(f"Saved chunk {i + 1}/{len(chunks)} to {result_csv}")

            log_rows: list[dict] = []
            chunk_reset = chunk_df.reset_index(drop=True)
            for pos, row in chunk_reset.iterrows():
                log_rows.append(
                    {
                        "caseid": row["caseid"],
                        "prompt": row.get("prompt", ""),
                        "answer": row.get("answer") if "answer" in chunk_df.columns else None,
                        "generated_text": all_texts[int(pos)],
                    }
                )

            if bt_run.enabled:
                summary = bt_run.log_batch(
                    log_rows,
                    system_msg=system_msg,
                    model=model_name,
                    preset=preset_name,
                )
                print(
                    f"[braintrust] logged chunk {i + 1}: "
                    f"parse_rate={summary.get('parse_rate')} "
                    f"mae_mean={summary.get('mae_mean')}"
                )

            if wb_run.enabled or wandb_configured(enabled=wandb_enabled):
                wb_summary = wb_run.log_chunk(
                    chunk_idx=i,
                    n_chunks=len(chunks),
                    rows=log_rows,
                    model=model_name,
                    preset=preset_name,
                )
                if wb_run.enabled:
                    print(
                        f"[wandb] logged chunk {i + 1}: "
                        f"parse_rate={wb_summary.get('parse_rate')} "
                        f"mae_mean={wb_summary.get('mae_mean')}"
                    )
                if wb_summary.get("n"):
                    run_n += int(wb_summary["n"])
                    pr = wb_summary.get("parse_rate")
                    if pr is not None:
                        run_parse_ok += int(round(pr * wb_summary["n"]))
                    if wb_summary.get("mae_mean") is not None:
                        run_mae.append(float(wb_summary["mae_mean"]))
    finally:
        if run_n:
            wb_run.log_summary(
                {
                    "n": run_n,
                    "parse_rate": run_parse_ok / run_n if run_n else None,
                    "mae_mean": (sum(run_mae) / len(run_mae)) if run_mae else None,
                }
            )
        bt_run.close()
        wb_run.close()

    elapsed = time.perf_counter() - t0
    rate = total_samples / elapsed if elapsed > 0 else 0.0
    print(f"[vLLM] Total: {elapsed:.1f}s, {total_samples} samples, {rate:.2f} samples/s")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _resolve_system_msg(args: argparse.Namespace) -> tuple[str, bool]:
    """Prefer ``--system_msg_file`` / ``--system_msg``, else CA default.

    Returns ``(system_msg, explicit)`` where *explicit* is True when the CLI
    overrode the default (so Braintrust registry must not replace it).
    """
    path = getattr(args, "system_msg_file", None) or ""
    if path:
        text = Path(path).read_text(encoding="utf-8").strip()
        if not text:
            raise SystemExit(f"--system_msg_file is empty: {path}")
        return text, True
    inline = getattr(args, "system_msg", None)
    if inline:
        return str(inline).strip(), True
    return DEFAULT_SYSTEM_MSG, False


def _model_cfg_from_args(args: argparse.Namespace) -> SimpleNamespace:
    system_msg, system_msg_explicit = _resolve_system_msg(args)
    return SimpleNamespace(
        model_full_name=args.model,
        system_msg=system_msg,
        system_msg_explicit=system_msg_explicit,
        max_output_tokens=args.max_output_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        load_mode=args.load_mode,
        quantization=args.quantization,
        batch_size=args.batch_size,
        save_freq=args.save_freq,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        hf_access_token_file=args.hf_access_token_file,
        seed=args.seed,
        guided_json=bool(args.guided_json),
        json_schema=getattr(args, "json_schema", "auto"),
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="vLLM batch inference: prompt CSV (caseid, prompt) -> result CSV.",
    )
    ap.add_argument("--prompt_csv", required=True,
                    help="Input CSV with columns: caseid, prompt.")
    ap.add_argument("--result_csv", required=True,
                    help="Output CSV path (append + resume supported).")
    ap.add_argument("--ground_truth_csv", default="",
                    help="Optional CSV with caseid, answer columns to merge into results.")
    ap.add_argument("--gpu", type=int, default=0,
                    help="First physical GPU id; with --tensor_parallel_size N "
                         "uses GPUs id..id+N-1.")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL,
                    help="HuggingFace model id or local path.")
    ap.add_argument(
        "--system_msg_file",
        type=str,
        default="",
        help="Optional path to a system prompt file (overrides CA default).",
    )
    ap.add_argument(
        "--system_msg",
        type=str,
        default="",
        help="Optional inline system prompt (overrides CA default; file wins).",
    )
    ap.add_argument(
        "--hf_access_token_file",
        type=str,
        default="hf_access_token.txt",
        help=(
            "HF token file for gated models (also checked relative to repo root). "
            "If missing or empty, falls back to HF_TOKEN / HUGGINGFACE_HUB_TOKEN / "
            "HUGGING_FACE_HUB_TOKEN like predict_transformers."
        ),
    )
    ap.add_argument("--batch_size", type=int, default=16,
                    help="Sub-batch size for llm.generate calls.")
    ap.add_argument("--save_freq", type=int, default=200,
                    help="Flush results to CSV every N rows.")
    ap.add_argument("--max_output_tokens", type=int, default=None,
                    help="Maximum new tokens per sample (default from --preset).")
    ap.add_argument("--temperature", type=float, default=None,
                    help="Sampling temperature (0 = greedy). Default from --preset.")
    ap.add_argument("--top_p", type=float, default=None,
                    help="Nucleus sampling (1.0 = disabled). Default from --preset.")
    ap.add_argument("--repetition_penalty", type=float, default=None,
                    help=">1 penalises repeated tokens. Default from --preset.")
    ap.add_argument("--seed", type=int, default=None,
                    help="Sampling seed for reproducibility. Default from --preset.")
    ap.add_argument(
        "--guided_json",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable vLLM guided JSON decoding (schema chosen by --json_schema).",
    )
    ap.add_argument(
        "--json_schema",
        choices=JSON_SCHEMA_CHOICES,
        default="auto",
        help="Guided-JSON schema: auto (match the system prompt's requested fields), ca, transit or none.",
    )
    ap.add_argument(
        "--preset",
        type=str,
        default="v1_baseline",
        choices=("v1_baseline", "v2_enhanced", "v3_enhanced", "large_model"),
        help="Generation preset from config/vllm_presets.yaml (default: v1_baseline).",
    )
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.9,
                    help="vLLM GPU memory fraction.")
    ap.add_argument("--max_model_len", type=int, default=None,
                    help="Maximum model context length (default from --preset).")
    ap.add_argument("--tensor_parallel_size", type=int, default=2,
                    help="Tensor-parallel degree (number of GPUs).")
    ap.add_argument("--load_mode", type=str, default="none",
                    choices=("4bit", "8bit", "none"),
                    help="Legacy shorthand: 4bit/8bit -> bitsandbytes quantisation.")
    ap.add_argument("--quantization", type=str, default=None,
                    choices=("fp8", "bitsandbytes", "awq", "gptq", "none"),
                    help="vLLM quantisation method (default from --preset).")
    ap.add_argument(
        "--braintrust",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable/disable Braintrust experiment logging. "
            "Default: on when BRAINTRUST_API_KEY is set."
        ),
    )
    ap.add_argument(
        "--braintrust_project",
        type=str,
        default=None,
        help="Braintrust project name (default: BRAINTRUST_PROJECT / psych755-ca-personas).",
    )
    ap.add_argument(
        "--braintrust_experiment",
        type=str,
        default=None,
        help="Braintrust experiment name (default: auto from model/preset/time).",
    )
    ap.add_argument(
        "--braintrust_prompt_slug",
        type=str,
        default=None,
        help=(
            "Load system prompt from Braintrust prompt registry by slug "
            "(sets BRAINTRUST_PROMPT_SLUG for this process)."
        ),
    )
    ap.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable/disable Weights & Biases run logging. "
            "Default: on when WANDB_API_KEY is set (or WANDB_MODE=offline)."
        ),
    )
    ap.add_argument(
        "--wandb_project",
        type=str,
        default=None,
        help="W&B project (default: WANDB_PROJECT / psych755-ca-personas).",
    )
    ap.add_argument(
        "--wandb_run_name",
        type=str,
        default=None,
        help="W&B run name (default: WANDB_RUN_NAME or auto from model/preset/time).",
    )

    args = ap.parse_args(argv)

    from ca_personas.tracing import configure_tracing

    configure_tracing()

    preset = load_vllm_preset(args.preset)
    print(f"[vLLM] preset={args.preset}: {preset.get('description', '').strip()[:120]}")

    # Apply preset defaults; explicit CLI flags win.
    if args.temperature is None:
        args.temperature = float(preset.get("temperature", 0.0))
    if args.top_p is None:
        args.top_p = float(preset.get("top_p", 1.0))
    if args.repetition_penalty is None:
        args.repetition_penalty = float(preset.get("repetition_penalty", 1.0))
    if args.seed is None and preset.get("seed") is not None:
        args.seed = int(preset["seed"])
    if args.guided_json is None:
        args.guided_json = bool(preset.get("guided_json", False))
    if args.max_model_len is None:
        args.max_model_len = int(preset.get("max_model_len", 8192))
    if args.max_output_tokens is None:
        args.max_output_tokens = int(preset.get("max_output_tokens", 256))
    if args.quantization is None:
        args.quantization = preset.get("quantization", "fp8")

    if args.load_mode == "none":
        args.load_mode = ""
    if args.quantization == "none":
        args.quantization = None

    if args.braintrust_prompt_slug:
        os.environ["BRAINTRUST_PROMPT_SLUG"] = args.braintrust_prompt_slug

    df = pd.read_csv(args.prompt_csv)
    if "caseid" not in df.columns or "prompt" not in df.columns:
        raise SystemExit("Input CSV must have columns: caseid, prompt")
    df["caseid"] = df["caseid"].map(normalize_caseid)
    df = _attach_ground_truth(df, args.ground_truth_csv)

    model_cfg = _model_cfg_from_args(args)
    vllm_predict(
        df,
        f"cuda:{args.gpu}",
        model_cfg,
        args.result_csv,
        preset_name=args.preset,
        braintrust_enabled=args.braintrust,
        braintrust_project=args.braintrust_project,
        braintrust_experiment=args.braintrust_experiment,
        wandb_enabled=args.wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
    )


if __name__ == "__main__":
    main()
