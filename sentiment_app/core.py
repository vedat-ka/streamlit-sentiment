from __future__ import annotations

import inspect
import json
import math
import os
import re
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from datasets import load_dataset
from deep_translator import GoogleTranslator
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    pipeline,
)

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_CHECKPOINT = "distilbert-base-uncased"
MAX_LEN = 128
DEFAULT_NUM_EPOCHS = 4
DEFAULT_TRAIN_BATCH_SIZE = 32
DEFAULT_EVAL_BATCH_SIZE = 64

ID2LABEL = {0: "aergerlich", 1: "freude", 2: "normal", 3: "angst"}
LABEL2ID = {"aergerlich": 0, "freude": 1, "normal": 2, "angst": 3}
NUM_LABELS = 4
EMOTION_MAP = {3: 0, 1: 1, 0: 2, 4: 3}
KEEP_LABELS = set(EMOTION_MAP.keys())

LIE_PATTERNS = [
    r"\blie\b",
    r"\blies\b",
    r"\bliar\b",
    r"\blying\b",
    r"\blied\b",
    r"\bfalse\b",
    r"\bnot true\b",
    r"\buntrue\b",
    r"\bfabricated\b",
    r"\bmade up\b",
    r"\bdeception\b",
    r"\bdeceptive\b",
    r"\bmisleading\b",
    r"\bfake\b",
    r"\bhoax\b",
    r"\bpropaganda\b",
    r"\bfalse claim\b",
    r"\bluege\b",
    r"\bluegt\b",
    r"\bgelogen\b",
    r"\bluegner\b",
    r"\bluge\b",
    r"\blugt\b",
    r"\bunwahr\b",
    r"\bfalschbehauptung\b",
]
LIE_REGEX = re.compile("|".join(LIE_PATTERNS), flags=re.IGNORECASE)

APP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = APP_ROOT / "models" / "sentiment-model"


def display_path(path: str | Path) -> str:
    candidate = Path(path)
    try:
        return candidate.relative_to(APP_ROOT).as_posix()
    except ValueError:
        pass
    try:
        return candidate.relative_to(APP_ROOT.parent).as_posix()
    except ValueError:
        return candidate.as_posix()


@dataclass
class RuntimeContext:
    device: torch.device
    model_save_dir: Path
    local_model_ready: bool


@dataclass
class DatasetBundle:
    train_ds: Any
    val_ds: Any
    test_ds: Any
    distribution_df: pd.DataFrame


@dataclass
class TokenizedBundle:
    train_tok: Any
    val_tok: Any
    test_tok: Any
    tokenizer: Any


@dataclass
class EvaluationBundle:
    accuracy: float
    f1_macro: float
    report_text: str
    confusion_matrix: np.ndarray
    figure: Any
    normalized_confusion_matrix: np.ndarray
    normalized_figure: Any
    report_df: pd.DataFrame
    label_distribution_df: pd.DataFrame
    predictions_df: pd.DataFrame


@dataclass
class InferenceBundle:
    dataframe: pd.DataFrame


@dataclass
class TrainingBundle:
    trainer: Trainer
    training_args: TrainingArguments
    steps_per_epoch: int
    total_training_steps: int
    warmup_steps: int


@dataclass
class ServiceStatus:
    route_prefix: str
    health_url: str
    classify_url: str


def detect_device() -> torch.device:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def normalize_device_name(name: str) -> str:
    cleaned = str(name).strip()
    cleaned = re.sub(r"\s*\[[^\]]+\]\s*$", "", cleaned)
    if cleaned.count("[") > cleaned.count("]"):
        cleaned = f"{cleaned}]"
    if cleaned.count("(") > cleaned.count(")"):
        cleaned = f"{cleaned})"
    return cleaned


def device_label(device: torch.device) -> str:
    if device.type == "xpu" and hasattr(torch, "xpu"):
        return f"Intel XPU: {normalize_device_name(torch.xpu.get_device_name(0))}"
    if device.type == "cuda":
        return f"CUDA GPU: {normalize_device_name(torch.cuda.get_device_name(0))}"
    return "CPU"


def resolve_model_save_dir(configured_path: str | None = None) -> Path:
    env_path = configured_path or os.getenv("SENTIMENT_MODEL_DIR")
    workspace_root = Path.cwd()
    notebook_model_dir = (
        workspace_root / "jupiter-notebooks" / "sentiment-model"
        if (workspace_root / "jupiter-notebooks").is_dir()
        else workspace_root / "sentiment-model"
    )
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.append(DEFAULT_MODEL_DIR)
    candidates.append(notebook_model_dir)
    candidates.append(Path.home() / ".cache" / "sentiment-model")

    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe_file = candidate / ".write_test"
            probe_file.write_text("ok", encoding="utf-8")
            probe_file.unlink()
            return candidate
        except OSError:
            continue
    raise PermissionError(
        "Kein beschreibbarer Modellordner gefunden. Setze SENTIMENT_MODEL_DIR auf einen schreibbaren Pfad."
    )


def get_runtime_context(configured_path: str | None = None) -> RuntimeContext:
    model_save_dir = resolve_model_save_dir(configured_path)
    return RuntimeContext(
        device=detect_device(),
        model_save_dir=model_save_dir,
        local_model_ready=(model_save_dir / "config.json").exists(),
    )


def remap(example: dict) -> dict:
    return {"label": EMOTION_MAP[example["label"]]}


def filter_and_remap(raw_dataset, split: str):
    dataset = raw_dataset[split].filter(lambda row: row["label"] in KEEP_LABELS)
    dataset = dataset.map(remap)
    return dataset


def load_filtered_datasets() -> DatasetBundle:
    raw = load_dataset("dair-ai/emotion", trust_remote_code=True)
    train_ds = filter_and_remap(raw, "train")
    val_ds = filter_and_remap(raw, "validation")
    test_ds = filter_and_remap(raw, "test")
    distribution_df = (
        pd.DataFrame(train_ds.to_dict())
        .groupby("label")
        .size()
        .rename(index=ID2LABEL)
        .rename("Anzahl")
        .reset_index()
    )
    distribution_df.columns = ["Klasse", "Anzahl"]
    return DatasetBundle(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        distribution_df=distribution_df,
    )


def tokenize(batch, tokenizer, max_length: int = MAX_LEN):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=max_length,
    )


def tokenize_datasets(dataset_bundle: DatasetBundle, max_length: int = MAX_LEN) -> TokenizedBundle:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
    train_tok = dataset_bundle.train_ds.map(lambda batch: tokenize(batch, tokenizer, max_length=max_length), batched=True)
    val_tok = dataset_bundle.val_ds.map(lambda batch: tokenize(batch, tokenizer, max_length=max_length), batched=True)
    test_tok = dataset_bundle.test_ds.map(lambda batch: tokenize(batch, tokenizer, max_length=max_length), batched=True)
    for dataset in (train_tok, val_tok, test_tok):
        dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    train_tok = train_tok.rename_column("label", "labels")
    val_tok = val_tok.rename_column("label", "labels")
    test_tok = test_tok.rename_column("label", "labels")
    return TokenizedBundle(train_tok=train_tok, val_tok=val_tok, test_tok=test_tok, tokenizer=tokenizer)


def load_or_create_model(runtime: RuntimeContext):
    if (runtime.model_save_dir / "config.json").exists():
        model = AutoModelForSequenceClassification.from_pretrained(str(runtime.model_save_dir))
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_CHECKPOINT,
            num_labels=NUM_LABELS,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
        )
    model.to(runtime.device)
    return model


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }


def build_training_args(
    runtime: RuntimeContext,
    train_size: int,
    num_epochs: int = DEFAULT_NUM_EPOCHS,
    train_batch_size: int = DEFAULT_TRAIN_BATCH_SIZE,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
):
    steps_per_epoch = math.ceil(train_size / train_batch_size)
    total_training_steps = steps_per_epoch * num_epochs
    warmup_steps = max(1, int(total_training_steps * 0.1))
    training_sig = inspect.signature(TrainingArguments.__init__).parameters
    kwargs: dict[str, Any] = {
        "output_dir": str(runtime.model_save_dir),
        "num_train_epochs": num_epochs,
        "per_device_train_batch_size": train_batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "warmup_steps": warmup_steps,
        "weight_decay": 0.01,
        "learning_rate": 2e-5,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1_macro",
        "greater_is_better": True,
        "logging_steps": 50,
        "report_to": "none",
        "save_total_limit": 2,
    }
    if "eval_strategy" in training_sig:
        kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in training_sig:
        kwargs["evaluation_strategy"] = "epoch"
    if "save_strategy" in training_sig:
        kwargs["save_strategy"] = "epoch"
    if "overwrite_output_dir" in training_sig:
        kwargs["overwrite_output_dir"] = True
    if "disable_tqdm" in training_sig:
        kwargs["disable_tqdm"] = False
    if "logging_strategy" in training_sig:
        kwargs["logging_strategy"] = "steps"
    if runtime.device.type == "cuda" and "fp16" in training_sig:
        kwargs["fp16"] = True
    if runtime.device.type == "xpu" and "bf16" in training_sig:
        kwargs["bf16"] = True
    if runtime.device.type == "cpu":
        if "use_cpu" in training_sig:
            kwargs["use_cpu"] = True
        elif "no_cuda" in training_sig:
            kwargs["no_cuda"] = True
    training_args = TrainingArguments(**kwargs)
    return training_args, steps_per_epoch, total_training_steps, warmup_steps


def build_trainer(
    runtime: RuntimeContext,
    model,
    tokenized_bundle: TokenizedBundle,
    num_epochs: int = DEFAULT_NUM_EPOCHS,
    train_batch_size: int = DEFAULT_TRAIN_BATCH_SIZE,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
) -> TrainingBundle:
    training_args, steps_per_epoch, total_training_steps, warmup_steps = build_training_args(
        runtime,
        len(tokenized_bundle.train_tok),
        num_epochs=num_epochs,
        train_batch_size=train_batch_size,
        eval_batch_size=eval_batch_size,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_bundle.train_tok,
        eval_dataset=tokenized_bundle.val_tok,
        compute_metrics=compute_metrics,
    )
    return TrainingBundle(
        trainer=trainer,
        training_args=training_args,
        steps_per_epoch=steps_per_epoch,
        total_training_steps=total_training_steps,
        warmup_steps=warmup_steps,
    )


def train_model(runtime: RuntimeContext, training_bundle: TrainingBundle, force_retrain: bool = False) -> dict:
    existing_model_ready = (runtime.model_save_dir / "config.json").exists()
    train_result = None
    eval_logs: list[dict[str, Any]] = []
    skipped = existing_model_ready and not force_retrain
    if skipped:
        return {
            "skipped": True,
            "train_result": None,
            "eval_logs": [],
        }

    if runtime.model_save_dir.exists():
        for checkpoint_dir in runtime.model_save_dir.glob("checkpoint-*"):
            shutil.rmtree(checkpoint_dir, ignore_errors=True)

    train_result = training_bundle.trainer.train()
    sanitize_trainer_state_paths(runtime.model_save_dir)
    eval_logs = [row for row in training_bundle.trainer.state.log_history if "eval_loss" in row]
    return {
        "skipped": False,
        "train_result": train_result,
        "eval_logs": eval_logs,
    }


def build_confusion_matrix_figure(cm: np.ndarray, normalize: bool = False):
    fig, ax = plt.subplots(figsize=(6, 5))
    display_matrix = cm.astype(float)
    fmt = "d"
    if normalize:
        row_sums = display_matrix.sum(axis=1, keepdims=True)
        display_matrix = np.divide(display_matrix, row_sums, out=np.zeros_like(display_matrix, dtype=float), where=row_sums != 0)
        fmt = ".2f"
    else:
        display_matrix = display_matrix.astype(int)
    sns.heatmap(
        display_matrix,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=[ID2LABEL[i] for i in range(NUM_LABELS)],
        yticklabels=[ID2LABEL[i] for i in range(NUM_LABELS)],
        ax=ax,
    )
    ax.set_xlabel("Vorhergesagt")
    ax.set_ylabel("Tatsaechlich")
    ax.set_title("Konfusionsmatrix normalisiert - Test-Set" if normalize else "Konfusionsmatrix absolut - Test-Set")
    plt.tight_layout()
    return fig


def evaluate_model(trainer: Trainer, tokenized_bundle: TokenizedBundle) -> EvaluationBundle:
    test_out = trainer.predict(tokenized_bundle.test_tok)
    test_preds = np.argmax(test_out.predictions, axis=-1)
    test_true = test_out.label_ids
    accuracy = accuracy_score(test_true, test_preds)
    f1_macro = f1_score(test_true, test_preds, average="macro")
    report_dict = classification_report(
        test_true,
        test_preds,
        target_names=[ID2LABEL[i] for i in range(NUM_LABELS)],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        test_true,
        test_preds,
        target_names=[ID2LABEL[i] for i in range(NUM_LABELS)],
        zero_division=0,
    )
    cm = confusion_matrix(test_true, test_preds)
    row_sums = cm.sum(axis=1, keepdims=True)
    normalized_cm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    report_df = (
        pd.DataFrame(report_dict)
        .transpose()
        .reset_index()
        .rename(columns={"index": "label", "precision": "precision", "recall": "recall", "f1-score": "f1_score", "support": "support"})
    )
    report_df = report_df[report_df["label"].isin(list(ID2LABEL.values()) + ["accuracy", "macro avg", "weighted avg"])].copy()
    label_distribution_df = pd.DataFrame(
        {
            "label": [ID2LABEL[i] for i in range(NUM_LABELS)],
            "true_count": [(test_true == i).sum() for i in range(NUM_LABELS)],
            "pred_count": [(test_preds == i).sum() for i in range(NUM_LABELS)],
        }
    )
    predictions_df = pd.DataFrame(
        {
            "true_label": [ID2LABEL[int(index)] for index in test_true],
            "pred_label": [ID2LABEL[int(index)] for index in test_preds],
        }
    )
    return EvaluationBundle(
        accuracy=accuracy,
        f1_macro=f1_macro,
        report_text=report_text,
        confusion_matrix=cm,
        figure=build_confusion_matrix_figure(cm),
        normalized_confusion_matrix=normalized_cm,
        normalized_figure=build_confusion_matrix_figure(cm, normalize=True),
        report_df=report_df,
        label_distribution_df=label_distribution_df,
        predictions_df=predictions_df,
    )


def save_model_and_tokenizer(trainer: Trainer, tokenizer, runtime: RuntimeContext) -> None:
    runtime.model_save_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(runtime.model_save_dir))
    tokenizer.save_pretrained(str(runtime.model_save_dir))
    label_info = {"id2label": ID2LABEL, "label2id": LABEL2ID, "num_labels": NUM_LABELS}
    (runtime.model_save_dir / "label_config.json").write_text(
        json.dumps(label_info, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    sanitize_trainer_state_paths(runtime.model_save_dir)


def sanitize_trainer_state_paths(model_dir: Path) -> None:
    for state_path in model_dir.glob("checkpoint-*/trainer_state.json"):
        try:
            payload = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        changed = False
        best_checkpoint = payload.get("best_model_checkpoint")
        if isinstance(best_checkpoint, str):
            best_checkpoint_path = Path(best_checkpoint)
            try:
                payload["best_model_checkpoint"] = best_checkpoint_path.relative_to(APP_ROOT).as_posix()
                changed = True
            except ValueError:
                try:
                    payload["best_model_checkpoint"] = best_checkpoint_path.relative_to(APP_ROOT.parent).as_posix()
                    changed = True
                except ValueError:
                    pass

        if changed:
            state_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def lie_score(original_text: str, translated_text: str) -> float:
    original_hits = len(LIE_REGEX.findall(original_text))
    translated_hits = len(LIE_REGEX.findall(translated_text))
    return min(1.0, 0.5 * original_hits + 0.35 * translated_hits)


def _load_inference_components(runtime: RuntimeContext):
    if not (runtime.model_save_dir / "config.json").exists():
        raise FileNotFoundError(
            f"Kein gespeichertes Modell unter {display_path(runtime.model_save_dir)}. Fuehre zuerst Training und Speichern aus."
        )
    tokenizer = AutoTokenizer.from_pretrained(str(runtime.model_save_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(runtime.model_save_dir))
    model.to(runtime.device)
    return tokenizer, model


def predict_sentences(sentences: list[str], runtime: RuntimeContext, max_length: int = MAX_LEN) -> InferenceBundle:
    clean_inputs = [str(text).strip() for text in sentences if str(text).strip()]
    if not clean_inputs:
        return InferenceBundle(dataframe=pd.DataFrame())
    tokenizer, model = _load_inference_components(runtime)
    translator = GoogleTranslator(source="auto", target="en")
    translated = [translator.translate(text) for text in clean_inputs]
    model.eval()
    encoded = tokenizer(translated, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    encoded = {key: value.to(runtime.device) for key, value in encoded.items()}
    with torch.no_grad():
        logits = model(**encoded).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    preds = probs.argmax(axis=-1)
    id2label = model.config.id2label
    rows = []
    for original_text, translated_text, pred, prob in zip(clean_inputs, translated, preds, probs):
        model_label = id2label[int(pred)]
        heuristic_lie_score = lie_score(original_text, translated_text)
        final_label = "luege" if heuristic_lie_score >= 0.5 else model_label
        row = {
            "Satz (Original)": original_text,
            "Uebersetzt (EN)": translated_text,
            "Klasse": final_label,
            "Modellklasse": model_label,
            "luege_score": float(heuristic_lie_score),
        }
        row.update({id2label[index]: float(value) for index, value in enumerate(prob)})
        rows.append(row)
    return InferenceBundle(dataframe=pd.DataFrame(rows))


def get_local_sentiment_pipeline(runtime: RuntimeContext, max_length: int = MAX_LEN):
    if not (runtime.model_save_dir / "config.json").exists():
        raise FileNotFoundError(
            "Kein gespeichertes Modell gefunden. Fuehre zuerst Training und Speichern aus."
        )
    return pipeline(
        "text-classification",
        model=str(runtime.model_save_dir),
        tokenizer=str(runtime.model_save_dir),
        truncation=True,
        max_length=max_length,
    )


def classify_api_texts(texts: list[str], runtime: RuntimeContext, max_length: int = MAX_LEN) -> list[dict[str, Any]]:
    clean_inputs = [str(text).strip() for text in texts if str(text).strip()]
    if not clean_inputs:
        return []
    translator = GoogleTranslator(source="auto", target="en")
    translated = [translator.translate(text) for text in clean_inputs]
    classifier = get_local_sentiment_pipeline(runtime, max_length=max_length)
    predictions = classifier(translated)
    results = []
    for original_text, translated_text, pred in zip(clean_inputs, translated, predictions):
        heuristic_lie_score = lie_score(original_text, translated_text)
        model_label = str(pred["label"]).lower()
        final_label = "luege" if heuristic_lie_score >= 0.5 else model_label
        results.append(
            {
                "text": original_text,
                "translated_text": translated_text,
                "model_label": model_label,
                "final_label": final_label,
                "score": float(pred["score"]),
                "lie_score": float(heuristic_lie_score),
            }
        )
    return results


def build_service_status(route_prefix: str = "/") -> ServiceStatus:
    prefix = "" if route_prefix == "/" else route_prefix.rstrip("/")
    return ServiceStatus(
        route_prefix=route_prefix,
        health_url=f"http://127.0.0.1:8000{prefix}/health",
        classify_url=f"http://127.0.0.1:8000{prefix}/classify",
    )
