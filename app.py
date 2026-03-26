from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import streamlit as st
from transformers import TrainerCallback

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from sentiment_app.core import (
    DEFAULT_EVAL_BATCH_SIZE,
    DEFAULT_NUM_EPOCHS,
    DEFAULT_TRAIN_BATCH_SIZE,
    MAX_LEN,
    build_service_status,
    build_trainer,
    classify_api_texts,
    device_label,
    evaluate_model,
    get_runtime_context,
    load_filtered_datasets,
    load_or_create_model,
    predict_sentences,
    save_model_and_tokenizer,
    tokenize_datasets,
    train_model,
)


st.set_page_config(
    page_title="DistilBERT Sentiment Deployment",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

TRAINING_STATUS_FILE = APP_DIR / ".training_status.json"
TRAINING_STOP_FILE = APP_DIR / ".training_stop"
API_PID_FILE = APP_DIR / ".serve_api.pid"
API_LOG_FILE = APP_DIR / ".serve_api.log"
API_COMMAND = [str(APP_DIR.parent / ".venv" / "bin" / "python"), str(APP_DIR / "serve_api.py")]
WORKSPACE_DIR = APP_DIR.parent


def write_training_status(payload: dict):
    TRAINING_STATUS_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def to_display_path(path: str | Path | None) -> str:
    if path is None:
        return ""
    candidate = Path(path)
    if not candidate.is_absolute():
        return candidate.as_posix()
    try:
        return candidate.relative_to(APP_DIR).as_posix()
    except ValueError:
        pass
    try:
        return candidate.relative_to(WORKSPACE_DIR).as_posix()
    except ValueError:
        return candidate.as_posix()


def resolve_model_input(path_text: str | None) -> str | None:
    if not path_text:
        return None
    cleaned = str(path_text).strip()
    if not cleaned:
        return None
    candidate = Path(cleaned).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    return str((APP_DIR / candidate).resolve())


def read_training_status() -> dict:
    if not TRAINING_STATUS_FILE.exists():
        return {}
    try:
        return json.loads(TRAINING_STATUS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def clear_training_artifacts():
    if TRAINING_STATUS_FILE.exists():
        TRAINING_STATUS_FILE.unlink()
    if TRAINING_STOP_FILE.exists():
        TRAINING_STOP_FILE.unlink()


def read_api_pid() -> int | None:
    if not API_PID_FILE.exists():
        return None
    try:
        return int(API_PID_FILE.read_text(encoding="utf-8").strip())
    except Exception:
        return None


def write_api_pid(pid: int):
    API_PID_FILE.write_text(str(pid), encoding="utf-8")


def clear_api_pid():
    if API_PID_FILE.exists():
        API_PID_FILE.unlink()


def is_process_alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def api_health(status) -> tuple[bool, dict | None]:
    try:
        with urllib.request.urlopen(status.health_url, timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if isinstance(payload, dict) and "model_dir" in payload:
            payload["model_dir"] = to_display_path(payload.get("model_dir"))
        return True, payload
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError):
        return False, None


def start_api_process(model_dir: str | None, max_length: int):
    pid = read_api_pid()
    if is_process_alive(pid):
        return pid
    env = os.environ.copy()
    if model_dir:
        env["SENTIMENT_MODEL_DIR"] = model_dir
    env["SENTIMENT_MAX_LEN"] = str(max_length)
    API_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with API_LOG_FILE.open("ab") as log_handle:
        process = subprocess.Popen(
            API_COMMAND,
            cwd=str(APP_DIR.parent),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
    write_api_pid(process.pid)
    return process.pid


def stop_api_process():
    pid = read_api_pid()
    if not is_process_alive(pid):
        clear_api_pid()
        return False
    os.kill(pid, 15)
    for _ in range(20):
        if not is_process_alive(pid):
            clear_api_pid()
            return True
        time.sleep(0.2)
    return False


def maybe_autostart_api(status, model_dir: str | None, max_length: int, enabled: bool):
    healthy, _ = api_health(status)
    if healthy or not enabled:
        return healthy
    start_api_process(model_dir, max_length)
    return False


def build_metric_history_frame(training_status: dict) -> pd.DataFrame:
    history = training_status.get("metrics_history") or []
    if not history:
        return pd.DataFrame()
    history_df = pd.DataFrame(history)
    if "step" in history_df.columns:
        history_df = history_df.sort_values("step").drop_duplicates(subset=["step"], keep="last")
    return history_df


def render_training_status_panel(training_status: dict, is_running: bool):
    training_status = training_status or {}
    progress_value = float(training_status.get("progress", 0.0) or 0.0)
    progress_message = str(training_status.get("message", "Training noch nicht gestartet"))
    current_step = training_status.get("current_step")
    max_steps = training_status.get("max_steps")
    epoch_value = float(training_status.get("epoch", 0.0) or 0.0)
    metrics = training_status.get("metrics") or {}
    history_df = build_metric_history_frame(training_status)

    with st.container(border=True):
        st.markdown("**Trainingsstatus**")
        st.progress(progress_value, text=progress_message)
        if current_step is not None and max_steps is not None:
            st.caption(f"Schritt {current_step} / {max_steps} | Epoche {epoch_value:.2f}")
        else:
            st.caption("Schritt - / - | Epoche -")

        metric_cols = st.columns(4)
        metric_cols[0].metric("Loss", f"{float(metrics.get('loss', 0.0)):.4f}" if "loss" in metrics else "-")
        metric_cols[1].metric("Grad Norm", f"{float(metrics.get('grad_norm', 0.0)):.4f}" if "grad_norm" in metrics else "-")
        metric_cols[2].metric("Learning Rate", f"{float(metrics.get('learning_rate', 0.0)):.8f}" if "learning_rate" in metrics else "-")
        metric_cols[3].metric("Epoch", f"{float(metrics.get('epoch', epoch_value)):.4f}" if metrics or epoch_value else "-")

    chart_cols = st.columns(4)
    chart_specs = [
        ("loss", "Loss-Verlauf"),
        ("grad_norm", "Grad-Norm-Verlauf"),
        ("learning_rate", "Learning-Rate-Verlauf"),
        ("epoch", "Epoch-Verlauf"),
    ]
    for column, (metric_name, title) in zip(chart_cols, chart_specs):
        with column:
            with st.container(border=True):
                st.caption(title)
                if metric_name in history_df.columns:
                    chart_df = history_df[["step", metric_name]].dropna().set_index("step")
                    if not chart_df.empty:
                        st.line_chart(chart_df, height=160, use_container_width=True)
                    else:
                        st.info("Noch keine Daten")
                        st.write("")
                        st.write("")
                else:
                    st.info("Noch keine Daten")
                    st.write("")
                    st.write("")

    explanation_cols = st.columns(4)
    explanations = [
        "Loss: zeigt den Trainingsfehler. Sinkend ist meist gut, starke Spruenge deuten auf instabiles Lernen.",
        "Grad Norm: zeigt die Staerke der Gradienten. Sehr hohe Spitzen koennen auf instabiles Training hindeuten.",
        "Learning Rate: zeigt, wie stark die Gewichte pro Schritt angepasst werden. Beim Fine-Tuning ist sie bewusst klein.",
        "Epoch: zeigt, wie weit das Modell den Trainingsdatensatz bereits durchlaufen hat.",
    ]
    for column, text in zip(explanation_cols, explanations):
        with column:
            with st.container(border=True):
                st.caption(text)

    with st.expander("Trainingslogs", expanded=False):
        if metrics:
            st.json(metrics)
        else:
            st.info("Noch keine Log-Metriken vorhanden.")

    st.caption(
        "Die Trainingsbereiche bleiben sichtbar. Fuer automatische Updates kann 'Training live aktualisieren' aktiviert werden."
        if is_running
        else "Die Trainingsbereiche bleiben fest sichtbar, auch wenn gerade kein Lauf aktiv ist."
    )


def render_evaluation_details(evaluation):
    eval_cols = st.columns(2)
    eval_cols[0].metric("Accuracy", f"{evaluation.accuracy:.4f}")
    eval_cols[1].metric("F1 macro", f"{evaluation.f1_macro:.4f}")

    if evaluation.f1_macro < 0.5:
        st.warning(
            "Die Modellqualitaet ist derzeit schwach. Die normalisierte Matrix und die Klassenmetriken unten zeigen klarer, welche Klassen kollabieren."
        )

    st.markdown("**Klassifikationsbericht**")
    st.code(evaluation.report_text, language="text")

    st.markdown("**Klassenmetriken**")
    report_df = evaluation.report_df.copy()
    numeric_cols = [column for column in ["precision", "recall", "f1_score", "support"] if column in report_df.columns]
    for column in ["precision", "recall", "f1_score"]:
        if column in report_df.columns:
            report_df[column] = report_df[column].map(lambda value: round(float(value), 4))
    if "support" in report_df.columns:
        report_df["support"] = report_df["support"].map(lambda value: int(value) if pd.notna(value) else value)
    st.dataframe(report_df, use_container_width=True, hide_index=True)

    matrix_cols = st.columns(2)
    with matrix_cols[0]:
        st.markdown("**Konfusionsmatrix absolut**")
        st.pyplot(evaluation.figure, clear_figure=True, use_container_width=True)
    with matrix_cols[1]:
        st.markdown("**Konfusionsmatrix normalisiert**")
        st.pyplot(evaluation.normalized_figure, clear_figure=True, use_container_width=True)

    st.markdown("**Klassenverteilung: echt vs. vorhergesagt**")
    distribution_df = evaluation.label_distribution_df.set_index("label")
    st.bar_chart(distribution_df, use_container_width=True)


class StreamlitProgressCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        write_training_status(
            {
                "phase": "training",
                "progress": 0.0,
                "message": "Training gestartet",
                "current_step": 0,
                "max_steps": int(getattr(state, "max_steps", 0) or 0),
                "epoch": 0.0,
                "metrics": {},
                "metrics_history": [],
                "stop_requested": False,
            }
        )

    def on_step_end(self, args, state, control, **kwargs):
        max_steps = max(1, int(getattr(state, "max_steps", 1) or 1))
        current_step = int(getattr(state, "global_step", 0) or 0)
        progress_value = min(current_step / max_steps, 1.0)
        epoch_value = float(getattr(state, "epoch", 0.0) or 0.0)
        status = read_training_status()
        status.update(
            {
                "phase": "training",
                "progress": progress_value,
                "message": f"Training: Schritt {current_step}/{max_steps} | Epoche {epoch_value:.2f}",
                "current_step": current_step,
                "max_steps": max_steps,
                "epoch": epoch_value,
            }
        )
        write_training_status(status)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        filtered_logs = {
            key: round(float(value), 10) if isinstance(value, (int, float)) else value
            for key, value in logs.items()
            if key in {"loss", "grad_norm", "learning_rate", "epoch", "eval_loss", "eval_accuracy", "eval_f1_macro"}
        }
        if filtered_logs:
            status = read_training_status()
            status["metrics"] = filtered_logs
            history = list(status.get("metrics_history") or [])
            history.append(
                {
                    "step": int(getattr(state, "global_step", 0) or 0),
                    "epoch": round(float(getattr(state, "epoch", 0.0) or 0.0), 4),
                    **filtered_logs,
                }
            )
            status["metrics_history"] = history[-200:]
            write_training_status(status)

    def on_train_end(self, args, state, control, **kwargs):
        status = read_training_status()
        stop_requested = bool(status.get("stop_requested"))
        status.update(
            {
                "phase": "stopped" if stop_requested else "completed",
                "progress": min(float(status.get("progress", 0.0) or 0.0), 1.0),
                "message": "Training gestoppt" if stop_requested else "Training abgeschlossen",
            }
        )
        write_training_status(status)


class StopTrainingCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if TRAINING_STOP_FILE.exists():
            status = read_training_status()
            status["stop_requested"] = True
            status["message"] = "Stop angefordert - Training wird sauber beendet"
            write_training_status(status)
            control.should_training_stop = True


def attach_streamlit_progress(training_bundle):
    trainer = training_bundle.trainer
    trainer.callback_handler.callbacks = [
        callback
        for callback in trainer.callback_handler.callbacks
        if not isinstance(callback, (StreamlitProgressCallback, StopTrainingCallback))
    ]
    trainer.add_callback(StreamlitProgressCallback())
    trainer.add_callback(StopTrainingCallback())


def training_is_running() -> bool:
    training_thread = st.session_state.get("training_thread")
    return training_thread is not None and training_thread.is_alive()


def start_background_training(config: dict):
    def _runner():
        try:
            runtime = get_runtime_context(config["configured_model_dir"])
            datasets = load_filtered_datasets()
            tokenized = tokenize_datasets(datasets, max_length=config["max_length"])
            model = load_or_create_model(runtime)
            training_bundle = build_trainer(
                runtime,
                model,
                tokenized,
                num_epochs=config["num_epochs"],
                train_batch_size=config["train_batch_size"],
                eval_batch_size=config["eval_batch_size"],
            )
            attach_streamlit_progress(training_bundle)
            result = train_model(runtime, training_bundle, force_retrain=config["force_retrain"])
            status = read_training_status()
            stop_requested = bool(status.get("stop_requested"))

            if not result["skipped"] and not stop_requested:
                save_model_and_tokenizer(training_bundle.trainer, tokenized.tokenizer, runtime)

            status.update(
                {
                    "phase": "stopped" if stop_requested else "completed",
                    "finished": True,
                    "model_preserved": stop_requested,
                    "train_summary": {
                        "skipped": bool(result.get("skipped")),
                        "train_runtime": None if result.get("train_result") is None else result["train_result"].metrics.get("train_runtime"),
                        "train_loss": None if result.get("train_result") is None else result["train_result"].metrics.get("train_loss"),
                    },
                }
            )
            if stop_requested:
                status["message"] = "Training gestoppt - gespeichertes Modell bleibt unveraendert"
            write_training_status(status)
        except Exception as exc:
            write_training_status(
                {
                    "phase": "error",
                    "progress": 0.0,
                    "message": str(exc),
                    "metrics": {},
                    "model_preserved": False,
                    "stop_requested": TRAINING_STOP_FILE.exists(),
                    "finished": True,
                }
            )
        finally:
            if TRAINING_STOP_FILE.exists():
                TRAINING_STOP_FILE.unlink()

    clear_training_artifacts()
    write_training_status(
        {
            "phase": "queued",
            "progress": 0.0,
            "message": "Training wird vorbereitet",
            "metrics": {},
            "metrics_history": [],
            "model_preserved": False,
            "stop_requested": False,
            "finished": False,
        }
    )
    training_thread = threading.Thread(target=_runner, daemon=True)
    training_thread.start()
    st.session_state.training_thread = training_thread


def init_state():
    defaults = {
        "runtime": None,
        "datasets": None,
        "tokenized": None,
        "tokenized_config": None,
        "model": None,
        "training_bundle": None,
        "training_config": None,
        "train_summary": None,
        "evaluation": None,
        "inference": None,
        "api_results": None,
        "error": None,
        "training_thread": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


init_state()

st.title("DistilBERT Sentiment Deployment")
st.caption("Deployment des Notebooks `distilbert-sentiment.ipynb` als Streamlit-App mit Training, Evaluierung, Inferenz und API-Modus.")

with st.sidebar:
    st.header("Konfiguration")
    configured_model_dir = st.text_input(
        "Optionaler Modellpfad",
        value="models/sentiment-model",
        help="Wenn leer, wird automatisch ein schreibbarer Modellpfad bestimmt.",
    )
    run_training = st.checkbox(
        "Training ausfuehren",
        value=False,
        help="Wenn deaktiviert, wird das bereits trainierte lokale Modell fuer Evaluierung, Inferenz und API verwendet.",
    )
    force_retrain = st.toggle("Training erzwingen", value=False, disabled=not run_training)
    max_length = st.slider("Max Token Laenge", min_value=32, max_value=512, value=MAX_LEN, step=32)
    num_epochs = st.slider("Epochen", min_value=1, max_value=12, value=DEFAULT_NUM_EPOCHS, step=1)
    train_batch_size = st.select_slider("Train Batch Size", options=[8, 16, 32, 64], value=DEFAULT_TRAIN_BATCH_SIZE)
    eval_batch_size = st.select_slider("Eval Batch Size", options=[8, 16, 32, 64, 128], value=DEFAULT_EVAL_BATCH_SIZE)
    auto_start_api = st.checkbox(
        "API mit Streamlit starten",
        value=True,
        help="Startet im Hintergrund automatisch `serve_api.py`, wenn der Dienst noch nicht laeuft.",
    )
    auto_refresh_training = st.checkbox(
        "Training live aktualisieren",
        value=False,
        help="Wenn aktiv, aktualisiert sich nur die Trainingsansicht periodisch. Deaktiviert verhindert springende UI-Bereiche.",
    )
    st.markdown("---")
    prepare_clicked = st.button("1. Daten und Modell vorbereiten", use_container_width=True)
    train_clicked = st.button("2. Training oder Modell laden", type="primary", use_container_width=True)
    evaluate_clicked = st.button("3. Evaluierung ausfuehren", use_container_width=True)
    st.markdown("---")
    st.caption("Der API-Dienst kann automatisch mit der App gestartet werden.")


def reset_error():
    st.session_state.error = None


def ensure_runtime():
    runtime = get_runtime_context(resolve_model_input(configured_model_dir))
    st.session_state.runtime = runtime
    return runtime


def ensure_datasets_loaded():
    if st.session_state.datasets is None:
        st.session_state.datasets = load_filtered_datasets()
    return st.session_state.datasets


def ensure_tokenized_loaded():
    tokenized_config = {"max_length": max_length}
    if st.session_state.tokenized is None or st.session_state.tokenized_config != tokenized_config:
        datasets = ensure_datasets_loaded()
        st.session_state.tokenized = tokenize_datasets(datasets, max_length=max_length)
        st.session_state.tokenized_config = tokenized_config
        st.session_state.training_bundle = None
        st.session_state.training_config = None
    return st.session_state.tokenized


def ensure_model_and_trainer(runtime):
    if st.session_state.model is None:
        st.session_state.model = load_or_create_model(runtime)
    training_config = {
        "model_dir": str(runtime.model_save_dir),
        "num_epochs": num_epochs,
        "train_batch_size": train_batch_size,
        "eval_batch_size": eval_batch_size,
        "max_length": max_length,
    }
    if st.session_state.training_bundle is None or st.session_state.training_config != training_config:
        tokenized = ensure_tokenized_loaded()
        st.session_state.training_bundle = build_trainer(
            runtime,
            st.session_state.model,
            tokenized,
            num_epochs=num_epochs,
            train_batch_size=train_batch_size,
            eval_batch_size=eval_batch_size,
        )
        st.session_state.training_config = training_config
    return st.session_state.model, st.session_state.training_bundle


if prepare_clicked:
    reset_error()
    try:
        with st.spinner("Lade Daten, Tokenizer und Modellstruktur..."):
            runtime = ensure_runtime()
            ensure_datasets_loaded()
            ensure_tokenized_loaded()
            ensure_model_and_trainer(runtime)
    except Exception as exc:
        st.session_state.error = str(exc)

if train_clicked:
    reset_error()
    try:
        spinner_text = "Starte Training..." if run_training else "Lade trainiertes lokales Modell..."
        with st.spinner(spinner_text):
            runtime = ensure_runtime()
            if run_training:
                if training_is_running():
                    st.warning("Training laeuft bereits.")
                else:
                    start_background_training(
                        {
                            "configured_model_dir": resolve_model_input(configured_model_dir),
                            "max_length": max_length,
                            "num_epochs": num_epochs,
                            "train_batch_size": train_batch_size,
                            "eval_batch_size": eval_batch_size,
                            "force_retrain": force_retrain,
                        }
                    )
                    st.session_state.train_summary = None
            else:
                if not (runtime.model_save_dir / "config.json").exists():
                    raise FileNotFoundError(
                        "Kein trainiertes Modell gefunden. Aktiviere 'Training ausfuehren' oder lege ein gespeichertes Modell im Modellordner ab."
                    )
                st.session_state.train_summary = {
                    "skipped": True,
                    "loaded_local_model": True,
                    "train_result": None,
                    "eval_logs": [],
                }
    except Exception as exc:
        st.session_state.error = str(exc)

if evaluate_clicked:
    reset_error()
    try:
        with st.spinner("Fuehre Evaluierung auf dem Test-Set aus..."):
            runtime = ensure_runtime()
            ensure_datasets_loaded()
            tokenized = ensure_tokenized_loaded()
            _, training_bundle = ensure_model_and_trainer(runtime)
            st.session_state.evaluation = evaluate_model(training_bundle.trainer, tokenized)
    except Exception as exc:
        st.session_state.error = str(exc)

if st.session_state.error:
    st.error(st.session_state.error)

runtime = st.session_state.runtime or get_runtime_context(resolve_model_input(configured_model_dir))
status = build_service_status("/")
api_healthy_before_render = maybe_autostart_api(status, resolve_model_input(configured_model_dir), max_length, auto_start_api)
api_pid = read_api_pid()
api_running = is_process_alive(api_pid)
api_healthy, api_payload = api_health(status)

metric_cols = st.columns(4)
metric_cols[0].metric("Geraet", device_label(runtime.device))
metric_cols[1].metric("Modellordner", runtime.model_save_dir.name)
metric_cols[2].metric("Lokales Modell", "ja" if runtime.local_model_ready else "nein")
metric_cols[3].metric("API", "online" if api_healthy else ("startet" if api_running or api_healthy_before_render else "offline"))

train_tab, eval_tab, infer_tab, api_tab = st.tabs(["Training", "Evaluierung", "Inferenz", "API"])

with train_tab:
    st.subheader("Datensatz und Training")
    st.caption(
        "Training ist optional. Wenn die Checkbox deaktiviert ist, nutzt die App das vorhandene trainierte Modell aus dem Modellordner."
    )
    training_status = read_training_status()
    is_running = training_is_running()
    action_cols = st.columns([1, 1, 3])
    if action_cols[0].button("Status aktualisieren", use_container_width=True):
        training_status = read_training_status()
    if is_running and action_cols[1].button("Training stoppen", type="secondary", use_container_width=True):
        TRAINING_STOP_FILE.write_text("stop", encoding="utf-8")
        status = read_training_status()
        status["stop_requested"] = True
        status["message"] = "Stop angefordert - Training wird beim naechsten sicheren Punkt beendet"
        write_training_status(status)
        training_status = status
        st.warning("Stop angefordert. Das Training beendet sich beim naechsten Schritt sauber.")
    render_training_status_panel(training_status, is_running=is_running)
    if training_status and not is_running:
        if training_status.get("phase") == "completed":
            st.success("Das letzte Training wurde abgeschlossen.")
        elif training_status.get("phase") == "stopped":
            st.warning("Das letzte Training wurde gestoppt.")
        elif training_status.get("phase") == "error":
            st.error(str(training_status.get("message", "Unbekannter Trainingsfehler")))
    datasets = st.session_state.datasets
    if datasets is None:
        st.info("Klicke links auf 'Daten und Modell vorbereiten', um Datensatz und Modell zu laden.")
    else:
        overview_cols = st.columns(3)
        overview_cols[0].metric("Train", len(datasets.train_ds))
        overview_cols[1].metric("Validation", len(datasets.val_ds))
        overview_cols[2].metric("Test", len(datasets.test_ds))
        st.dataframe(datasets.distribution_df, use_container_width=True, hide_index=True)
    training_bundle = st.session_state.training_bundle
    if training_bundle is not None:
        details = pd.DataFrame(
            [
                {
                    "steps_per_epoch": training_bundle.steps_per_epoch,
                    "total_training_steps": training_bundle.total_training_steps,
                    "warmup_steps": training_bundle.warmup_steps,
                    "max_length": max_length,
                    "epochs": num_epochs,
                    "train_batch_size": train_batch_size,
                    "eval_batch_size": eval_batch_size,
                }
            ]
        )
        st.dataframe(details, use_container_width=True, hide_index=True)
    train_summary = st.session_state.train_summary
    if train_summary is not None:
        if train_summary["skipped"]:
            if train_summary.get("loaded_local_model"):
                st.success("Training deaktiviert. Vorhandenes trainiertes Modell wurde geladen.")
            else:
                st.success("Lokales Modell vorhanden. Training wurde uebersprungen.")
        else:
            train_result = train_summary["train_result"]
            st.success("Training abgeschlossen und Modell gespeichert.")
            st.json(
                {
                    "train_runtime": round(train_result.metrics.get("train_runtime", 0.0), 2),
                    "train_loss": round(train_result.metrics.get("train_loss", 0.0), 4),
                }
            )
            eval_logs = train_summary.get("eval_logs", [])
            if eval_logs:
                best_eval = max(eval_logs, key=lambda row: row.get("eval_f1_macro", float("-inf")))
                st.markdown("**Beste Validierungsmetriken**")
                st.json(
                    {
                        "eval_loss": round(best_eval.get("eval_loss", 0.0), 4),
                        "eval_accuracy": round(best_eval.get("eval_accuracy", 0.0), 4),
                        "eval_f1_macro": round(best_eval.get("eval_f1_macro", 0.0), 4),
                    }
                )
    if is_running and auto_refresh_training:
        time.sleep(2)
        st.rerun()

with eval_tab:
    st.subheader("Auswertung auf dem Test-Set")
    evaluation = st.session_state.evaluation
    if evaluation is None:
        st.info("Klicke links auf 'Evaluierung ausfuehren', sobald Modell und Daten vorbereitet sind.")
    else:
        render_evaluation_details(evaluation)

with infer_tab:
    st.subheader("Interaktive Inferenz")
    default_text = "Ich freue mich so sehr auf das Konzert!\nDas macht mir wirklich Angst.\nDas ist eine glatte Luege und bewusst falsch dargestellt."
    raw_input = st.text_area("Texte eingeben, ein Satz pro Zeile", value=default_text, height=180)
    infer_clicked = st.button("Vorhersage berechnen")
    if infer_clicked:
        reset_error()
        try:
            with st.spinner("Berechne Vorhersagen..."):
                st.session_state.inference = predict_sentences(raw_input.splitlines(), runtime, max_length=max_length)
        except Exception as exc:
            st.session_state.error = str(exc)
            st.error(st.session_state.error)
    if st.session_state.inference is not None:
        inference_df = st.session_state.inference.dataframe.copy()
        if inference_df.empty:
            st.warning("Keine gueltigen Texte fuer die Inferenz vorhanden.")
        else:
            styled_df = inference_df.copy()
            styled_df["luege_score"] = styled_df["luege_score"].map(lambda value: f"{value:.0%}")
            for label in ["aergerlich", "freude", "normal", "angst"]:
                if label in styled_df.columns:
                    styled_df[label] = styled_df[label].map(lambda value: f"{value:.1%}")
            st.dataframe(styled_df, use_container_width=True, hide_index=True)

with api_tab:
    st.subheader("API und Serve-Modus")
    api_control_cols = st.columns(3)
    api_control_cols[0].metric("API-Status", "online" if api_healthy else ("Prozess aktiv" if api_running else "offline"))
    api_control_cols[1].metric("PID", str(api_pid) if api_pid else "-")
    api_control_cols[2].metric("Max Length", str(max_length))
    control_cols = st.columns(2)
    if control_cols[0].button("API neu starten", use_container_width=True):
        stop_api_process()
        start_api_process(resolve_model_input(configured_model_dir), max_length)
        st.rerun()
    if control_cols[1].button("API stoppen", use_container_width=True, disabled=not api_running):
        stopped = stop_api_process()
        if stopped:
            st.warning("API-Prozess wurde beendet.")
        else:
            st.error("API-Prozess konnte nicht sauber beendet werden.")
        st.rerun()
    if api_payload:
        st.json(api_payload)
    st.markdown("**Startbefehl fuer den API-Dienst**")
    st.code(".venv/bin/python serve_api.py", language="bash")
    st.markdown("**Verfuegbare Endpunkte**")
    st.write(f"GET  {status.health_url}")
    st.write(f"POST {status.classify_url}")
    st.markdown("**Beispiel-Payload**")
    default_payload = {
        "texts": [
            "Ich freue mich sehr auf morgen.",
            "Das macht mir Angst.",
            "Das ist eine glatte Luege.",
        ]
    }
    payload_text = st.text_area(
        "JSON-Payload fuer API-Test",
        value=json.dumps(default_payload, ensure_ascii=False, indent=2),
        height=180,
    )
    st.markdown("**Direkter lokaler Funktionstest ohne laufenden Server**")
    api_test_clicked = st.button("API-Logik direkt testen")
    if api_test_clicked:
        reset_error()
        try:
            payload = json.loads(payload_text)
            if not isinstance(payload, dict):
                raise ValueError("Die Payload muss ein JSON-Objekt sein.")
            texts = payload.get("texts")
            if not isinstance(texts, list):
                raise ValueError("Die Payload braucht ein Feld 'texts' vom Typ Liste.")
            st.session_state.api_results = classify_api_texts(texts, runtime, max_length=max_length)
        except Exception as exc:
            st.session_state.error = str(exc)
            st.error(st.session_state.error)
    if st.session_state.api_results:
        st.dataframe(pd.DataFrame(st.session_state.api_results), use_container_width=True, hide_index=True)
    if API_LOG_FILE.exists():
        st.markdown("**API-Log (letzte Zeilen)**")
        log_lines = API_LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
        st.code("\n".join(log_lines[-20:]) or "<leer>", language="text")
