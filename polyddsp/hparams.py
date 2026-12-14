"""TensorBoard run comparison metadata and backfill for existing event logs."""
from __future__ import annotations

import argparse
import io
import json
import logging
import math
import subprocess
import tempfile
import time
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from polyddsp.config import model_architecture, refiner_options, global_noise_options

log = logging.getLogger(__name__)

# A common schema in every run keeps columns stable when TensorBoard selects
# an experiment definition. Missing historical values are left unset.
_FIELDS = {
    "dataset": str, "pitch_source": str, "voices": float, "use_z": bool,
    "reverb": bool, "noise_mode": str, "harmonic_conditioning": bool,
    "z_warmup": bool, "noise_warmup": bool, "optimizer": str, "lr": float,
    "batch_size": float, "seed": float, "gru_hidden": float,
    "mlp_hidden": float, "harmonics": float, "precision": str,
    "git_commit": str, "git_dirty": bool,
    "refiner": bool, "correction_mode": str,
    "model_variant": str, "refiner_type": str, "refiner_context": str,
}
_METRICS = {
    "hparams/best_val_mss": "Best checkpoint validation MSS",
    "val/mss": "Latest validation MSS",
    "val/loudness_l1": "Latest loudness L1",
    "val/mfcc": "Latest MFCC",
    "val/multipitch_mean": "Latest multipitch mean",
    "val/final/fad": "Final FAD (pooled)",
    "val/final/fad_val_only": "Final FAD (validation only)",
    "val/final/clap_fd": "Final CLAP FD (pooled)",
    "val/final/clap_fd_val_only": "Final CLAP FD (validation only)",
}


def collect_hparams(cfg: DictConfig) -> dict:
    """Read effective feature settings, supporting saved flat noise configs."""
    paths = {
        "dataset": "experiment.name",
        "pitch_source": "experiment.dataset.pitch_cache_source",
        "voices": "experiment.model.n_voices",
        "use_z": "experiment.model.use_z", "reverb": "experiment.model.use_reverb",
        "z_warmup": "train.z_warmup.enabled", "noise_warmup": "train.noise_warmup.enabled",
        "optimizer": "optim.type", "lr": "optim.lr", "batch_size": "train.batch_size",
        "seed": "run.seed", "gru_hidden": "model.gru_hidden", "mlp_hidden": "model.mlp_hidden",
        "harmonics": "model.n_harmonics", "precision": "train.precision",
    }
    values = {key: OmegaConf.select(cfg, path) for key, path in paths.items()}
    if values["pitch_source"] is None:
        values["pitch_source"] = OmegaConf.select(cfg, "run.pitch_cache_source")
    values["harmonics"] = OmegaConf.select(cfg, "experiment.model.n_harmonics", default=values["harmonics"])
    enabled, conditioning = global_noise_options(cfg.get("model", {}))
    use_noise = OmegaConf.select(cfg, "experiment.model.use_noise", default=True)
    values["noise_mode"] = "disabled" if not use_noise else "global" if enabled else "per_voice"
    values["harmonic_conditioning"] = bool(use_noise and conditioning)
    correction, residual = refiner_options(cfg.get("model", {}))
    values["refiner"] = correction
    values["correction_mode"] = "disabled" if not correction else "residual" if residual else "direct"
    architecture = model_architecture(cfg.get("model", {}))
    values["model_variant"] = architecture["variant"]
    values["refiner_type"] = architecture["refiner"]["type"]
    values["refiner_context"] = architecture["refiner"]["context"]
    return {key: value for key, value in values.items() if value is not None}


def code_provenance() -> dict:
    """Capture local code identity once per training invocation, without writes."""
    root = Path(__file__).resolve().parents[1]
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
            text=True, check=True, timeout=5,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True,
            text=True, check=True, timeout=5,
        ).stdout.strip()
        return {"git_commit": revision, "git_dirty": bool(dirty)}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": "unknown"}


def _experiment_summary():
    from tensorboard.compat.proto.summary_pb2 import Summary, SummaryMetadata
    from tensorboard.plugins.hparams import api_pb2, metadata, plugin_data_pb2

    types = {str: api_pb2.DATA_TYPE_STRING, bool: api_pb2.DATA_TYPE_BOOL, float: api_pb2.DATA_TYPE_FLOAT64}
    experiment = api_pb2.Experiment(
        hparam_infos=[api_pb2.HParamInfo(name=key, type=types[kind]) for key, kind in _FIELDS.items()],
        metric_infos=[api_pb2.MetricInfo(name=api_pb2.MetricName(tag=tag), display_name=label)
                      for tag, label in _METRICS.items()],
    )
    for info in experiment.hparam_infos:
        if info.type == api_pb2.DATA_TYPE_BOOL:
            info.domain_discrete.values.add(bool_value=False)
            info.domain_discrete.values.add(bool_value=True)
    data = plugin_data_pb2.HParamsPluginData(version=metadata.PLUGIN_DATA_VERSION, experiment=experiment)
    return Summary(value=[Summary.Value(
        tag=metadata.EXPERIMENT_TAG,
        metadata=SummaryMetadata(plugin_data=SummaryMetadata.PluginData(
            plugin_name=metadata.PLUGIN_NAME, content=data.SerializeToString(),
        )),
    )])


def ensure_experiment_schema(logdir: Path) -> None:
    """Keep the common schema at the log root, ahead of older run schemas.

    TensorBoard picks one experiment definition. A root definition includes
    newly added columns even when the oldest runs predate those features.
    This file contains schema only, never run parameters or scalar data.
    """
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.summary.writer.record_writer import RecordWriter

    stream = io.BytesIO()
    record = RecordWriter(stream)
    record.write(Event(file_version="brain.Event:2").SerializeToString())
    record.write(Event(summary=_experiment_summary()).SerializeToString())
    record.flush()
    payload = stream.getvalue()
    path = logdir / "events.out.tfevents.hparams_schema"
    if path.exists() and path.read_bytes() == payload:
        return
    logdir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=logdir, prefix=".hparams-schema-", delete=False) as pending:
        pending.write(payload)
        temporary = Path(pending.name)
    temporary.replace(path)


def write_hparams(writer, values: dict, *, trial_id: str, step: int = 0, historical: bool = False) -> None:
    """Attach metadata to the existing run without creating metric points.

    SummaryWriter.add_hparams creates a child run and emits metric points.
    Write the plugin summaries directly instead, preserving existing curves.
    """
    from tensorboard.plugins.hparams import summary_v2

    writer.file_writer.add_summary(_experiment_summary(), global_step=step)
    writer.file_writer.add_summary(summary_v2.hparams_pb(
        values, trial_id=trial_id, start_time_secs=0 if historical else time.time(),
    ), global_step=step)


def start_run_metadata(cfg: DictConfig, out_dir: Path, writer, *, resume_step: int = 0) -> None:
    """Keep initial table metadata stable and retain provenance for each resume.

    TensorBoard treats plugin metadata as immutable per run/tag. Sessions in
    run_metadata.json additionally identify code used by subsequent invocations.
    """
    path = out_dir / "run_metadata.json"
    ensure_experiment_schema(out_dir.parent)
    provenance = code_provenance()
    if path.exists():
        document = json.loads(path.read_text())
    else:
        document = {"version": 1, "hparams": {**collect_hparams(cfg), **provenance}, "sessions": []}
    document["sessions"].append({"time": time.time(), "resume_step": resume_step, **provenance})
    write_hparams(writer, document["hparams"], trial_id=out_dir.name, step=resume_step)
    path.write_text(json.dumps(document, indent=2) + "\n")


def backfill_run(out_dir: Path) -> bool:
    """Add metadata once to a historical run that already has TensorBoard logs."""
    path = out_dir / "run_metadata.json"
    event_dir = out_dir / "tensorboard"
    if path.exists() or not (out_dir / "config.yaml").is_file():
        return False
    if not event_dir.is_dir() or not any(event_dir.glob("events.out.tfevents.*")):
        return False
    from torch.utils.tensorboard import SummaryWriter

    cfg = OmegaConf.load(out_dir / "config.yaml")
    values = {**collect_hparams(cfg), "git_commit": "unknown"}
    # mmap reads checkpoint metadata without materializing the weight/optimizer
    # tensors. Do not infer checkpoint selection from a minimum over scalar logs.
    best = None
    for filename in ("last.pt", "best.pt"):
        checkpoint = out_dir / filename
        if checkpoint.is_file():
            try:
                import torch

                state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
                metric = float(state.get("best_metric", math.inf))
                if math.isfinite(metric):
                    best = (int(state.get("step", 0)), metric)
                del state
                if best is not None:
                    break
            except (OSError, ValueError, RuntimeError):
                log.warning("Could not read best-metric metadata from %s", checkpoint, exc_info=True)
    with SummaryWriter(log_dir=str(event_dir), filename_suffix=".hparams") as writer:
        write_hparams(writer, values, trial_id=out_dir.name, historical=True)
        if best is not None:
            writer.add_scalar("hparams/best_val_mss", best[1], global_step=best[0])
    path.write_text(json.dumps({"version": 1, "hparams": values, "sessions": []}, indent=2) + "\n")
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", default="outputs", type=Path, help="parent of existing run folders")
    args = parser.parse_args(argv)
    ensure_experiment_schema(args.logdir)
    count = 0
    for config in sorted(args.logdir.rglob("config.yaml")):
        if backfill_run(config.parent):
            count += 1
            print(config.parent)
    print(f"Added HParams metadata to {count} run(s). Existing metadata was left in place.")


if __name__ == "__main__":
    main()
