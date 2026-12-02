"""CLAP audio embedding extractor for Serum Finder."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

CLAP_SAMPLE_RATE = 48000


def load_and_preprocess_audio(
    audio_path: Path,
    target_sr: int = CLAP_SAMPLE_RATE,
    trim_top_db: float = 35.0,
    max_duration_sec: float = 10.0,
) -> np.ndarray:
    """Load audio as mono float32 at 48 kHz, trim leading/trailing silence, and cap length."""
    y, _ = librosa.load(str(audio_path), sr=target_sr, mono=True)
    y = np.asarray(y, dtype=np.float32)

    if y.size == 0:
        return np.zeros(target_sr, dtype=np.float32)

    trimmed, _ = librosa.effects.trim(y, top_db=trim_top_db)
    if trimmed.size >= int(0.1 * target_sr):
        y = trimmed

    max_samples = int(max_duration_sec * target_sr)
    if y.size > max_samples:
        y = y[:max_samples]

    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = y / peak
    return y.astype(np.float32)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (arr / norms).astype(np.float32)


class ClapEmbedder:
    """Extracts L2-normalized CLAP audio embeddings using HuggingFace transformers."""

    def __init__(self, model_name: str = "laion/clap-htsat-unfused", device: str | None = None) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor: ClapProcessor | None = None
        self._model: ClapModel | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def load(self) -> None:
        """Lazy-load CLAP model and processor into memory."""
        if self.is_loaded:
            return
        self._processor = ClapProcessor.from_pretrained(self.model_name)
        self._model = ClapModel.from_pretrained(self.model_name).to(self.device)
        self._model.eval()

    def _extract_audio_tensor(self, outputs: object) -> torch.Tensor:
        if isinstance(outputs, torch.Tensor):
            return outputs
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output
        if hasattr(outputs, "audio_embeds") and outputs.audio_embeds is not None:
            return outputs.audio_embeds
        if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            return outputs.last_hidden_state.mean(dim=1)
        raise TypeError(f"Unexpected CLAP output type: {type(outputs)}")

    def embed_waveforms(self, waveforms: list[np.ndarray]) -> np.ndarray:
        """Compute L2-normalized embeddings for a batch of 48 kHz mono waveforms."""
        self.load()
        assert self._processor is not None and self._model is not None

        inputs = self._processor(
            audio=waveforms,
            sampling_rate=CLAP_SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            raw_out = self._model.get_audio_features(**inputs)
            tensor_out = self._extract_audio_tensor(raw_out)
            vecs = tensor_out.detach().cpu().numpy().astype(np.float32)

        return _l2_normalize(vecs)

    def embed_file(self, audio_path: Path) -> np.ndarray:
        """Compute L2-normalized 1D CLAP embedding for a single audio file."""
        waveform = load_and_preprocess_audio(audio_path)
        return self.embed_waveforms([waveform])[0]

    def embed_batch(self, audio_paths: list[Path], batch_size: int = 16) -> np.ndarray:
        """Compute L2-normalized 2D CLAP embeddings (N, D) for a list of audio files."""
        if not audio_paths:
            return np.zeros((0, 512), dtype=np.float32)

        chunks: list[np.ndarray] = []
        for start in range(0, len(audio_paths), batch_size):
            batch_paths = audio_paths[start : start + batch_size]
            waveforms = [load_and_preprocess_audio(p) for p in batch_paths]
            chunks.append(self.embed_waveforms(waveforms))
        return np.vstack(chunks).astype(np.float32)
