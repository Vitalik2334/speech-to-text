"""whisper_logprobs.py - Whisper (експорт optimum), який повертає logprob кожного токена.

Стандартний WhisperHf з onnx_asr на кожному кроці бере argmax і зберігає лише
номер токена, тому TimestampedResult.logprobs для Whisper порожній. Без logprobs
фільтр шуму DictationApp (is_low_confidence) завжди каже «не шум».
Цей клас рахує log_softmax вибраного токена, як onnx_asr робить для NeMo-моделей.

Спирається на внутрішній API onnx_asr 0.12 (_decode, _encode, _transcribe_input,
Manager._create_preprocessor, Manager._create_asr_adapter). Після оновлення
onnx_asr цей модуль треба перевірити.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
from onnx_asr.adapters import TextResultsAsrAdapter
from onnx_asr.asr import TimestampedResult
from onnx_asr.loader import Manager
from onnx_asr.models.whisper import WhisperHf
from onnx_asr.onnx import update_onnx_providers
from onnx_asr.resolver import Resolver

DEFAULT_LANGUAGE = "uk"
MAX_LENGTH = 448                  # межа токенів Whisper, разом із початковими
SPECIAL_TOKEN_PREFIX = "<|"


def _log_softmax(logits: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


class WhisperWithLogprobs(WhisperHf):
    """Whisper, що повертає текст, токени і logprob кожного токена."""

    def providers_in_use(self) -> list[str]:
        """Провайдери onnxruntime, на яких справді працює енкодер (CUDA може мовчки не запуститися)."""
        return self._encoder.get_providers()

    def recognize_batch(self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64],
                        /, **kwargs: object | None) -> Iterator[TimestampedResult]:
        input_encoding = self._encode(waveforms, waveforms_len)
        input_tokens = np.repeat(self._transcribe_input, len(waveforms), axis=0)
        input_tokens[:, 1] = self._tokens[f"<|{kwargs.get('language') or DEFAULT_LANGUAGE}|>"]
        prompt_length = input_tokens.shape[-1]
        tokens, logprobs = self._decode_with_logprobs(input_encoding, input_tokens)
        return (self._build_result(row_tokens[prompt_length:], row_logprobs)
                for row_tokens, row_logprobs in zip(tokens, logprobs, strict=True))

    def _decode_with_logprobs(self, input_features, tokens: npt.NDArray[np.int64]
                              ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        """Жадібне декодування, як у WhisperHf._decoding, плюс logprob вибраного токена."""
        state = self._create_state()
        step_logprobs: list[npt.NDArray[np.float32]] = []
        for _ in range(tokens.shape[-1], MAX_LENGTH):
            logits, state = self._decode(tokens, state, input_features)
            last_logits = logits[:, -1]
            next_tokens = last_logits.argmax(axis=-1)
            chosen = _log_softmax(last_logits)[np.arange(len(next_tokens)), next_tokens]
            finished = tokens[:, -1] == self._eos_token_id
            next_tokens[finished] = self._eos_token_id
            chosen[finished] = 0.0
            tokens = np.hstack((tokens, next_tokens[:, None]))
            step_logprobs.append(chosen)
            if (tokens[:, -1] == self._eos_token_id).all():
                break
        return tokens, np.stack(step_logprobs, axis=1)

    def _build_result(self, generated: npt.NDArray[np.int64],
                      logprobs: npt.NDArray[np.float32]) -> TimestampedResult:
        """Текст і пари (токен, logprob) без службових токенів і без усього після eos."""
        ids = [int(token) for token in generated]
        if self._eos_token_id in ids:
            ids = ids[:ids.index(self._eos_token_id)]
        # zip обрізає logprobs до ids: кроки після eos не потрібні.
        kept = [(self._vocab[token], float(logprob)) for token, logprob in zip(ids, logprobs)
                if not self._vocab[token].startswith(SPECIAL_TOKEN_PREFIX)]
        text = self._decode_tokens(np.asarray(ids, dtype=np.int64)).text
        return TimestampedResult(text, None, [token for token, _ in kept], [logprob for _, logprob in kept])


def expected_model_files(quantization: str | None) -> list[str]:
    """Файли експорту, які потрібні для вказаної квантизації (None - fp32)."""
    suffix = f"_{quantization}" if quantization else ""
    return [f"encoder_model{suffix}.onnx", f"decoder_model_merged{suffix}.onnx",
            "vocab.json", "added_tokens.json", "config.json"]


def missing_files_message(model_dir: Path, quantization: str | None, missing: Sequence[str]) -> str:
    """Що робити, якщо у папці моделі немає файлів потрібної точності."""
    precision = quantization or "fp32"
    if quantization:
        fix = "Створіть їх: запустіть App/ConvertWhisperUk.py. Або вимкніть CPU-режим: FORCE_CPU = False (GPU, fp32)."
    else:
        fix = ("Створіть їх: запустіть App/ConvertWhisperUk.py --fp32. "
               "Або працюйте на CPU: FORCE_CPU = True (int8).")
    return f"У {model_dir} немає файлів {precision}: {', '.join(missing)}. {fix}"


def load_whisper_with_logprobs(model_dir: Path, providers: Sequence[str],
                               quantization: str | None) -> TextResultsAsrAdapter:
    """Whisper з папки model_dir (результат App/ConvertWhisperUk.py).
    Збирає модель вручну, бо onnx_asr.load_model не вміє брати власний клас.
    Повертає той самий адаптер, що й load_model: .with_timestamps() працює як завжди."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Немає папки моделі {model_dir}. Запустіть App/ConvertWhisperUk.py.")
    missing = [name for name in expected_model_files(quantization) if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(missing_files_message(model_dir, quantization, missing))
    manager = Manager(providers=list(providers))
    resolver = Resolver(WhisperWithLogprobs, None, model_dir, offline=True)
    config = update_onnx_providers(
        manager.default_onnx_config, excluded_providers=WhisperWithLogprobs._get_excluded_providers())
    asr = WhisperWithLogprobs(resolver.resolve_model(quantization=quantization),
                              manager._create_preprocessor, config)
    return manager._create_asr_adapter(asr)
