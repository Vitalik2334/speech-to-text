r"""ConvertWhisperUk.py - експорт Whisper large-v3 UK в ONNX (int8).

Модель: ihnatov-yuri/whisper-large-v3-turbo-uk. Українська large-v3 існує лише у
варіанті turbo (енкодер large-v3, декодер з 4 шарів).

Запуск в ОКРЕМОМУ середовищі, щоб не чіпати pin transformers==5.22.2 проєкту
(optimum-onnx працює з transformers 4.x). З кореня проєкту, у PowerShell:

    uv venv $env:TEMP\whisper-export-env --python 3.12
    uv pip install --python $env:TEMP\whisper-export-env\Scripts\python.exe "optimum-onnx[onnxruntime]" "transformers<5"
    & $env:TEMP\whisper-export-env\Scripts\python.exe -I App\ConvertWhisperUk.py

Постійне середовище потрібне, бо `uv run --with` на Windows може впасти
з "os error 32" (файл у кеші uv зайнятий іншим процесом).

Результат: ~/.cache/voice_to_text/whisper-large-v3-turbo-uk/ з файлами
encoder_model_int8.onnx, decoder_model_merged_int8.onnx, vocab.json,
added_tokens.json, config.json. Саме цю папку читає DictationApp для ModelName.WHISPER_UK.
Потрібно ~3,2 ГБ на завантаження ваг і тимчасові файли. Готові кроки скрипт пропускає.

Прапорець --fp32 додатково кладе в ту саму папку fp32-файли encoder_model.onnx
і decoder_model_merged.onnx (~3,5 ГБ). Вони потрібні для GPU (FORCE_CPU = False),
а int8-файли для CPU (FORCE_CPU = True). Обидва набори лежать поруч, тож
перемикання FORCE_CPU не потребує перевстановлення:

    & $env:TEMP\whisper-export-env\Scripts\python.exe -I App\ConvertWhisperUk.py --fp32
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

MODEL_ID = "ihnatov-yuri/whisper-large-v3-turbo-uk"
DEFAULT_OUT_DIR = Path.home() / ".cache" / "voice_to_text" / "whisper-large-v3-turbo-uk"
FP32_SUBDIR = "_fp32"
ONNX_PARTS = ("encoder_model", "decoder_model_merged")
# Файли, без яких onnx_asr не завантажить Whisper (див. onnx_asr.models.whisper).
REQUIRED_FILES = ("config.json", "vocab.json", "added_tokens.json")
# Конфіги, які optimum зберігає поруч з ONNX.
SIDECAR_FILES = ("config.json", "generation_config.json", "preprocessor_config.json")
REQUIRED_TOKENS = ("<|startoftranscript|>", "<|endoftext|>", "<|transcribe|>", "<|notimestamps|>", "<|uk|>")


def export_fp32(fp32_dir: Path) -> None:
    from optimum.exporters.onnx import main_export  # noqa: PLC0415

    print(f"Експорт {MODEL_ID} в ONNX fp32 -> {fp32_dir}")
    main_export(MODEL_ID, output=fp32_dir, task="automatic-speech-recognition-with-past")


def fp32_is_ready(fp32_dir: Path) -> bool:
    return all((fp32_dir / f"{part}.onnx").is_file() for part in ONNX_PARTS)


def install_fp32_files(fp32_dir: Path, out_dir: Path) -> None:
    """Переносить fp32-файли частин моделі (разом із зовнішніми даними) з fp32_dir в out_dir."""
    for part in ONNX_PARTS:
        for source in sorted(fp32_dir.glob(f"{part}.onnx*")):
            target = out_dir / source.name
            if target.exists():
                print(f"Пропускаю {target.name}: файл уже є")
                continue
            print(f"Переношу {source.name} -> {out_dir}")
            shutil.move(str(source), str(target))


def quantize_part(fp32_dir: Path, out_dir: Path, part: str) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: PLC0415

    source = fp32_dir / f"{part}.onnx"
    target = out_dir / f"{part}_int8.onnx"
    if target.is_file():
        print(f"Пропускаю {target.name}: файл уже є")
        return target
    if not source.is_file():
        raise FileNotFoundError(f"Немає {source}: optimum не створив цей файл.")
    print(f"Квантування {source.name} -> {target.name}")
    quantize_dynamic(str(source), str(target), weight_type=QuantType.QInt8, use_external_data_format=True)
    return target


def copy_sidecar_files(fp32_dir: Path, out_dir: Path) -> None:
    for name in SIDECAR_FILES:
        source = fp32_dir / name
        if source.is_file():
            shutil.copy2(source, out_dir / name)


def write_vocabulary_files(out_dir: Path) -> None:
    """Створює vocab.json і added_tokens.json із tokenizer.json репозиторію моделі.
    У репозиторії є лише tokenizer.json, optimum його не перетворює,
    а onnx_asr читає саме ці два файли."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    tokenizer_path = Path(hf_hub_download(MODEL_ID, "tokenizer.json"))
    tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    vocabulary: dict[str, int] = tokenizer["model"]["vocab"]
    added_tokens = {token["content"]: token["id"] for token in tokenizer["added_tokens"]}
    missing = [token for token in REQUIRED_TOKENS if token not in vocabulary and token not in added_tokens]
    if missing:
        raise ValueError(f"У tokenizer.json немає службових токенів: {', '.join(missing)}")
    for name, content in (("vocab.json", vocabulary), ("added_tokens.json", added_tokens)):
        (out_dir / name).write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(tokenizer_path, out_dir / "tokenizer.json")


def missing_required_files(out_dir: Path, with_fp32: bool) -> list[str]:
    onnx_files = [f"{part}_int8.onnx" for part in ONNX_PARTS]
    if with_fp32:
        onnx_files += [f"{part}.onnx" for part in ONNX_PARTS]
    return [name for name in (*onnx_files, *REQUIRED_FILES) if not (out_dir / name).is_file()]


def convert(out_dir: Path, keep_fp32: bool, with_fp32: bool = False) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_dir = out_dir / FP32_SUBDIR
    if fp32_is_ready(fp32_dir):
        print(f"Пропускаю експорт: fp32 уже є в {fp32_dir}")
    else:
        export_fp32(fp32_dir)
    for part in ONNX_PARTS:
        quantize_part(fp32_dir, out_dir, part)
    copy_sidecar_files(fp32_dir, out_dir)
    write_vocabulary_files(out_dir)
    if with_fp32:
        install_fp32_files(fp32_dir, out_dir)

    missing = missing_required_files(out_dir, with_fp32)
    if missing:
        print(f"Не вистачає файлів у {out_dir}: {', '.join(missing)}", file=sys.stderr)
        return 1
    if not keep_fp32 and fp32_dir.is_dir():
        shutil.rmtree(fp32_dir)
    print(f"Готово: {out_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Експорт Whisper large-v3 UK в ONNX int8")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--keep-fp32", action="store_true", help="не видаляти проміжну папку fp32")
    parser.add_argument("--fp32", action="store_true",
                        help="додати fp32-файли в папку моделі (потрібні для GPU, FORCE_CPU = False)")
    args = parser.parse_args()
    return convert(args.out_dir, args.keep_fp32, args.fp32)


if __name__ == "__main__":
    sys.exit(main())
