"""Этап 1: сканирование датасета NOIZEUS, сбор характеристик WAV и проверка пар."""
"Кравченко Андрей мт-202"
from __future__ import annotations

import re
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

import config

NOISY_FILENAME_RE = re.compile(r"^(sp\d{2})_([a-z]+)_sn(\d+)$", re.IGNORECASE)
CLEAN_FILENAME_RE = re.compile(r"^(sp\d{2})$", re.IGNORECASE)


def read_wav_audio(path: Path) -> tuple[np.ndarray, int]:
    """Прочитать WAV-файл как массив float64 в диапазоне [-1.0, 1.0) и вернуть (signal, sr)."""
    data, sample_rate = sf.read(path, dtype="float64")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    return data, int(sample_rate)


def _extract_bit_depth(path: Path, subtype: str) -> int:
    """Определить разрядность WAV по заголовку wave или подтипу soundfile."""
    with wave.open(str(path), "rb") as wf:
        sampwidth = wf.getsampwidth()
    if sampwidth > 0:
        return sampwidth * 8
    match = re.search(r"(\d+)", subtype)
    return int(match.group(1)) if match else 16


def _to_dbfs(linear_val: float) -> float:
    """Перевести линейную амплитуду (0..1) в dBFS."""
    if linear_val <= 0.0:
        return -np.inf
    return float(20.0 * np.log10(linear_val))


def collect_wav_metadata(path: Path, dataset_root: Path) -> dict:
    """Извлечь технические характеристики одного WAV-файла."""
    info = sf.info(path)
    signal, sample_rate = read_wav_audio(path)
    num_samples = len(signal)
    duration_sec = num_samples / sample_rate

    min_amp = float(np.min(signal))
    max_amp = float(np.max(signal))
    peak_amp = float(max(abs(min_amp), abs(max_amp)))
    rms = float(np.sqrt(np.mean(signal ** 2)))
    bit_depth = _extract_bit_depth(path, info.subtype)

    rel_path = path.relative_to(dataset_root).as_posix()
    stem = path.stem

    clean_match = CLEAN_FILENAME_RE.match(stem)
    noisy_match = NOISY_FILENAME_RE.match(stem)

    if path.parent.name == "clean" and clean_match:
        record_type = "clean"
        phrase_id = clean_match.group(1).lower()
        noise_type = "none"
        nominal_snr_db = np.nan
    elif noisy_match:
        record_type = "noisy"
        phrase_id = noisy_match.group(1).lower()
        noise_type = noisy_match.group(2).lower()
        nominal_snr_db = int(noisy_match.group(3))
    else:
        raise ValueError(f"Неожиданное имя или расположение файла: {rel_path}")

    return {
        "file_name": path.name,
        "relative_path": rel_path,
        "record_type": record_type,
        "phrase_id": phrase_id,
        "noise_type": noise_type,
        "nominal_snr_db": nominal_snr_db,
        "duration_sec": round(duration_sec, 6),
        "sample_rate_hz": int(sample_rate),
        "channels": int(info.channels),
        "bit_depth": int(bit_depth),
        "num_samples": int(num_samples),
        "min_amplitude": round(min_amp, 6),
        "max_amplitude": round(max_amp, 6),
        "peak_level": round(peak_amp, 6),
        "peak_dbfs": round(_to_dbfs(peak_amp), 3),
        "rms": round(rms, 6),
        "rms_dbfs": round(_to_dbfs(rms), 3),
    }


def scan_dataset(dataset_root: Path = config.DATASET_DIR) -> pd.DataFrame:
    """Просканировать все 150 WAV-файлов датасета и вернуть сводную таблицу."""
    wav_paths = sorted(dataset_root.rglob("*.wav"))
    if not wav_paths:
        raise FileNotFoundError(
            f"WAV-файлы не найдены в {dataset_root}. Сначала запустите python download_dataset.py"
        )

    rows = [collect_wav_metadata(path, dataset_root) for path in wav_paths]
    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=["record_type", "nominal_snr_db", "phrase_id"],
        na_position="first",
    ).reset_index(drop=True)
    return df


def verify_clean_noisy_pairs(summary_df: pd.DataFrame) -> dict:
    """Проверить полноту набора (150 WAV) и соответствие 120 зашумлённых записей 30 эталонам."""
    clean_df = summary_df[summary_df["record_type"] == "clean"]
    noisy_df = summary_df[summary_df["record_type"] == "noisy"]

    clean_ids = set(clean_df["phrase_id"])
    noisy_ids = set(noisy_df["phrase_id"])

    missing_clean = sorted(noisy_ids - clean_ids)
    if missing_clean:
        raise ValueError(f"Отсутствуют чистые эталоны для фраз: {missing_clean}")

    clean_lookup = clean_df.set_index("phrase_id")
    alignment_errors = []
    for _, row in noisy_df.iterrows():
        ref = clean_lookup.loc[row["phrase_id"]]
        if row["sample_rate_hz"] != ref["sample_rate_hz"]:
            alignment_errors.append(
                f"{row['file_name']}: SR={row['sample_rate_hz']} != {ref['sample_rate_hz']}"
            )
        if row["num_samples"] != ref["num_samples"]:
            alignment_errors.append(
                f"{row['file_name']}: samples={row['num_samples']} != {ref['num_samples']}"
            )

    if alignment_errors:
        raise ValueError("Обнаружены несоответствия пар clean/noisy:\n" + "\n".join(alignment_errors))

    snr_counts = noisy_df["nominal_snr_db"].value_counts().sort_index().to_dict()
    return {
        "total_wav": int(len(summary_df)),
        "clean_count": int(len(clean_df)),
        "noisy_count": int(len(noisy_df)),
        "unique_clean_phrases": len(clean_ids),
        "unique_noisy_phrases": len(noisy_ids),
        "noisy_per_snr": {int(k): int(v) for k, v in snr_counts.items()},
        "sample_rates_hz": sorted(summary_df["sample_rate_hz"].unique().tolist()),
        "channels": sorted(summary_df["channels"].unique().tolist()),
        "bit_depths": sorted(summary_df["bit_depth"].unique().tolist()),
        "paired_ok": True,
    }


def get_clean_path(phrase_id: str) -> Path:
    """Путь к чистому эталонному WAV для фразы spXX."""
    return config.CLEAN_DIR / f"{phrase_id}.wav"


def get_noisy_path(phrase_id: str, snr_db: int) -> Path:
    """Путь к зашумлённому WAV для фразы spXX и номинального SNR."""
    return config.NOISY_DIR / f"{snr_db}dB" / f"{phrase_id}_{config.NOISE_TYPE}_sn{snr_db}.wav"
