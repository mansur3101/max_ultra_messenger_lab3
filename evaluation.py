"""Этапы 3 и 5: анализ характеристик шума, расчёт RMS, SNR, ΔSNR и оценка фильтрации."""
"Исаев Максим мт-202"

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from data_loader import get_clean_path, get_noisy_path, read_wav_audio
from preprocessing import apply_bandpass_filter


def compute_rms(signal_arr: np.ndarray) -> float:
    """Среднеквадратичное значение сигнала: sqrt(mean(x^2))."""
    return float(np.sqrt(np.mean(signal_arr ** 2)))


def compute_peak(signal_arr: np.ndarray) -> float:
    """Пиковая амплитуда |x|."""
    return float(np.max(np.abs(signal_arr)))


def check_clipping(signal_arr: np.ndarray, threshold: float = 1.0) -> bool:
    """Проверить наличие клиппинга (выход за пределы [-1.0, 1.0))."""
    return bool(np.max(np.abs(signal_arr)) >= threshold)


def validate_pair_alignment(
    clean: np.ndarray,
    test: np.ndarray,
    sr_clean: int,
    sr_test: int,
    label: str = "",
) -> None:
    """Проверить совпадение частоты дискретизации и числа отсчётов перед расчётом метрик."""
    if sr_clean != sr_test:
        raise ValueError(f"Несовпадение sample rate ({label}): {sr_clean} != {sr_test}")
    if len(clean) != len(test):
        raise ValueError(f"Несовпадение длины сигналов ({label}): {len(clean)} != {len(test)}")


def compute_snr_db(clean: np.ndarray, test: np.ndarray) -> float:
    """Отношение сигнал/шум: 10 * log10(sum(clean^2) / sum((clean - test)^2))."""
    signal_energy = float(np.sum(clean ** 2))
    error_energy = float(np.sum((clean - test) ** 2))
    if error_energy <= 0.0:
        return float("inf")
    return float(10.0 * np.log10(signal_energy / error_energy))


def analyze_noise_frequency_bands(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Рассчитать распределение энергии чистого сигнала и уличного шума по полосам частот."""
    clean_df = summary_df[summary_df["record_type"] == "clean"]
    bands = config.ANALYSIS_BANDS

    clean_band_energy = np.zeros(len(bands), dtype=np.float64)
    noise_band_energy = {lvl: np.zeros(len(bands), dtype=np.float64) for lvl in config.SNR_LEVELS}

    for _, row in clean_df.iterrows():
        phrase_id = row["phrase_id"]
        clean_sig, sr = read_wav_audio(get_clean_path(phrase_id))
        freqs = np.fft.rfftfreq(len(clean_sig), d=1.0 / sr)
        clean_spec = np.fft.rfft(clean_sig)
        clean_pow = np.abs(clean_spec) ** 2

        for idx, (f_low, f_high) in enumerate(bands):
            mask = (freqs >= f_low) & (freqs < f_high if f_high < sr / 2 else freqs <= f_high)
            clean_band_energy[idx] += float(np.sum(clean_pow[mask]))

        for snr_db in config.SNR_LEVELS:
            noisy_sig, sr_n = read_wav_audio(get_noisy_path(phrase_id, snr_db))
            validate_pair_alignment(clean_sig, noisy_sig, sr, sr_n, f"{phrase_id}_{snr_db}dB")
            noise_sig = noisy_sig - clean_sig
            noise_pow = np.abs(np.fft.rfft(noise_sig)) ** 2
            for idx, (f_low, f_high) in enumerate(bands):
                mask = (freqs >= f_low) & (freqs < f_high if f_high < sr / 2 else freqs <= f_high)
                noise_band_energy[snr_db][idx] += float(np.sum(noise_pow[mask]))

    clean_total = float(np.sum(clean_band_energy))
    rows = []
    for idx, (f_low, f_high) in enumerate(bands):
        row_data = {
            "band_hz": f"{f_low}-{f_high}",
            "f_low_hz": f_low,
            "f_high_hz": f_high,
            "clean_energy_pct": round(100.0 * clean_band_energy[idx] / clean_total, 2),
        }
        for snr_db in config.SNR_LEVELS:
            tot = float(np.sum(noise_band_energy[snr_db]))
            row_data[f"noise_{snr_db}dB_pct"] = round(
                100.0 * noise_band_energy[snr_db][idx] / tot, 2
            )
        rows.append(row_data)

    return pd.DataFrame(rows)


def evaluate_all_120_noisy(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Автоматически измерить SNR до и после фильтрации для всех 120 зашумлённых записей."""
    noisy_df = summary_df[summary_df["record_type"] == "noisy"]
    rows = []
    for _, row in noisy_df.iterrows():
        phrase_id = row["phrase_id"]
        snr_db = int(row["nominal_snr_db"])

        clean_sig, sr_c = read_wav_audio(get_clean_path(phrase_id))
        noisy_sig, sr_n = read_wav_audio(get_noisy_path(phrase_id, snr_db))
        validate_pair_alignment(clean_sig, noisy_sig, sr_c, sr_n, row["file_name"])

        filtered_sig = apply_bandpass_filter(noisy_sig, sample_rate=sr_n)
        snr_before = compute_snr_db(clean_sig, noisy_sig)
        snr_after = compute_snr_db(clean_sig, filtered_sig)
        delta_snr = snr_after - snr_before

        rows.append(
            {
                "phrase_id": phrase_id,
                "nominal_snr_db": snr_db,
                "file_name": row["file_name"],
                "rms_clean": round(compute_rms(clean_sig), 6),
                "rms_noisy": round(compute_rms(noisy_sig), 6),
                "rms_filtered": round(compute_rms(filtered_sig), 6),
                "snr_before_db": round(snr_before, 3),
                "snr_after_db": round(snr_after, 3),
                "delta_snr_db": round(delta_snr, 3),
                "clipping_after": check_clipping(filtered_sig),
            }
        )

    return pd.DataFrame(rows).sort_values(
        by=["nominal_snr_db", "phrase_id"]
    ).reset_index(drop=True)


def _make_experiment_comment(stage: str, nominal_snr: int, delta_snr: float) -> str:
    """Сформировать краткий комментарий для строки таблицы экспериментов."""
    if stage == "до":
        return f"Исходный шумный сигнал (номинальный SNR {nominal_snr} дБ)"
    if delta_snr >= 1.0:
        return "Заметное улучшение: подавлен внеполосный уличный шум (<200 Гц и >2200 Гц)"
    if delta_snr > 0.0:
        return "Умеренное улучшение: удалена часть внеполосной помехи без заметных потерь речи"
    if delta_snr > -1.0:
        return "Пограничный эффект: ослабление высокочастотных фонем сравнимо с удалённым шумом"
    return "Снижение SNR: при малом шуме потери речи в полосах <200 и >2200 Гц превышают выигрыш"


def evaluate_selected_experiments(processed_records: list[dict]) -> pd.DataFrame:
    """Сформировать таблицу экспериментов (>=24 строки: по 2 строки «до» и «после» на 12 записей)."""
    filter_params = (
        f"{config.FILTER_NAME}, order={config.FILTER_ORDER}, "
        f"passband={int(config.LOWCUT_HZ)}-{int(config.HIGHCUT_HZ)} Гц, sosfiltfilt"
    )
    rows = []

    for rec in processed_records:
        phrase_id = rec["phrase_id"]
        snr_db = rec["nominal_snr_db"]

        clean_sig, sr_c = read_wav_audio(get_clean_path(phrase_id))
        noisy_sig, sr_n = read_wav_audio(rec["noisy_path"])
        filtered_sig, sr_f = read_wav_audio(rec["filtered_path"])

        validate_pair_alignment(clean_sig, noisy_sig, sr_c, sr_n, f"{phrase_id} sn{snr_db} noisy")
        validate_pair_alignment(
            clean_sig, filtered_sig, sr_c, sr_f, f"{phrase_id} sn{snr_db} filtered"
        )

        snr_before = compute_snr_db(clean_sig, noisy_sig)
        snr_after = compute_snr_db(clean_sig, filtered_sig)
        delta_snr = snr_after - snr_before

        rms_clean = compute_rms(clean_sig)
        rms_noisy = compute_rms(noisy_sig)
        rms_filtered = compute_rms(filtered_sig)

        peak_noisy = compute_peak(noisy_sig)
        peak_filtered = compute_peak(filtered_sig)

        rows.append(
            {
                "phrase_id": phrase_id,
                "nominal_snr_db": snr_db,
                "stage": "до",
                "audio_file": rec["noisy_path"].name,
                "filter_params": "без фильтрации (исходный)",
                "rms_clean": round(rms_clean, 6),
                "rms": round(rms_noisy, 6),
                "peak_level": round(peak_noisy, 6),
                "clipping": check_clipping(noisy_sig),
                "snr_db": round(snr_before, 3),
                "delta_snr_db": 0.0,
                "comment": _make_experiment_comment("до", snr_db, 0.0),
            }
        )
        rows.append(
            {
                "phrase_id": phrase_id,
                "nominal_snr_db": snr_db,
                "stage": "после",
                "audio_file": rec["filtered_path"].name,
                "filter_params": filter_params,
                "rms_clean": round(rms_clean, 6),
                "rms": round(rms_filtered, 6),
                "peak_level": round(peak_filtered, 6),
                "clipping": check_clipping(filtered_sig) or rec["clipped_on_save"],
                "snr_db": round(snr_after, 3),
                "delta_snr_db": round(delta_snr, 3),
                "comment": _make_experiment_comment("после", snr_db, delta_snr),
            }
        )

    return pd.DataFrame(rows)
