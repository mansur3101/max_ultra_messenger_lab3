"""Этап 4: частотная фильтрация речи с помощью scipy.signal и сохранение WAV."""
"""Исмаилов Богдан мт-202"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

import config
from data_loader import get_noisy_path, read_wav_audio


def design_bandpass_filter(
    sample_rate: int = config.EXPECTED_SAMPLE_RATE,
    lowcut_hz: float = config.LOWCUT_HZ,
    highcut_hz: float = config.HIGHCUT_HZ,
    order: int = config.FILTER_ORDER,
) -> np.ndarray:
    """Спроектировать полосовой фильтр Баттерворта в представлении SOS.

    Используются секции второго порядка (SOS) для численной устойчивости.
    """
    nyquist = 0.5 * sample_rate
    if not (0.0 < lowcut_hz < highcut_hz < nyquist):
        raise ValueError(
            f"Некорректные частоты среза ({lowcut_hz}, {highcut_hz}) для fs={sample_rate} Гц"
        )
    return signal.butter(
        N=order,
        Wn=(lowcut_hz, highcut_hz),
        btype=config.FILTER_TYPE,
        fs=sample_rate,
        output="sos",
    )


def apply_bandpass_filter(
    audio: np.ndarray,
    sample_rate: int = config.EXPECTED_SAMPLE_RATE,
    lowcut_hz: float = config.LOWCUT_HZ,
    highcut_hz: float = config.HIGHCUT_HZ,
    order: int = config.FILTER_ORDER,
) -> np.ndarray:
    """Применить нуль-фазовую полосовую фильтрацию (sosfiltfilt) к сигналу.

    Двухпроходная фильтрация sosfiltfilt устраняет фазовые сдвиги и групповую задержку,
    сохраняя точное временное выравнивание с чистым эталоном.
    """
    sos = design_bandpass_filter(
        sample_rate=sample_rate,
        lowcut_hz=lowcut_hz,
        highcut_hz=highcut_hz,
        order=order,
    )
    return signal.sosfiltfilt(sos, audio)


def get_filter_frequency_response(
    sample_rate: int = config.EXPECTED_SAMPLE_RATE,
    lowcut_hz: float = config.LOWCUT_HZ,
    highcut_hz: float = config.HIGHCUT_HZ,
    order: int = config.FILTER_ORDER,
    worN: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Вернуть (freqs_hz, magnitude_db) для эквивалентной АЧХ нуль-фазового фильтра |H(f)|^2."""
    sos = design_bandpass_filter(
        sample_rate=sample_rate,
        lowcut_hz=lowcut_hz,
        highcut_hz=highcut_hz,
        order=order,
    )
    freqs, h = signal.sosfreqz(sos, worN=worN, fs=sample_rate)
    # При sosfiltfilt сигнал проходит фильтр дважды (вперёд и назад): |H_eff(f)| = |H(f)|^2
    mag = np.abs(h) ** 2
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    return freqs, mag_db


def save_filtered_wav(
    audio: np.ndarray,
    sample_rate: int,
    output_path: Path,
) -> bool:
    """Сохранить обработанный сигнал в 16-bit PCM WAV без клиппинга.

    Возвращает True, если обнаружено превышение диапазона [-1.0, 1.0) (клиппинг).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(audio)))
    clipped = peak >= 1.0
    safe_audio = np.clip(audio, -1.0, 1.0 - 1.0 / 32768.0)
    sf.write(output_path, safe_audio, sample_rate, subtype="PCM_16")
    return clipped


def process_selected_recordings(
    phrases: tuple[str, ...] = config.SELECTED_PHRASES,
    snr_levels: tuple[int, ...] = config.SNR_LEVELS,
    output_dir: Path = config.PROCESSED_WAV_DIR,
) -> list[dict]:
    """Обработать 12 выбранных записей (3 фразы x 4 SNR) и сохранить обработанные WAV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_records: list[dict] = []

    for phrase_id in phrases:
        for snr_db in snr_levels:
            noisy_path = get_noisy_path(phrase_id, snr_db)
            noisy_sig, sr = read_wav_audio(noisy_path)
            filtered_sig = apply_bandpass_filter(noisy_sig, sample_rate=sr)

            out_name = f"{phrase_id}_{config.NOISE_TYPE}_sn{snr_db}_filtered.wav"
            out_path = output_dir / out_name
            clipped_before_write = save_filtered_wav(filtered_sig, sr, out_path)

            processed_records.append(
                {
                    "phrase_id": phrase_id,
                    "nominal_snr_db": snr_db,
                    "noisy_path": noisy_path,
                    "filtered_path": out_path,
                    "sample_rate_hz": sr,
                    "clipped_on_save": clipped_before_write,
                }
            )

    return processed_records
