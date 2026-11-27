"""Конфигурация лабораторной работы № 3 (Вариант 05: Городская улица)."""
"Давлатов Мансур МТ-202"
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
CLEAN_DIR = DATASET_DIR / "clean"
NOISE_TYPE = "street"
NOISY_DIR = DATASET_DIR / "noisy" / NOISE_TYPE

RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
PROCESSED_WAV_DIR = RESULTS_DIR / "processed_wav"

DATASET_SUMMARY_CSV = RESULTS_DIR / "dataset_summary.csv"
EXPERIMENT_METRICS_CSV = RESULTS_DIR / "experiment_metrics.csv"
ALL_NOISY_SNR_CSV = RESULTS_DIR / "all_noisy_snr.csv"
NOISE_BAND_ANALYSIS_CSV = RESULTS_DIR / "noise_band_analysis.csv"

SNR_LEVELS = (0, 5, 10, 15)
EXPECTED_SAMPLE_RATE = 8000
EXPECTED_CLEAN_COUNT = 30
EXPECTED_NOISY_COUNT = 120
EXPECTED_TOTAL_COUNT = 150

# Три выбранные фразы для детального исследования (этапы 2, 4, 5):
# - sp01: положительный ΔSNR на всех четырёх уровнях SNR
# - sp11: максимальный прирост SNR на 0 дБ (+3.95 дБ) и переходная зона на 10 дБ
# - sp16: ярко выраженное ограничение линейной фильтрации при высоком SNR (10-15 дБ)
SELECTED_PHRASES = ("sp01", "sp11", "sp16")

# Параметры одного обоснованно выбранного частотного фильтра (scipy.signal):
# Полосовой фильтр Баттерворта 4-го порядка (нуль-фазовая фильтрация sosfiltfilt)
FILTER_NAME = "Butterworth Bandpass"
FILTER_TYPE = "bandpass"
FILTER_ORDER = 4
LOWCUT_HZ = 200.0
HIGHCUT_HZ = 2200.0
ZERO_PHASE = True

# Частотные диапазоны для анализа распределения энергии речи и уличного шума (Гц)
ANALYSIS_BANDS = (
    (0, 100),
    (100, 200),
    (200, 300),
    (300, 500),
    (500, 1000),
    (1000, 2000),
    (2000, 3000),
    (3000, 3400),
    (3400, 4000),
)
