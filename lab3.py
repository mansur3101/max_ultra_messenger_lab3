"""Основной конвейер лабораторной работы № 3 (Вариант 05: Городская улица).

Воспроизводимый запуск от исходных WAV из ./dataset до таблиц, графиков и обработанных WAV.
"""

from __future__ import annotations

import config
from data_loader import scan_dataset, verify_clean_noisy_pairs
from evaluation import (
    analyze_noise_frequency_bands,
    evaluate_all_120_noisy,
    evaluate_selected_experiments,
)
from preprocessing import process_selected_recordings
from visualization import generate_all_plots


def main() -> int:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Этап 1. Сканирование и проверка датасета NOIZEUS (street) ===")
    summary_df = scan_dataset(config.DATASET_DIR)
    pair_report = verify_clean_noisy_pairs(summary_df)
    summary_df.to_csv(config.DATASET_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print(
        f"Всего WAV: {pair_report['total_wav']} "
        f"(clean: {pair_report['clean_count']}, noisy: {pair_report['noisy_count']})"
    )
    print(f"Распределение noisy по папкам SNR: {pair_report['noisy_per_snr']}")
    print(
        f"Параметры аудио: SR={pair_report['sample_rates_hz']} Гц, "
        f"каналы={pair_report['channels']}, разрядность={pair_report['bit_depths']} бит"
    )
    print(f"Таблица характеристик (150 строк) сохранена: {config.DATASET_SUMMARY_CSV}")

    print("\n=== Этап 3. Исследование частотных характеристик уличного шума ===")
    band_df = analyze_noise_frequency_bands(summary_df)
    band_df.to_csv(config.NOISE_BAND_ANALYSIS_CSV, index=False, encoding="utf-8-sig")
    print(band_df.to_string(index=False))

    all_120_df = evaluate_all_120_noisy(summary_df)
    all_120_df.to_csv(config.ALL_NOISY_SNR_CSV, index=False, encoding="utf-8-sig")

    print("\nСводка измеренного SNR и ΔSNR по всем 120 зашумлённым записям:")
    snr_agg = (
        all_120_df.groupby("nominal_snr_db")
        .agg(
            count=("snr_before_db", "count"),
            snr_before_mean=("snr_before_db", "mean"),
            snr_after_mean=("snr_after_db", "mean"),
            delta_snr_mean=("delta_snr_db", "mean"),
            improved_count=("delta_snr_db", lambda s: int((s > 0).sum())),
        )
        .round(3)
    )
    print(snr_agg.to_string())

    print("\n=== Этап 4. Полосовая фильтрация выбранных 12 записей ===")
    print(f"Выбранные фразы: {config.SELECTED_PHRASES}")
    print(
        f"Фильтр: {config.FILTER_NAME}, порядок={config.FILTER_ORDER}, "
        f"полоса={int(config.LOWCUT_HZ)}-{int(config.HIGHCUT_HZ)} Гц, sosfiltfilt"
    )
    processed_records = process_selected_recordings()
    print(f"Сохранено обработанных WAV: {len(processed_records)} -> {config.PROCESSED_WAV_DIR}")

    print("\n=== Этап 5. Оценка результата до и после фильтрации (24 строки) ===")
    exp_df = evaluate_selected_experiments(processed_records)
    exp_df.to_csv(config.EXPERIMENT_METRICS_CSV, index=False, encoding="utf-8-sig")
    cols_to_print = [
        "phrase_id",
        "nominal_snr_db",
        "stage",
        "rms",
        "peak_level",
        "clipping",
        "snr_db",
        "delta_snr_db",
    ]
    print(exp_df[cols_to_print].to_string(index=False))
    print(f"Таблица экспериментов сохранена: {config.EXPERIMENT_METRICS_CSV}")

    print("\n=== Этап 2 и 5. Генерация графиков ===")
    plots = generate_all_plots(summary_df, band_df, exp_df, all_120_df)
    print(f"Сгенерировано графиков: {len(plots)} -> {config.PLOTS_DIR}")
    for p in plots:
        print(f"  - {p.name}")

    print("\nГОТОВО: весь конвейер выполнен успешно.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
