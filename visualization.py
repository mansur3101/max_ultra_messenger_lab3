"""Этапы 2, 3, 5: построение графиков с сопоставимыми шкалами и единицами измерения."""
"""Соболев Вадим МТ-202"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

import config
from data_loader import get_clean_path, get_noisy_path, read_wav_audio
from preprocessing import get_filter_frequency_response

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
})


def _compute_fft_db(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Вычислить односторонний амплитудный спектр FFT в дБ (нормировка по длине с окном Ханна)."""
    window = np.hanning(len(audio))
    norm_factor = np.sum(window) / 2.0
    spectrum = np.fft.rfft(audio * window)
    mag = np.abs(spectrum) / max(norm_factor, 1e-12)
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-8))
    freqs = np.fft.rfftfreq(len(audio), d=1.0 / sample_rate)
    return freqs, mag_db


def _compute_spectrogram_db(
    audio: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Вычислить спектрограмму в дБ (окно Ханна 32 мс, перекрытие 75%)."""
    freqs, times, sxx = signal.spectrogram(
        audio,
        fs=sample_rate,
        window="hann",
        nperseg=256,
        noverlap=192,
        nfft=512,
        scaling="spectrum",
        mode="magnitude",
    )
    sxx_db = 20.0 * np.log10(np.maximum(sxx, 1e-7))
    return times, freqs, sxx_db


def plot_noise_spectrum_profile(
    summary_df: pd.DataFrame,
    band_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Построить усреднённый профиль СПМ (Welch) речи и шума + доли энергии по полосам + АЧХ фильтра."""
    clean_df = summary_df[summary_df["record_type"] == "clean"]
    nperseg = 512

    clean_psd_sum = None
    noise_psd_sums = {lvl: None for lvl in config.SNR_LEVELS}
    freqs_ref = None

    for _, row in clean_df.iterrows():
        sp = row["phrase_id"]
        c, sr = read_wav_audio(get_clean_path(sp))
        f, p_clean = signal.welch(c, fs=sr, window="hann", nperseg=nperseg, noverlap=256)
        freqs_ref = f
        clean_psd_sum = p_clean if clean_psd_sum is None else clean_psd_sum + p_clean

        for lvl in config.SNR_LEVELS:
            n, _ = read_wav_audio(get_noisy_path(sp, lvl))
            noise = n - c
            _, p_noise = signal.welch(noise, fs=sr, window="hann", nperseg=nperseg, noverlap=256)
            noise_psd_sums[lvl] = (
                p_noise if noise_psd_sums[lvl] is None else noise_psd_sums[lvl] + p_noise
            )

    n_phrases = len(clean_df)
    clean_psd_db = 10.0 * np.log10(np.maximum(clean_psd_sum / n_phrases, 1e-16))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Левый график: усреднённая СПМ чистой речи и уличного шума на 4 уровнях SNR
    ax0 = axes[0]
    ax0.plot(freqs_ref, clean_psd_db, label="Чистая речь (среднее по 30 фразам)", color="black", lw=2.0)
    colors = {0: "#d62728", 5: "#ff7f0e", 10: "#2ca02c", 15: "#1f77b4"}
    for lvl in config.SNR_LEVELS:
        psd_db = 10.0 * np.log10(np.maximum(noise_psd_sums[lvl] / n_phrases, 1e-16))
        ax0.plot(freqs_ref, psd_db, label=f"Шум (улица), {lvl} дБ", color=colors[lvl], lw=1.6)

    ax0.axvspan(config.LOWCUT_HZ, config.HIGHCUT_HZ, color="#1f77b4", alpha=0.08,
                label=f"Полоса пропускания фильтра ({int(config.LOWCUT_HZ)}–{int(config.HIGHCUT_HZ)} Гц)")
    ax0.axvline(config.LOWCUT_HZ, color="#1f77b4", ls="--", lw=1.1)
    ax0.axvline(config.HIGHCUT_HZ, color="#1f77b4", ls="--", lw=1.1)
    ax0.set_xlim(0, config.EXPECTED_SAMPLE_RATE / 2)
    ax0.set_xlabel("Частота, Гц")
    ax0.set_ylabel("Спектральная плотность мощности, дБ/Гц")
    ax0.set_title("Усреднённая СПМ чистой речи и уличного шума")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="lower left", fontsize=8.5)

    # Правый график: распределение энергии по полосам частот (%) + АЧХ фильтра на второй оси
    ax1 = axes[1]
    x = np.arange(len(band_df))
    w = 0.25
    ax1.bar(x - w, band_df["clean_energy_pct"], width=w, label="Чистая речь, %", color="#2c3e50")
    ax1.bar(x, band_df["noise_0dB_pct"], width=w, label="Шум 0 дБ, %", color="#d62728")
    ax1.bar(x + w, band_df["noise_15dB_pct"], width=w, label="Шум 15 дБ, %", color="#1f77b4")
    ax1.set_xticks(x)
    ax1.set_xticklabels(band_df["band_hz"], rotation=30, ha="right")
    ax1.set_xlabel("Частотная полоса, Гц")
    ax1.set_ylabel("Доля полной энергии, %")
    ax1.set_title("Распределение энергии речи и уличного шума по полосам")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_filter_response(output_path: Path) -> None:
    """Построить АЧХ выбранного полосового фильтра Баттерворта (sosfiltfilt)."""
    freqs, mag_db = get_filter_frequency_response()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(freqs, mag_db, color="#1f77b4", lw=2.0,
            label=f"Баттерворт {config.FILTER_ORDER}-го порядка (sosfiltfilt)")
    ax.axvline(config.LOWCUT_HZ, color="#d62728", ls="--", lw=1.2,
               label=f"Нижняя частота среза: {int(config.LOWCUT_HZ)} Гц")
    ax.axvline(config.HIGHCUT_HZ, color="#2ca02c", ls="--", lw=1.2,
               label=f"Верхняя частота среза: {int(config.HIGHCUT_HZ)} Гц")
    ax.axhline(-6.0, color="gray", ls=":", lw=1.0, label="-6 дБ (граница при двойном проходе)")
    ax.set_xlim(0, config.EXPECTED_SAMPLE_RATE / 2)
    ax.set_ylim(-60, 3)
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Амплитуда, дБ")
    ax.set_title("Эквивалентная АЧХ полосового фильтра (200–2200 Гц, нуль-фазовый режим)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower center", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _load_phrase_series(phrase_id: str) -> tuple[int, list[tuple[str, np.ndarray]]]:
    """Загрузить чистую запись и 4 зашумлённые версии для одной фразы."""
    clean_sig, sr = read_wav_audio(get_clean_path(phrase_id))
    series = [("Чистый эталон", clean_sig)]
    for lvl in config.SNR_LEVELS:
        noisy_sig, _ = read_wav_audio(get_noisy_path(phrase_id, lvl))
        series.append((f"Улица, SNR = {lvl} дБ", noisy_sig))
    return sr, series


def plot_phrase_waveforms(phrase_id: str, output_path: Path) -> None:
    """Построить waveform для чистой записи и 4 уровней шума в едином масштабе по осям X и Y."""
    sr, series = _load_phrase_series(phrase_id)
    max_abs = max(float(np.max(np.abs(sig))) for _, sig in series) * 1.05
    duration = len(series[0][1]) / sr
    times = np.arange(len(series[0][1])) / sr

    fig, axes = plt.subplots(len(series), 1, figsize=(11, 9.5), sharex=True, sharey=True)
    colors = ["#2c3e50", "#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"]

    for ax, (title, sig), color in zip(axes, series, colors):
        ax.plot(times, sig, color=color, lw=0.7)
        ax.set_title(f"{phrase_id}: {title}", loc="left", fontsize=10)
        ax.set_ylabel("Амплитуда")
        ax.set_ylim(-max_abs, max_abs)
        ax.set_xlim(0.0, duration)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Время, с")
    fig.suptitle(f"Осциллограммы (Waveform) фразы {phrase_id} при разных уровнях шума", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_phrase_fft(phrase_id: str, output_path: Path) -> None:
    """Построить спектры FFT для чистой и 4 зашумлённых записей в едином масштабе."""
    sr, series = _load_phrase_series(phrase_id)
    specs = [(label, *_compute_fft_db(sig, sr)) for label, sig in series]

    fig, axes = plt.subplots(len(specs), 1, figsize=(11, 9.5), sharex=True, sharey=True)
    colors = ["#2c3e50", "#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"]

    db_max = max(float(np.max(mag)) for _, _, mag in specs) + 3.0
    db_min = max(db_max - 90.0, -110.0)

    for ax, (label, freqs, mag_db), color in zip(axes, specs, colors):
        ax.plot(freqs, mag_db, color=color, lw=0.8)
        ax.axvline(config.LOWCUT_HZ, color="#555555", ls="--", lw=0.9)
        ax.axvline(config.HIGHCUT_HZ, color="#555555", ls="--", lw=0.9)
        ax.set_title(f"{phrase_id}: {label}", loc="left", fontsize=10)
        ax.set_ylabel("Уровень, дБ")
        ax.set_ylim(db_min, db_max)
        ax.set_xlim(0.0, sr / 2.0)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Частота, Гц")
    fig.suptitle(
        f"Амплитудные спектры FFT фразы {phrase_id} (пунктир — границы фильтра {int(config.LOWCUT_HZ)}–{int(config.HIGHCUT_HZ)} Гц)",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_phrase_spectrograms(phrase_id: str, output_path: Path) -> None:
    """Построить спектрограммы для чистой записи и 4 уровней шума с общей цветовой шкалой."""
    sr, series = _load_phrase_series(phrase_id)
    specs = [(label, *_compute_spectrogram_db(sig, sr)) for label, sig in series]

    vmax = max(float(np.max(sxx)) for _, _, _, sxx in specs)
    vmin = vmax - 75.0

    fig, axes = plt.subplots(len(specs), 1, figsize=(11, 10.5), sharex=True, sharey=True)
    mesh = None
    for ax, (label, times, freqs, sxx_db) in zip(axes, specs):
        mesh = ax.pcolormesh(
            times, freqs, sxx_db, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax
        )
        ax.axhline(config.LOWCUT_HZ, color="cyan", ls="--", lw=0.8, alpha=0.8)
        ax.axhline(config.HIGHCUT_HZ, color="cyan", ls="--", lw=0.8, alpha=0.8)
        ax.set_title(f"{phrase_id}: {label}", loc="left", fontsize=10)
        ax.set_ylabel("Частота, Гц")
        ax.set_ylim(0.0, sr / 2.0)

    axes[-1].set_xlabel("Время, с")
    fig.subplots_adjust(right=0.88, hspace=0.32, top=0.93)
    cbar_ax = fig.add_axes([0.90, 0.12, 0.02, 0.78])
    cbar = fig.colorbar(mesh, cax=cbar_ax)
    cbar.set_label("Амплитуда, дБ")
    fig.suptitle(f"Спектрограммы фразы {phrase_id} (единая шкала, дБ)", fontsize=12)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_filtering_comparison(
    phrase_id: str,
    exp_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Сравнить спектры до и после фильтрации с чистым эталоном для 4 уровней SNR."""
    clean_sig, sr = read_wav_audio(get_clean_path(phrase_id))
    freqs_c, mag_c = _compute_fft_db(clean_sig, sr)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True, sharey=True)
    all_mags = [mag_c]
    panel_data = []

    for snr_db in config.SNR_LEVELS:
        noisy_sig, _ = read_wav_audio(get_noisy_path(phrase_id, snr_db))
        filt_path = config.PROCESSED_WAV_DIR / f"{phrase_id}_{config.NOISE_TYPE}_sn{snr_db}_filtered.wav"
        filt_sig, _ = read_wav_audio(filt_path)

        freqs_n, mag_n = _compute_fft_db(noisy_sig, sr)
        freqs_f, mag_f = _compute_fft_db(filt_sig, sr)
        all_mags.extend([mag_n, mag_f])

        row_before = exp_df[
            (exp_df["phrase_id"] == phrase_id)
            & (exp_df["nominal_snr_db"] == snr_db)
            & (exp_df["stage"] == "до")
        ].iloc[0]
        row_after = exp_df[
            (exp_df["phrase_id"] == phrase_id)
            & (exp_df["nominal_snr_db"] == snr_db)
            & (exp_df["stage"] == "после")
        ].iloc[0]

        panel_data.append((snr_db, freqs_n, mag_n, freqs_f, mag_f, row_before, row_after))

    db_max = max(float(np.max(m)) for m in all_mags) + 3.0
    db_min = max(db_max - 90.0, -110.0)

    for ax, (snr_db, fn, mn, ff, mf, rb, ra) in zip(axes.flat, panel_data):
        ax.plot(fn, mn, label=f"До фильтра (SNR={rb['snr_db']:.2f} дБ)", color="#d62728", alpha=0.65, lw=0.9)
        ax.plot(freqs_c, mag_c, label="Чистый эталон", color="black", alpha=0.75, lw=0.9)
        ax.plot(
            ff,
            mf,
            label=f"После фильтра (SNR={ra['snr_db']:.2f} дБ, Δ={ra['delta_snr_db']:+.2f} дБ)",
            color="#1f77b4",
            lw=1.0,
        )
        ax.axvline(config.LOWCUT_HZ, color="gray", ls="--", lw=0.9)
        ax.axvline(config.HIGHCUT_HZ, color="gray", ls="--", lw=0.9)
        ax.set_title(f"{phrase_id}, номинальный SNR = {snr_db} дБ", fontsize=10.5)
        ax.set_xlim(0.0, sr / 2.0)
        ax.set_ylim(db_min, db_max)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left", fontsize=8)

    for ax in axes[1, :]:
        ax.set_xlabel("Частота, Гц")
    for ax in axes[:, 0]:
        ax.set_ylabel("Уровень спектра, дБ")

    fig.suptitle(
        f"Сравнение спектров до и после полосовой фильтрации (200–2200 Гц): фраза {phrase_id}",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_snr_summary(
    exp_df: pd.DataFrame,
    all_120_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Построить итоговую сводку SNR до/после и ΔSNR для 12 выбранных и всех 120 записей."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Левый график: ΔSNR для 3 выбранных фраз по 4 уровням
    ax0 = axes[0]
    after_df = exp_df[exp_df["stage"] == "после"]
    x = np.arange(len(config.SNR_LEVELS))
    width = 0.25
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]

    for idx, phrase_id in enumerate(config.SELECTED_PHRASES):
        sub = after_df[after_df["phrase_id"] == phrase_id].sort_values("nominal_snr_db")
        vals = sub["delta_snr_db"].values
        bars = ax0.bar(x + (idx - 1) * width, vals, width=width, label=phrase_id, color=colors[idx])
        for bar, val in zip(bars, vals):
            y_pos = val + (0.08 if val >= 0 else -0.22)
            ax0.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{val:+.2f}",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=7.5,
            )

    ax0.axhline(0.0, color="black", lw=1.0)
    ax0.set_xticks(x)
    ax0.set_xticklabels([f"{lvl} дБ" for lvl in config.SNR_LEVELS])
    ax0.set_xlabel("Номинальный уровень SNR")
    ax0.set_ylabel("ΔSNR, дБ")
    ax0.set_title("Изменение SNR (ΔSNR) для 12 выбранных записей")
    ax0.grid(True, axis="y", alpha=0.3)
    ax0.legend(title="Фраза")

    # Правый график: распределение ΔSNR по всем 120 записям (boxplot + среднее)
    ax1 = axes[1]
    grouped = [
        all_120_df[all_120_df["nominal_snr_db"] == lvl]["delta_snr_db"].values
        for lvl in config.SNR_LEVELS
    ]
    bp = ax1.boxplot(grouped, positions=x, widths=0.45, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#a6cee3")
        patch.set_alpha(0.75)
    means = [float(np.mean(g)) for g in grouped]
    ax1.plot(x, means, "o--", color="#d62728", lw=1.5, label="Среднее ΔSNR по 30 фразам")
    for xi, m in zip(x, means):
        ax1.annotate(f"{m:+.2f} дБ", (xi, m), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8.5, color="#d62728", fontweight="bold")

    ax1.axhline(0.0, color="black", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{lvl} дБ" for lvl in config.SNR_LEVELS])
    ax1.set_xlabel("Номинальный уровень SNR")
    ax1.set_ylabel("ΔSNR, дБ")
    ax1.set_title("Распределение ΔSNR по всем 120 зашумлённым записям")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_plots(
    summary_df: pd.DataFrame,
    band_df: pd.DataFrame,
    exp_df: pd.DataFrame,
    all_120_df: pd.DataFrame,
    plots_dir: Path = config.PLOTS_DIR,
) -> list[Path]:
    """Сгенерировать полный комплект графиков лабораторной работы № 3."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    p_profile = plots_dir / "fig01_noise_spectrum_profile.png"
    plot_noise_spectrum_profile(summary_df, band_df, p_profile)
    generated.append(p_profile)

    p_filter = plots_dir / "fig02_filter_response.png"
    plot_filter_response(p_filter)
    generated.append(p_filter)

    for phrase_id in config.SELECTED_PHRASES:
        p_wave = plots_dir / f"fig03_waveform_{phrase_id}.png"
        plot_phrase_waveforms(phrase_id, p_wave)
        generated.append(p_wave)

        p_fft = plots_dir / f"fig04_fft_{phrase_id}.png"
        plot_phrase_fft(phrase_id, p_fft)
        generated.append(p_fft)

        p_spec = plots_dir / f"fig05_spectrogram_{phrase_id}.png"
        plot_phrase_spectrograms(phrase_id, p_spec)
        generated.append(p_spec)

        p_comp = plots_dir / f"fig06_filtering_comparison_{phrase_id}.png"
        plot_filtering_comparison(phrase_id, exp_df, p_comp)
        generated.append(p_comp)

    p_snr = plots_dir / "fig07_snr_summary.png"
    plot_snr_summary(exp_df, all_120_df, p_snr)
    generated.append(p_snr)

    return generated
