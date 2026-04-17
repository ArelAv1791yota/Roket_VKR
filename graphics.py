import numpy as np
import matplotlib
import time
import torch

matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class MplCanvas(FigureCanvas):
    """Холст для matplotlib графиков"""

    def __init__(self, parent=None, width=8, height=6, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super(MplCanvas, self).__init__(self.fig)
        self.setParent(parent)

    def clear(self):
        """Очистка фигуры"""
        self.fig.clear()


class SignalPlotter:
    """Класс для построения графиков сигналов"""

    @staticmethod
    def plot_signal_segment(canvas, calculator, signal, start_symbol, num_symbols):
        """Построение графика сегмента сигнала"""
        canvas.clear()

        segment_signal, segment_time, info = calculator.get_signal_segment(
            signal, start_symbol, num_symbols
        )

        if segment_signal is None:
            return False

        ax = canvas.fig.add_subplot(111)

        # График сигнала
        ax.plot(segment_time, segment_signal, 'b-', linewidth=1.5)
        ax.set_title(f'Сигнал: символы {info["symbols"][0]} - {info["symbols"][-1]}',
                     fontsize=12)
        ax.set_xlabel('Время (нс)')
        ax.set_ylabel('Амплитуда')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([-1.2, 1.2])

        # Границы символов и подписи времени
        T_sym_ns = calculator.T_symbol * 1e9

        # Находим все позиции границ символов
        boundary_positions = []
        for i in range(len(info['symbols']) + 1):
            if i == 0:
                x_pos = segment_time[0]
            else:
                x_pos = segment_time[0] + i * T_sym_ns

            boundary_positions.append(x_pos)

            # Рисуем вертикальную линию для границы (кроме начала)
            if i > 0 and i < len(info['symbols']):
                ax.axvline(x=x_pos, color='r', linestyle='--', alpha=0.5)

        # Добавляем подписи времени на оси X для границ символов
        ax.set_xticks(boundary_positions)
        ax.set_xticklabels([f'{pos:.1f}' for pos in boundary_positions], rotation=45)

        # Подписи фаз
        for i, symbol_idx in enumerate(info['symbols']):
            x_center = segment_time[0] + i * T_sym_ns + T_sym_ns / 2
            ax.text(x_center, 0.8, f'{info["phases"][i]:.1f}°',
                    ha='center', fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="yellow", alpha=0.7))

        canvas.fig.tight_layout()
        canvas.draw()
        return True


class ConstellationPlotter:
    """Класс для построения фазовых созвездий"""

    @staticmethod
    def plot(canvas, calculator, signal):
        """Построение фазового созвездия"""
        canvas.clear()

        i_points, q_points = calculator.get_constellation_points(signal)

        ax = canvas.fig.add_subplot(111)

        # Точки созвездия
        ax.scatter(i_points, q_points, c='blue', s=50, alpha=0.7)

        # Окружность
        circle = plt.Circle((0, 0), 1, fill=False, color='gray', linestyle='--', alpha=0.5)
        ax.add_patch(circle)

        # Линии фаз
        for i in range(calculator.N):
            angle = 2 * np.pi * i / calculator.N
            x = [0, 1.2 * np.cos(angle)]
            y = [0, 1.2 * np.sin(angle)]
            ax.plot(x, y, 'gray', linestyle=':', alpha=0.3)
            ax.text(1.3 * np.cos(angle), 1.3 * np.sin(angle),
                    f'{i * 360 / calculator.N:.0f}°', fontsize=8, ha='center', va='center')

        ax.set_title(f'Фазовое созвездие {calculator.N}-PSK', fontsize=12)
        ax.set_xlabel('I (синфазная)')
        ax.set_ylabel('Q (квадратурная)')
        ax.grid(True, alpha=0.3)
        ax.set_xlim([-1.5, 1.5])
        ax.set_ylim([-1.5, 1.5])
        ax.set_aspect('equal')

        canvas.fig.tight_layout()
        canvas.draw()


class CorrelationPlotter:
    """Класс для построения графиков автокорреляции"""

    @staticmethod
    def plot(canvas, calculator):
        """Построение автокорреляции"""
        canvas.clear()

        lags, correlation = calculator.calculate_correlation()

        ax = canvas.fig.add_subplot(111)

        ax.stem(lags, correlation, basefmt=" ")
        ax.set_title('Автокорреляция кода Френка', fontsize=12)
        ax.set_xlabel('Сдвиг (символы)')
        ax.set_ylabel('Нормированная автокорреляция')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.1])

        # Отмечаем боковые лепестки
        main_lobe_idx = len(lags) // 2
        side_lobes = np.concatenate([correlation[:main_lobe_idx],
                                     correlation[main_lobe_idx + 1:]])
        max_side = np.max(side_lobes)
        ax.axhline(y=max_side, color='r', linestyle='--', alpha=0.5,
                   label=f'Макс. бок. лепесток: {max_side:.3f}')

        ax.legend()

        canvas.fig.tight_layout()
        canvas.draw()


class GPUAmbiguityCalculator:
    """Расчет функции неопределенности на GPU через PyTorch (векторизованная версия)"""

    def __init__(self):
        self.device = self._get_best_device()
        print(f"⚡ GPU Accelerator инициализирован")
        print(f"   Устройство: {self.device}")
        if self.device.type == 'cuda':
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   Память: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} ГБ")
        elif self.device.type == 'cpu':
            print(f"   ⚠️ GPU не найден, будет использован CPU режим")

    def _get_best_device(self):
        """Определение лучшего доступного устройства"""
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')

    def _generate_frank_code(self, N):
        """Генерация кода Френка на устройстве"""
        L = N * N
        indices = torch.arange(L, device=self.device)
        m = indices // N
        n = indices % N
        phi = 2 * np.pi * m * n / N
        s = torch.exp(1j * phi)
        return s / torch.sqrt(torch.tensor(L, dtype=torch.float32, device=self.device))

    def calculate(self, N, num_fd=128, progress_callback=None):
        """
        Векторизованный расчет функции неопределенности на GPU
        До 50x быстрее CPU версии для больших N
        """
        start_time = time.time()

        if progress_callback:
            progress_callback(0, "Генерация кода Френка на GPU...")

        # Генерация кода на GPU
        s = self._generate_frank_code(N)
        L = len(s)
        max_delay = L - 1

        # Создаем оси
        delays = torch.arange(-max_delay, max_delay + 1, device=self.device)
        fds = torch.linspace(-0.5, 0.5, num_fd, device=self.device)

        if progress_callback:
            progress_callback(20, "Подготовка матриц...")

        # Подготовка матрицы задержек
        num_delays = len(delays)
        ambiguity = torch.zeros((num_delays, num_fd), dtype=torch.float32, device=self.device)

        # Предвычисляем все возможные сдвиги сигнала
        # Создаем матрицу [L, L] где каждая строка - сдвинутая версия сигнала
        signal_matrix = torch.zeros((L, L), dtype=torch.complex128, device=self.device)
        for i in range(L):
            signal_matrix[i, :L-i] = s[i:]

        if progress_callback:
            progress_callback(40, "Вычисление корреляций...")

        # Для каждой задержки вычисляем корреляцию
        batch_size = 100  # Обрабатываем по 100 задержек за раз
        for batch_start in range(0, num_delays, batch_size):
            batch_end = min(batch_start + batch_size, num_delays)
            batch_delays = delays[batch_start:batch_end]

            # Создаем тензор для результатов батча
            batch_results = torch.zeros((batch_end - batch_start, num_fd),
                                       dtype=torch.complex128, device=self.device)

            for i, tau in enumerate(batch_delays):
                tau_int = int(tau.item())
                if abs(tau_int) >= L:
                    continue

                range_len = L - abs(tau_int)

                if tau_int >= 0:
                    s1 = s[tau_int:tau_int + range_len]
                    s2 = s[:range_len]
                else:
                    s1 = s[:range_len]
                    s2 = s[-tau_int:-tau_int + range_len]

                # Корреляция для одной задержки со всеми частотами
                k = torch.arange(range_len, device=self.device)
                # Векторизованное вычисление для всех частот сразу
                exp_matrix = torch.exp(1j * 2 * np.pi * torch.outer(k, fds))
                correlation = torch.sum(
                    (s1.unsqueeze(1) * torch.conj(s2).unsqueeze(1)) * exp_matrix,
                    dim=0
                )
                batch_results[i] = correlation

            ambiguity[batch_start:batch_end] = torch.abs(batch_results) ** 2

            if progress_callback:
                progress = int(40 + 50 * batch_end / num_delays)
                progress_callback(progress, f"Обработано {batch_end}/{num_delays} задержек")

        if progress_callback:
            progress_callback(95, "Нормализация...")

        # Нормализация
        ambiguity = ambiguity / torch.max(ambiguity)

        # Конвертируем обратно в numpy
        ambiguity_np = ambiguity.cpu().numpy()
        delays_np = delays.cpu().numpy()
        fds_np = fds.cpu().numpy()

        elapsed_time = time.time() - start_time

        if progress_callback:
            progress_callback(100, f"Готово! Время расчета: {elapsed_time:.1f} с")

        return ambiguity_np, delays_np, fds_np


class CPUAmbiguityCalculator:
    """Оптимизированная CPU версия расчета функции неопределенности"""

    @staticmethod
    def _generate_frank_code(N):
        """Генерация кода Френка"""
        L = N * N
        s = np.zeros(L, dtype=complex)
        for k in range(L):
            m = k // N
            n = k % N
            phi = 2 * np.pi * m * n / N
            s[k] = np.exp(1j * phi)
        return s / np.sqrt(L)

    @staticmethod
    def calculate(N, num_fd=128, progress_callback=None):
        """
        Расчет функции неопределенности на CPU (синхронизировано с GPU версией)
        """
        start_time = time.time()

        if progress_callback:
            progress_callback(0, "Генерация кода Френка...")

        s = CPUAmbiguityCalculator._generate_frank_code(N)
        L = len(s)
        max_delay = L - 1

        delays = np.arange(-max_delay, max_delay + 1)
        fds = np.linspace(-0.5, 0.5, num_fd)
        ambiguity = np.zeros((len(delays), num_fd), dtype=float)

        total_steps = len(delays)

        for i, tau in enumerate(delays):
            if progress_callback and i % max(1, total_steps // 10) == 0:
                progress = int(90 * i / total_steps)
                progress_callback(progress, f"Расчет задержки {i + 1}/{total_steps}")

            if abs(tau) >= L:
                continue

            range_len = L - abs(tau)

            if tau >= 0:
                for j, fd in enumerate(fds):
                    sum_val = 0.0j
                    for k in range(range_len):
                        sum_val += s[k + tau] * np.conj(s[k]) * np.exp(1j * 2 * np.pi * fd * k)
                    ambiguity[i, j] = np.abs(sum_val) ** 2
            else:
                for j, fd in enumerate(fds):
                    sum_val = 0.0j
                    for k in range(range_len):
                        sum_val += s[k] * np.conj(s[k - tau]) * np.exp(1j * 2 * np.pi * fd * k)
                    ambiguity[i, j] = np.abs(sum_val) ** 2

        if progress_callback:
            progress_callback(95, "Нормализация...")

        ambiguity = ambiguity / np.max(ambiguity)

        elapsed_time = time.time() - start_time

        if progress_callback:
            progress_callback(100, f"Готово! Время: {elapsed_time:.1f} с")

        stats = {
            'time': elapsed_time,
            'device': 'CPU'
        }

        return ambiguity, delays, fds, stats


class AmbiguityPlotter:
    """Класс для построения функции неопределенности с интеллектуальной децимацией"""

    @staticmethod
    def plot(canvas, ambiguity, delays, fds, stats=None):
        """
        Построение графиков функции неопределенности с интеллектуальной децимацией
        """
        canvas.clear()

        len_delays = len(delays)
        len_fds = len(fds)

        # Определяем пороги для разных уровней децимации
        if len_delays * len_fds > 2_000_000:  # > 2M точек
            # Агрессивная децимация
            step_delays = max(1, len_delays // 200)
            step_fds = max(1, len_fds // 200)
            title_suffix = f" (децимация {step_delays}x{step_fds})"
        elif len_delays * len_fds > 500_000:  # > 500k точек
            # Умеренная децимация
            step_delays = max(1, len_delays // 300)
            step_fds = max(1, len_fds // 300)
            title_suffix = f" (децимация {step_delays}x{step_fds})"
        else:
            # Без децимации
            step_delays = 1
            step_fds = 1
            title_suffix = ""

        # Применяем децимацию
        delays_plot = delays[::step_delays]
        fds_plot = fds[::step_fds]
        ambiguity_plot = ambiguity[::step_delays, ::step_fds]

        # Создаем два подграфика
        ax1 = canvas.fig.add_subplot(1, 2, 1, projection='3d')
        ax2 = canvas.fig.add_subplot(1, 2, 2)

        # 1. 3D график с дополнительной децимацией для поверхности
        X, Y = np.meshgrid(delays_plot, fds_plot)

        # Для 3D поверхности используем еще более сильную децимацию
        step_3d = max(1, len(delays_plot) // 40)  # максимум 40 точек по оси
        X_3d = X[::step_3d, ::step_3d]
        Y_3d = Y[::step_3d, ::step_3d]
        amb_3d = ambiguity_plot.T[::step_3d, ::step_3d]

        surf = ax1.plot_surface(X_3d, Y_3d, amb_3d,
                                cmap='viridis', edgecolor='none', alpha=0.9,
                                antialiased=True, linewidth=0, rstride=1, cstride=1)

        ax1.set_xlabel('τ (задержка, чипы)', fontsize=9, labelpad=8)
        ax1.set_ylabel('ν (норм. частота)', fontsize=9, labelpad=8)
        ax1.set_zlabel('|χ(τ,ν)|²', fontsize=9, labelpad=8)
        ax1.set_title(f'3D график{title_suffix}', fontsize=11)
        ax1.view_init(30, -60)
        canvas.fig.colorbar(surf, ax=ax1, shrink=0.5, pad=0.1)

        # 2. Вид сверху - используем pcolormesh для лучшей производительности
        # Для очень больших данных используем imshow
        if len_delays * len_fds > 10_000_000:
            # Используем imshow для скорости
            im = ax2.imshow(ambiguity_plot.T, aspect='auto',
                            extent=[delays_plot[0], delays_plot[-1],
                                    fds_plot[0], fds_plot[-1]],
                            cmap='viridis', origin='lower', interpolation='bilinear')
            ax2.set_xlabel('τ (задержка, чипы)')
            ax2.set_ylabel('ν (норм. частота)')
            ax2.set_title(f'Вид сверху (растр){title_suffix}')
            canvas.fig.colorbar(im, ax=ax2, label='|χ(τ,ν)|²')
        else:
            # Используем pcolormesh для более точного отображения
            X_plot, Y_plot = np.meshgrid(delays_plot, fds_plot)
            mesh = ax2.pcolormesh(X_plot, Y_plot, ambiguity_plot.T,
                                  cmap='viridis', shading='gouraud')
            ax2.contour(X_plot, Y_plot, ambiguity_plot.T,
                        levels=10, colors='black', linewidths=0.5, alpha=0.3)
            ax2.set_xlabel('τ (задержка, чипы)')
            ax2.set_ylabel('ν (норм. частота)')
            ax2.set_title(f'Вид сверху (контуры){title_suffix}')
            canvas.fig.colorbar(mesh, ax=ax2, label='|χ(τ,ν)|²')

        # Добавляем информацию
        info_text = f'Размер: {len_delays}x{len_fds}'
        if stats:
            if 'device' in stats:
                info_text += f' | {stats["device"]}'
            if 'time' in stats:
                info_text += f' | {stats["time"]:.1f} с'

        canvas.fig.text(0.5, 0.01, info_text, ha='center', fontsize=8,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        canvas.fig.tight_layout()
        canvas.fig.subplots_adjust(bottom=0.15)
        canvas.draw()


class ACFPlotter:
    """Класс для построения АКФ по задержке и частоте Доплера"""

    @staticmethod
    def generate_frank_code(N):
        """Генерация кода Френка (комплексная огибающая)"""
        L = N * N
        s = np.zeros(L, dtype=complex)
        for k in range(L):
            m = k // N
            n = k % N
            phi = 2 * np.pi * m * n / N
            s[k] = np.exp(1j * phi)
        return s / np.sqrt(L)  # Нормализация на единичную энергию

    @staticmethod
    def compute_acf_delay(s):
        """Вычисление АКФ по задержке (сечение при fd=0) для всех символов"""
        L = len(s)
        delays = np.arange(-L + 1, L)  # Все возможные задержки от -(L-1) до (L-1)
        acf_delay = np.zeros(len(delays), dtype=float)

        for i, tau in enumerate(delays):
            if tau >= 0:
                sum_val = 0.0j
                for k in range(L - tau):
                    sum_val += s[k + tau] * np.conj(s[k])
                acf_delay[i] = np.abs(sum_val) ** 2
            else:
                sum_val = 0.0j
                for k in range(L + tau):
                    sum_val += s[k] * np.conj(s[k - tau])
                acf_delay[i] = np.abs(sum_val) ** 2

        # Нормализация
        acf_delay = acf_delay / np.max(acf_delay)
        return delays, acf_delay

    @staticmethod
    def compute_acf_doppler(s, num_fd=256):
        """Вычисление АКФ по частоте Доплера (сечение при tau=0)"""
        L = len(s)
        fds = np.linspace(-0.5, 0.5, num_fd)
        acf_doppler = np.zeros(len(fds), dtype=float)

        for j, fd in enumerate(fds):
            sum_val = 0.0j
            for k in range(L):
                sum_val += s[k] * np.conj(s[k]) * np.exp(1j * 2 * np.pi * fd * k)
            acf_doppler[j] = np.abs(sum_val) ** 2

        # Нормализация
        acf_doppler = acf_doppler / np.max(acf_doppler)
        return fds, acf_doppler

    @staticmethod
    def plot(canvas, N, num_fd=256):
        """Построение графиков АКФ по задержке и частоте с единой цветовой схемой"""
        canvas.clear()

        # Генерация кода
        s = ACFPlotter.generate_frank_code(N)

        # Вычисление АКФ
        delays, acf_delay = ACFPlotter.compute_acf_delay(s)
        fds, acf_doppler = ACFPlotter.compute_acf_doppler(s, num_fd)

        # Создаем два подграфика
        ax1 = canvas.fig.add_subplot(1, 2, 1)
        ax2 = canvas.fig.add_subplot(1, 2, 2)

        # 1. АКФ по задержке - используем тонкие линии и маркеры
        # Рисуем тонкую линию, соединяющую точки
        ax1.plot(delays, acf_delay, 'C0-', linewidth=1.0, alpha=0.7, label='АКФ')
        # Добавляем маркеры в виде точек
        ax1.plot(delays, acf_delay, 'C0o', markersize=3, alpha=0.8)

        ax1.set_xlabel('Задержка τ (чипы)')
        ax1.set_ylabel('|χ(τ,0)|²')
        ax1.set_title(f'АКФ по задержке (сечение при fd=0)\nN={N}, длина кода = {N * N}')
        ax1.grid(True, alpha=0.3, linestyle='--', color='gray')
        ax1.set_ylim([0, 1.1])

        # Добавляем цветную шкалу
        norm = plt.Normalize(0, 1)
        sm = plt.cm.ScalarMappable(cmap='viridis', norm=norm)
        sm.set_array([])
        cbar = canvas.fig.colorbar(sm, ax=ax1, shrink=0.5, pad=0.1)
        cbar.set_label('|χ(τ,0)|²')

        # Отмечаем уровень боковых лепестков
        main_idx = np.argmax(acf_delay)
        exclude_range = 2
        mask = np.ones_like(acf_delay, dtype=bool)
        mask[max(0, main_idx - exclude_range):min(len(acf_delay), main_idx + exclude_range + 1)] = False
        side_lobes = acf_delay[mask]

        if len(side_lobes) > 0:
            max_side = np.max(side_lobes)
            max_side_db = 20 * np.log10(max_side) if max_side > 0 else -100
            ax1.axhline(y=max_side, color='red', linestyle='--', alpha=0.7, linewidth=1.5,
                        label=f'Бок. лепестки: {max_side:.4f} ({max_side_db:.1f} дБ)')
        else:
            max_side = 0
            max_side_db = -100
            ax1.axhline(y=0, color='red', linestyle='--', alpha=0.7, linewidth=1.5,
                        label='Бок. лепестки: 0.0')

        ax1.legend(fontsize=8)

        # Добавляем вертикальные линии для границ кода
        ax1.axvline(x=-N * N + 1, color='gray', linestyle=':', alpha=0.7, linewidth=1.0)
        ax1.axvline(x=N * N - 1, color='gray', linestyle=':', alpha=0.7, linewidth=1.0)

        # 2. АКФ по частоте Доплера (тоже делаем линии тоньше)
        ax2.plot(fds, acf_doppler, color='C3', linewidth=1.5)
        ax2.fill_between(fds, 0, acf_doppler, alpha=0.2, color='C3')
        ax2.set_xlabel('Норм. доплеровская частота ν')
        ax2.set_ylabel('|χ(0,ν)|²')
        ax2.set_title(f'АКФ по частоте Доплера (сечение при τ=0)\nN={N}, длина кода = {N * N}')
        ax2.grid(True, alpha=0.3, linestyle='--', color='gray')
        ax2.set_ylim([0, 1.1])

        # Добавляем цветную шкалу
        sm2 = plt.cm.ScalarMappable(cmap='plasma', norm=norm)
        sm2.set_array([])
        cbar2 = canvas.fig.colorbar(sm2, ax=ax2, shrink=0.5, pad=0.1)
        cbar2.set_label('|χ(0,ν)|²')

        # Отмечаем ширину главного лепестка по уровню 0.5
        half_max = 0.5
        indices = np.where(acf_doppler >= half_max)[0]
        if len(indices) > 1:
            width = fds[indices[-1]] - fds[indices[0]]
            ax2.axhline(y=half_max, color='green', linestyle='--', alpha=0.7, linewidth=1.5,
                        label=f'Ширина по уровню 0.5: {width:.4f}')
            ax2.axvline(x=fds[indices[0]], color='green', linestyle=':', alpha=0.5, linewidth=1.0)
            ax2.axvline(x=fds[indices[-1]], color='green', linestyle=':', alpha=0.5, linewidth=1.0)
        ax2.legend(fontsize=8)

        # Добавляем общую информацию
        stats_text = f'Пик АКФ: 1.0 | Диапазон задержек: [{-N * N + 1}, {N * N - 1}] | Макс. бок. лепесток: {max_side:.4f} ({max_side_db:.1f} дБ)'
        canvas.fig.text(0.5, 0.01, stats_text, ha='center', fontsize=9,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        canvas.fig.tight_layout()
        canvas.fig.subplots_adjust(bottom=0.15)
        canvas.draw()