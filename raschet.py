import numpy as np


class FrankCodeCalculator:
    """
    Класс для всех расчетов кода Френка и обработки сигналов
    """

    def __init__(self):
        self.N = 4
        self.fc = 1e9  # 1 ГГц
        self.periods_per_symbol = 2
        self.update_parameters()

    def update_parameters(self):
        """Обновление всех параметров"""
        self.M = self.N * self.N
        self.T_period = 1 / self.fc
        self.T_symbol = self.periods_per_symbol * self.T_period
        self.T_sequence = self.M * self.T_symbol

        # Частота дискретизации (для хорошего отображения)
        self.fs = self.fc * 20

        # Генерация кода Френка
        self.phases_deg, self.phases_rad = self.generate_frank_code()

        # Параметры отсчетов
        self.samples_per_symbol = int(self.fs * self.T_symbol)
        self.total_samples = self.M * self.samples_per_symbol
        self.t = np.arange(self.total_samples) / self.fs

        # Минимальная дистанция обнаружения
        self.R_min = (self.T_sequence * 3e8) / 2

    def generate_frank_code(self):
        """Генерация кода Френка"""
        phases_deg = []
        phases_rad = []

        for i in range(self.N):
            for k in range(self.N):
                phase_rad = (2 * np.pi / self.N) * i * k
                phase_deg = np.rad2deg(phase_rad) % 360
                phases_rad.append(phase_rad)
                phases_deg.append(phase_deg)

        return np.array(phases_deg), np.array(phases_rad)

    def generate_signal(self):
        """Генерация модулированного сигнала"""
        signal = np.zeros(self.total_samples)

        for i in range(self.M):
            start = i * self.samples_per_symbol
            end = (i + 1) * self.samples_per_symbol
            phase = self.phases_rad[i]

            t_symbol = self.t[start:end] - self.t[start]
            signal[start:end] = np.cos(2 * np.pi * self.fc * t_symbol + phase)

        return signal

    def get_signal_segment(self, signal, start_symbol, num_symbols):
        """Получение сегмента сигнала для указанных символов"""
        if start_symbol < 0 or start_symbol >= self.M:
            return None, None, None

        if start_symbol + num_symbols > self.M:
            num_symbols = self.M - start_symbol

        start_sample = start_symbol * self.samples_per_symbol
        end_sample = (start_symbol + num_symbols) * self.samples_per_symbol

        segment_signal = signal[start_sample:end_sample]
        segment_time = self.t[start_sample:end_sample] * 1e9  # в наносекундах
        segment_symbols = list(range(start_symbol, start_symbol + num_symbols))
        segment_phases = [self.phases_deg[i] for i in segment_symbols]

        return segment_signal, segment_time, {
            'symbols': segment_symbols,
            'phases': segment_phases,
            'start_sample': start_sample,
            'end_sample': end_sample,
            'num_symbols': num_symbols
        }

    def get_constellation_points(self, signal):
        """Получение точек фазового созвездия"""
        # Демодуляция
        i_signal = signal * np.cos(2 * np.pi * self.fc * self.t)
        q_signal = signal * np.sin(2 * np.pi * self.fc * self.t)

        # Усреднение по символу
        i_points = []
        q_points = []

        for i in range(self.M):
            start = i * self.samples_per_symbol
            end = (i + 1) * self.samples_per_symbol
            i_points.append(np.mean(i_signal[start:end]) * 2)
            q_points.append(np.mean(q_signal[start:end]) * 2)

        return np.array(i_points), np.array(q_points)

    def calculate_correlation(self):
        """Вычисление автокорреляции сигнала"""
        # Берем комплексное представление кода
        complex_signal = np.exp(1j * self.phases_rad)

        # Автокорреляция
        correlation = np.correlate(complex_signal, complex_signal, mode='same')
        correlation = np.abs(correlation) / np.max(np.abs(correlation))

        # Сдвиги в символах
        lags = np.arange(len(correlation)) - len(correlation) // 2

        return lags, correlation

    def set_N(self, N):
        """Установка нового значения N"""
        if N != self.N and N > 0:
            self.N = N
            self.update_parameters()
            return True
        return False

    def set_frequency(self, fc):
        """Установка новой частоты"""
        if fc != self.fc and fc > 0:
            self.fc = fc
            self.update_parameters()
            return True
        return False

    def set_periods(self, periods):
        """Установка нового количества периодов"""
        if periods != self.periods_per_symbol and periods > 0:
            self.periods_per_symbol = periods
            self.update_parameters()
            return True
        return False

    def get_parameters_dict(self):
        """Получение словаря с текущими параметрами"""
        return {
            'N': self.N,
            'M': self.M,
            'fc_Hz': self.fc,
            'fc_GHz': self.fc / 1e9,
            'T_period_ns': self.T_period * 1e9,
            'periods_per_symbol': self.periods_per_symbol,
            'T_symbol_ns': self.T_symbol * 1e9,
            'T_sequence_ns': self.T_sequence * 1e9,
            'T_sequence_us': self.T_sequence * 1e6,
            'R_min': self.R_min,
            'fs_MHz': self.fs / 1e6,
            'samples_per_symbol': self.samples_per_symbol,
            'total_samples': self.total_samples
        }