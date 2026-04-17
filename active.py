import numpy as np
from PySide6.QtCore import QObject, Slot, QTimer, Signal, QThread
from PySide6.QtWidgets import QTableWidgetItem, QMessageBox
from PySide6.QtCore import Qt

from raschet import FrankCodeCalculator
from graphics import (SignalPlotter, ConstellationPlotter,
                      CorrelationPlotter, AmbiguityPlotter, ACFPlotter)


class AmbiguityWorker(QObject):
    """Рабочий поток для расчета функции неопределенности"""

    progress = Signal(str)  # статус
    finished = Signal(object, object, object, object)  # (ambiguity, delays, fds, stats)
    error = Signal(str)

    def __init__(self, N, num_fd, use_gpu=True):
        super().__init__()
        self.N = N
        self.num_fd = num_fd
        self.use_gpu = use_gpu

    def run(self):
        """Запуск расчета в отдельном потоке"""
        try:
            from graphics import GPUAmbiguityCalculator, CPUAmbiguityCalculator

            self.progress.emit("Подготовка к расчету...")

            # Выполняем расчет
            if self.use_gpu:
                try:
                    self.progress.emit("Инициализация GPU...")
                    gpu_calc = GPUAmbiguityCalculator()

                    # Проверяем, действительно ли GPU используется
                    if gpu_calc.device.type != 'cpu':
                        self.progress.emit("Расчет на GPU...")

                        # Создаем функцию обратного вызова для прогресса
                        def gpu_progress(percent, msg):
                            self.progress.emit(msg)

                        ambiguity, delays, fds = gpu_calc.calculate(
                            self.N,
                            num_fd=self.num_fd,  # Убедитесь, что это передается
                            progress_callback=gpu_progress
                        )

                        stats = {'device': f'GPU ({gpu_calc.device.type})'}

                    else:
                        self.progress.emit("GPU недоступен, переключаюсь на CPU")
                        self.use_gpu = False

                except Exception as e:
                    self.progress.emit(f"GPU ошибка: {str(e)}, переключаюсь на CPU")
                    self.use_gpu = False

            if not self.use_gpu:
                self.progress.emit("Расчет на CPU...")

                # Функция обратного вызова для CPU
                def cpu_progress(percent, msg):
                    self.progress.emit(msg)

                ambiguity, delays, fds, stats = CPUAmbiguityCalculator.calculate(
                    self.N,
                    num_fd=self.num_fd,
                    progress_callback=cpu_progress
                )
                stats['device'] = 'CPU'

            # Вычисляем статистику (макс. боковой лепесток)
            zero_tau_idx = np.argmin(np.abs(delays))
            mask = np.ones_like(ambiguity, dtype=bool)
            # Исключаем главный пик и ближайшие точки
            mask[zero_tau_idx - 2:zero_tau_idx + 3, :5] = False
            max_side = np.max(ambiguity[mask])
            max_side_db = 20 * np.log10(max_side) if max_side > 0 else -100

            stats.update({
                'max_side': max_side,
                'max_side_db': max_side_db
            })

            self.progress.emit("Расчет завершен!")
            self.finished.emit(ambiguity, delays, fds, stats)

        except Exception as e:
            self.error.emit(f"Ошибка при расчете: {str(e)}")


class FrankCodeController(QObject):
    """Контроллер для управления логикой приложения"""

    def __init__(self, ui, calculator):
        super().__init__()
        self.ui = ui
        self.calculator = calculator
        self.widgets = ui.get_widgets()
        self.signal = None
        self.ambiguity_thread = None
        self.ambiguity_worker = None

        # Плоттеры
        self.signal_plotter = SignalPlotter()
        self.constellation_plotter = ConstellationPlotter()
        self.correlation_plotter = CorrelationPlotter()
        self.ambiguity_plotter = AmbiguityPlotter()
        self.acf_plotter = ACFPlotter()

        # Таймер для автообновления
        self.update_timer = QTimer()
        self.update_timer.setInterval(300)
        self.update_timer.setSingleShot(True)
        self.update_timer.timeout.connect(self.auto_update_signal)

        self.setup_initial_values()
        self.setup_connections()
        self.update_all_displays()

        # Генерируем сигнал при запуске
        QTimer.singleShot(100, self.generate_signal)

    def setup_initial_values(self):
        """Установка начальных значений"""
        # Частота 50 МГц
        self.calculator.set_frequency(50e6)

        # Обновляем значения в spinbox'ах
        self.widgets['n_spin'].setValue(self.calculator.N)
        self.widgets['freq_spin'].setValue(self.calculator.fc / 1e6)
        self.widgets['periods_spin'].setValue(self.calculator.periods_per_symbol)

        # Начальный символ = N + 1
        initial_start = min(self.calculator.N + 1, self.calculator.M - 1)
        self.widgets['start_symbol_spin'].setValue(initial_start)

        # Количество символов = 5
        self.widgets['num_symbols_spin'].setValue(5)

    def setup_connections(self):
        """Настройка всех соединений"""
        # Изменение параметров
        self.widgets['n_spin'].valueChanged.connect(self.on_n_changed)
        self.widgets['freq_spin'].valueChanged.connect(self.on_parameter_changed)
        self.widgets['periods_spin'].valueChanged.connect(self.on_parameter_changed)

        # Изменение параметров просмотра сигнала
        self.widgets['start_symbol_spin'].valueChanged.connect(self.on_view_parameter_changed)
        self.widgets['num_symbols_spin'].valueChanged.connect(self.on_view_parameter_changed)

        # Переключение вкладок
        self.widgets['tab_widget'].currentChanged.connect(self.on_tab_changed)

        # Параметры автокорреляции
        if 'correlation_fd_spin' in self.widgets:
            self.widgets['correlation_fd_spin'].valueChanged.connect(self.on_correlation_param_changed)

        # Параметры функции неопределенности
        if 'ambiguity_calc_btn' in self.widgets:
            self.widgets['ambiguity_calc_btn'].clicked.connect(self.on_calculate_ambiguity)

    @Slot()
    def on_n_changed(self, value):
        """Обработка изменения N"""
        self.calculator.set_N(value)

        freq_mhz = self.widgets['freq_spin'].value()
        periods = self.widgets['periods_spin'].value()
        self.calculator.set_frequency(freq_mhz * 1e6)
        self.calculator.set_periods(periods)

        # Обновляем начальный символ = N + 1
        new_start = min(value + 1, self.calculator.M - 1)
        self.widgets['start_symbol_spin'].blockSignals(True)
        self.widgets['start_symbol_spin'].setValue(new_start)
        self.widgets['start_symbol_spin'].blockSignals(False)

        self.update_all_displays()
        self.update_timer.start()

        # Обновляем графики в зависимости от текущей вкладки
        current_index = self.widgets['tab_widget'].currentIndex()
        if current_index == 2:  # Автокорреляция
            self.update_acf()

    @Slot()
    def on_parameter_changed(self):
        """Обработка изменения частоты или периодов"""
        self.widgets['n_spin'].blockSignals(True)

        N = self.widgets['n_spin'].value()
        freq_mhz = self.widgets['freq_spin'].value()
        periods = self.widgets['periods_spin'].value()

        self.calculator.set_N(N)
        self.calculator.set_frequency(freq_mhz * 1e6)
        self.calculator.set_periods(periods)

        self.widgets['n_spin'].blockSignals(False)

        self.update_all_displays()
        self.update_timer.start()

        # Обновляем графики в зависимости от текущей вкладки
        current_index = self.widgets['tab_widget'].currentIndex()
        if current_index == 2:  # Автокорреляция
            self.update_acf()

    @Slot()
    def on_view_parameter_changed(self):
        """Обработка изменения параметров просмотра сигнала"""
        if self.widgets['tab_widget'].currentIndex() == 0 and self.signal is not None:
            self.update_signal_plot()

    @Slot()
    def on_correlation_param_changed(self):
        """Обработка изменения параметров автокорреляции"""
        if self.widgets['tab_widget'].currentIndex() == 2:
            self.update_acf()

    @Slot()
    def on_calculate_ambiguity(self):
        """Обработка нажатия кнопки расчета функции неопределенности"""
        self.update_ambiguity()

    @Slot()
    def auto_update_signal(self):
        """Автоматическое обновление сигнала"""
        self.generate_signal()

    def generate_signal(self):
        """Генерация сигнала"""
        self.signal = self.calculator.generate_signal()

        duration_us = self.calculator.T_sequence * 1e6
        self.widgets['signal_info'].setText(
            f"Сигнал сгенерирован:\n"
            f"• Длина: {len(self.signal)} отсчетов\n"
            f"• Длительность: {duration_us:.3f} мкс\n"
            f"• Всего символов: {self.calculator.M}"
        )

        current_index = self.widgets['tab_widget'].currentIndex()
        if current_index == 0:
            self.update_signal_plot()
        elif current_index == 1:
            self.update_constellation()

    def update_signal_plot(self):
        """Обновление графика сигнала"""
        if self.signal is None:
            return

        start = self.widgets['start_symbol_spin'].value()
        num = self.widgets['num_symbols_spin'].value()

        # Проверяем и корректируем диапазон
        max_start = self.calculator.M - 1
        if start > max_start:
            start = max_start
            self.widgets['start_symbol_spin'].setValue(start)

        if start + num > self.calculator.M:
            num = self.calculator.M - start
            self.widgets['num_symbols_spin'].setValue(num)

        success = self.signal_plotter.plot_signal_segment(
            self.widgets['signal_canvas'], self.calculator, self.signal, start, num
        )

        if success:
            end_symbol = min(start + num - 1, self.calculator.M - 1)
            self.widgets['signal_info'].setText(
                f"Показаны символы {start} - {end_symbol}\n"
                f"Фазы: {self.calculator.phases_deg[start]:.1f}° - "
                f"{self.calculator.phases_deg[end_symbol]:.1f}°\n"
                f"Длительность символа: {self.calculator.T_symbol * 1e9:.2f} нс"
            )

    @Slot()
    def on_tab_changed(self, index):
        """Обработка смены вкладки"""
        if index == 0:
            self.update_signal_plot()
        elif index == 1:
            self.update_constellation()
        elif index == 2:  # Автокорреляция
            self.update_acf()
        elif index == 3:  # Функция неопределенности
            # Не запускаем автоматически, только показываем сообщение
            self.widgets['ambiguity_info'].setText(
                "Нажмите кнопку 'Рассчитать функцию неопределенности' для построения графика"
            )
        elif index == 4:  # Таблица фаз
            self.update_phase_table()

    def update_constellation(self):
        """Обновление фазового созвездия"""
        if self.signal is not None:
            self.constellation_plotter.plot(
                self.widgets['constellation_canvas'], self.calculator, self.signal
            )
        else:
            self.generate_signal()

    def update_acf(self):
        """Обновление графиков АКФ по задержке и частоте"""
        N = self.calculator.N
        num_fd = self.widgets['correlation_fd_spin'].value() if 'correlation_fd_spin' in self.widgets else 256

        # Обновляем информацию
        self.widgets['correlation_info'].setText(
            f"Расчет АКФ для N={N}..."
        )

        # Выполняем расчет и построение
        self.acf_plotter.plot(
            self.widgets['correlation_canvas'], N, num_fd
        )

    def update_ambiguity(self):
        """Обновление функции неопределенности с поддержкой GPU"""

        # Безопасно останавливаем предыдущий поток
        if hasattr(self, 'ambiguity_thread') and self.ambiguity_thread is not None:
            try:
                if self.ambiguity_thread.isRunning():
                    self.ambiguity_thread.quit()
                    if not self.ambiguity_thread.wait(2000):  # Ждем 2 секунды
                        self.ambiguity_thread.terminate()
                        self.ambiguity_thread.wait()
            except RuntimeError:
                # Поток уже удален, игнорируем
                pass
            finally:
                self.ambiguity_thread = None
                self.ambiguity_worker = None

        # Показываем статус
        self.widgets['ambiguity_progress'].setText("Подготовка к расчету...")
        self.widgets['ambiguity_stats'].setText("")
        self.widgets['ambiguity_canvas'].clear()

        # Получаем параметры
        N = self.calculator.N
        num_fd = self.widgets['ambiguity_fd_spin'].value()

        # Определяем, использовать ли GPU
        use_gpu = False
        if 'ambiguity_gpu_switch' in self.widgets:
            use_gpu = self.widgets['ambiguity_gpu_switch'].is_gpu_enabled()

        # Создаем новый поток
        self.ambiguity_thread = QThread()
        self.ambiguity_worker = AmbiguityWorker(N, num_fd, use_gpu)
        self.ambiguity_worker.moveToThread(self.ambiguity_thread)

        # Соединения с проверкой на существование объектов
        self.ambiguity_thread.started.connect(self.ambiguity_worker.run)
        self.ambiguity_worker.progress.connect(self.on_ambiguity_progress)
        self.ambiguity_worker.finished.connect(self.on_ambiguity_finished)
        self.ambiguity_worker.error.connect(self.on_ambiguity_error)
        self.ambiguity_worker.finished.connect(self.ambiguity_thread.quit)
        self.ambiguity_worker.finished.connect(self.ambiguity_worker.deleteLater)
        self.ambiguity_thread.finished.connect(self.ambiguity_thread.deleteLater)

        # Запускаем
        self.ambiguity_thread.start()

    @Slot(str)
    def on_ambiguity_progress(self, status):
        """Обновление прогресса расчета"""
        self.widgets['ambiguity_progress'].setText(status)

    @Slot(object, object, object, object)
    def on_ambiguity_finished(self, ambiguity, tau_axis, freq_axis, stats):
        """Завершение расчета функции неопределенности"""
        # Строим график
        self.ambiguity_plotter.plot(
            self.widgets['ambiguity_canvas'],
            ambiguity, tau_axis, freq_axis,
            stats
        )

        # Обновляем статистику
        device_info = f"Устройство: {stats.get('device', 'CPU')}"
        self.widgets['ambiguity_stats'].setText(
            f"Макс. боковой лепесток: {stats['max_side']:.4f} "
            f"({stats['max_side_db']:.1f} дБ)\n"
            f"{device_info}"
        )

        self.widgets['ambiguity_progress'].setText("Расчет завершен!")

    @Slot(str)
    def on_ambiguity_error(self, error_msg):
        """Обработка ошибки расчета"""
        self.widgets['ambiguity_progress'].setText(f"Ошибка: {error_msg}")
        QMessageBox.warning(self.ui, "Ошибка расчета",
                            f"Не удалось рассчитать функцию неопределенности:\n{error_msg}")

    def update_phase_table(self):
        """Обновление таблицы фаз"""
        calculator = self.calculator

        if calculator.N > 50:
            return

        table = self.widgets['phase_table']
        table.setRowCount(calculator.N)
        table.setColumnCount(calculator.N)

        headers = [f"k={k}" for k in range(calculator.N)]
        table.setHorizontalHeaderLabels(headers)

        for i in range(calculator.N):
            table.setVerticalHeaderItem(i, QTableWidgetItem(f"i={i}"))

        for i in range(calculator.N):
            for k in range(calculator.N):
                idx = i * calculator.N + k
                phase = calculator.phases_deg[idx]
                item = QTableWidgetItem(f"{phase:.1f}°")
                item.setTextAlignment(Qt.AlignCenter)
                table.setItem(i, k, item)

        table.resizeColumnsToContents()

        for i in range(calculator.N):
            table.setRowHeight(i, 25)

    def update_all_displays(self):
        """Обновление всех отображений"""
        params = self.calculator.get_parameters_dict()
        for key, label in self.widgets['params_labels'].items():
            if key in params:
                value = params[key]
                if isinstance(value, float):
                    if key.startswith('T_') and 'ns' in key:
                        label.setText(f"{value:.2f}")
                    elif key.startswith('T_') and 'us' in key:
                        label.setText(f"{value:.3f}")
                    elif key == 'R_min':
                        label.setText(f"{value:.1f}")
                    elif key == 'fs_MHz':
                        label.setText(f"{value:.1f}")
                    else:
                        label.setText(f"{value:.4f}")
                else:
                    label.setText(f"{value}")

        self.widgets['start_symbol_spin'].setRange(0, self.calculator.M - 1)

        current_index = self.widgets['tab_widget'].currentIndex()
        if current_index == 4:  # Таблица фаз
            self.update_phase_table()