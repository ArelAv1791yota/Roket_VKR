from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSpinBox,
    QDoubleSpinBox, QPushButton, QGroupBox, QGridLayout,
    QTabWidget, QTableWidget, QTableWidgetItem, QMainWindow,
    QHeaderView, QSlider, QCheckBox
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QPalette, QColor

from graphics import MplCanvas


class GPUSwitch(QGroupBox):
    """Виджет для управления GPU с индикацией состояния"""

    def __init__(self, parent=None):
        super().__init__("GPU ускорение", parent)
        self.setup_ui()
        self.set_state(False, "off")

    def setup_ui(self):
        layout = QVBoxLayout()

        # Switch в виде кнопки
        self.switch_button = QPushButton("⚡ Использовать GPU")
        self.switch_button.setCheckable(True)
        self.switch_button.setChecked(False)
        self.switch_button.clicked.connect(self.on_switch_clicked)
        layout.addWidget(self.switch_button)

        # Индикатор состояния
        self.status_label = QLabel("GPU off")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("""
            QLabel {
                background-color: #555555;
                color: white;
                padding: 5px;
                border-radius: 3px;
                font-weight: bold;
            }
        """)
        layout.addWidget(self.status_label)

        self.setLayout(layout)

    def on_switch_clicked(self, checked):
        """Обработка переключения GPU"""
        if checked:
            self.set_state(True, "loading")
            # Пытаемся инициализировать GPU в главном потоке
            QTimer.singleShot(100, self._check_gpu_available)
        else:
            self.set_state(False, "off")

    def _check_gpu_available(self):
        """Проверка доступности GPU"""
        try:
            import torch
            if torch.cuda.is_available():
                self.set_state(True, "on")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.set_state(True, "on")
            else:
                self.set_state(True, "error")
        except:
            self.set_state(True, "error")

    def set_state(self, enabled, state):
        """Установка состояния GPU"""
        self.is_enabled = enabled
        self.current_state = state

        if state == "off":
            self.status_label.setText("⛔ GPU off")
            self.status_label.setStyleSheet("""
                QLabel {
                    background-color: #555555;
                    color: #aaaaaa;
                    padding: 5px;
                    border-radius: 3px;
                    font-weight: bold;
                }
            """)
        elif state == "loading":
            self.status_label.setText("⏳ GPU loading...")
            self.status_label.setStyleSheet("""
                QLabel {
                    background-color: #ff9900;
                    color: black;
                    padding: 5px;
                    border-radius: 3px;
                    font-weight: bold;
                }
            """)
        elif state == "on":
            self.status_label.setText("✅ GPU on")
            self.status_label.setStyleSheet("""
                QLabel {
                    background-color: #00aa00;
                    color: white;
                    padding: 5px;
                    border-radius: 3px;
                    font-weight: bold;
                }
            """)
        elif state == "error":
            self.status_label.setText("❌ GPU error")
            self.status_label.setStyleSheet("""
                QLabel {
                    background-color: #aa0000;
                    color: white;
                    padding: 5px;
                    border-radius: 3px;
                    font-weight: bold;
                }
            """)

    def is_gpu_enabled(self):
        """Проверка, включен ли GPU"""
        return self.is_enabled and self.current_state == "on"


class ParametersGroup(QGroupBox):
    """Группа для параметров системы (только UI)"""

    def __init__(self, parent=None):
        super().__init__("Параметры системы", parent)
        self.setup_ui()

    def setup_ui(self):
        layout = QGridLayout()

        # N (порядок кода)
        layout.addWidget(QLabel("Порядок кода N:"), 0, 0)
        self.n_spin = QSpinBox()
        self.n_spin.setRange(2, 32)
        self.n_spin.setObjectName("n_spin")
        layout.addWidget(self.n_spin, 0, 1)

        # Частота несущей
        layout.addWidget(QLabel("Частота несущей (МГц):"), 1, 0)
        self.freq_spin = QDoubleSpinBox()
        self.freq_spin.setRange(0.1, 10000.0)
        self.freq_spin.setDecimals(1)
        self.freq_spin.setSingleStep(10.0)
        self.freq_spin.setObjectName("freq_spin")
        layout.addWidget(self.freq_spin, 1, 1)

        # Периодов на символ
        layout.addWidget(QLabel("Периодов на символ:"), 2, 0)
        self.periods_spin = QDoubleSpinBox()
        self.periods_spin.setRange(0.5, 100.0)
        self.periods_spin.setSingleStep(0.5)
        self.periods_spin.setObjectName("periods_spin")
        layout.addWidget(self.periods_spin, 2, 1)

        self.setLayout(layout)


class ParametersDisplay(QGroupBox):
    """Отображение рассчитанных параметров (только UI)"""

    def __init__(self, parent=None):
        super().__init__("Рассчитанные параметры", parent)
        self.setup_ui()

    def setup_ui(self):
        layout = QGridLayout()

        self.labels = {}
        params = [
            ('M', 'Длина кода (M = N²):', ''),
            ('T_period_ns', 'Период несущей:', 'нс'),
            ('T_symbol_ns', 'Длительность символа:', 'нс'),
            ('T_sequence_us', 'Длительность посл-ти:', 'мкс'),
            ('R_min', 'Мин. дистанция:', 'м'),
            ('fs_MHz', 'Частота дискретизации:', 'МГц'),
            ('samples_per_symbol', 'Отсчетов на символ:', ''),
            ('total_samples', 'Всего отсчетов:', '')
        ]

        for i, (key, text, unit) in enumerate(params):
            layout.addWidget(QLabel(text), i, 0)
            self.labels[key] = QLabel("—")
            self.labels[key].setObjectName(f"label_{key}")
            layout.addWidget(self.labels[key], i, 1)
            if unit:
                layout.addWidget(QLabel(unit), i, 2)

        self.setLayout(layout)


class SignalControlPanel(QWidget):
    """Панель управления для вкладки сигнала (sidebar)"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setup_ui()
        self.setMaximumWidth(250)

    def setup_ui(self):
        layout = QVBoxLayout()

        # Группа управления просмотром
        control_group = QGroupBox("Управление просмотром")
        control_layout = QVBoxLayout()

        # Начальный символ
        control_layout.addWidget(QLabel("Начальный символ:"))
        self.start_symbol_spin = QSpinBox()
        self.start_symbol_spin.setRange(0, 10000)
        self.start_symbol_spin.setObjectName("start_symbol_spin")
        control_layout.addWidget(self.start_symbol_spin)

        # Количество символов
        control_layout.addWidget(QLabel("Количество символов:"))
        self.num_symbols_spin = QSpinBox()
        self.num_symbols_spin.setRange(1, 100)
        self.num_symbols_spin.setValue(5)
        self.num_symbols_spin.setObjectName("num_symbols_spin")
        control_layout.addWidget(self.num_symbols_spin)

        control_layout.addStretch()
        control_group.setLayout(control_layout)
        layout.addWidget(control_group)

        # Информационная группа
        info_group = QGroupBox("Информация")
        info_layout = QVBoxLayout()
        self.info_label = QLabel("Выберите диапазон для просмотра")
        self.info_label.setWordWrap(True)
        info_layout.addWidget(self.info_label)
        info_group.setLayout(info_layout)
        layout.addWidget(info_group)

        layout.addStretch()
        self.setLayout(layout)

    def set_info(self, text):
        """Установка информационного текста"""
        self.info_label.setText(text)

    def update_start_symbol_range(self, max_value):
        """Обновление максимального значения для начального символа"""
        self.start_symbol_spin.setRange(0, max_value)


class SignalTab(QWidget):
    """Вкладка сигнала с разделением на sidebar и график"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setup_ui()

    def setup_ui(self):
        layout = QHBoxLayout()

        # Sidebar с управлением
        self.control_panel = SignalControlPanel()
        layout.addWidget(self.control_panel)

        # График (уменьшенный по высоте и по центру)
        graph_container = QWidget()
        graph_layout = QVBoxLayout(graph_container)

        # Добавляем растяжку сверху для центрирования
        graph_layout.addStretch(1)

        # График с уменьшенной высотой
        self.canvas = MplCanvas(self, width=10, height=3, dpi=100)
        self.canvas.setObjectName("signal_canvas")
        self.canvas.setMinimumHeight(200)
        self.canvas.setMaximumHeight(250)
        graph_layout.addWidget(self.canvas)

        # Добавляем растяжку снизу для центрирования
        graph_layout.addStretch(1)

        layout.addWidget(graph_container, 1)
        self.setLayout(layout)


class ConstellationTab(QWidget):
    """Вкладка фазового созвездия"""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout()

        self.canvas = MplCanvas(self, width=8, height=7, dpi=100)
        self.canvas.setObjectName("constellation_canvas")
        layout.addWidget(self.canvas)

        self.setLayout(layout)


class CorrelationTab(QWidget):
    """Вкладка автокорреляции (объединенная)"""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout()

        # Верхняя панель с информацией
        self.info_label = QLabel("Автокорреляционная функция (сечения функции неопределенности)")
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(self.info_label)

        # Параметры расчета
        params_layout = QHBoxLayout()
        params_layout.addWidget(QLabel("Точек по частоте:"))
        self.num_fd_spin = QSpinBox()
        self.num_fd_spin.setRange(64, 512)
        self.num_fd_spin.setValue(255)
        self.num_fd_spin.setSingleStep(32)
        params_layout.addWidget(self.num_fd_spin)
        params_layout.addStretch()
        layout.addLayout(params_layout)

        # Холст для графика
        self.canvas = MplCanvas(self, width=14, height=6, dpi=100)
        self.canvas.setObjectName("correlation_canvas")
        self.canvas.setMinimumHeight(500)
        layout.addWidget(self.canvas)

        self.setLayout(layout)

    def set_info(self, text):
        """Установка информационного текста"""
        self.info_label.setText(text)


class AmbiguityTab(QWidget):
    """Вкладка функции неопределенности с ручным запуском и GPU слайдером"""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout()

        # Верхняя панель с информацией
        self.info_label = QLabel("Функция неопределенности кода Френка")
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(self.info_label)

        # Панель управления
        control_panel = QGroupBox("Управление расчетом")
        control_layout = QHBoxLayout()

        # Параметры расчета
        control_layout.addWidget(QLabel("Точек по частоте:"))
        self.num_fd_spin = QSpinBox()
        self.num_fd_spin.setRange(32, 10001)
        self.num_fd_spin.setValue(129)
        self.num_fd_spin.setSingleStep(16)
        control_layout.addWidget(self.num_fd_spin)

        # GPU Switch
        self.gpu_switch = GPUSwitch()
        control_layout.addWidget(self.gpu_switch)

        # Кнопка расчета
        self.calculate_btn = QPushButton("🚀 Рассчитать функцию неопределенности")
        self.calculate_btn.setMinimumHeight(40)
        self.calculate_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-weight: bold;
                border-radius: 5px;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #3d8b40;
            }
        """)
        control_layout.addWidget(self.calculate_btn)

        control_panel.setLayout(control_layout)
        layout.addWidget(control_panel)

        # Прогресс бар
        self.progress_label = QLabel("")
        self.progress_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.progress_label)

        # Холст для графика
        self.canvas = MplCanvas(self, width=14, height=6, dpi=100)
        self.canvas.setObjectName("ambiguity_canvas")
        self.canvas.setMinimumHeight(500)
        layout.addWidget(self.canvas)

        # Статистика
        self.stats_label = QLabel("")
        self.stats_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.stats_label)

        self.setLayout(layout)

    def set_info(self, text):
        """Установка информационного текста"""
        self.stats_label.setText(text)

    def set_progress(self, text):
        """Установка текста прогресса"""
        self.progress_label.setText(text)


class PhaseTableTab(QWidget):
    """Вкладка с таблицей фаз кода Френка"""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout()

        # Таблица
        self.table = QTableWidget()
        self.table.setFont(QFont("Courier", 9))
        self.table.setObjectName("phase_table")

        # Настройки таблицы для скролла
        self.table.setHorizontalScrollMode(QTableWidget.ScrollPerPixel)
        self.table.setVerticalScrollMode(QTableWidget.ScrollPerPixel)

        # Растягивание столбцов
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(False)

        layout.addWidget(self.table)
        self.setLayout(layout)


class MainWindowUI(QMainWindow):
    """Главное окно приложения (только UI)"""

    def __init__(self):
        super().__init__()
        self.setup_ui()
        self.apply_theme()

    def setup_ui(self):
        """Настройка пользовательского интерфейса"""
        self.setWindowTitle("Симулятор радиовзрывателя с кодом Френка")
        self.setGeometry(100, 100, 1600, 900)

        # Центральный виджет
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Основной layout
        main_layout = QHBoxLayout(central_widget)

        # Левая панель (параметры)
        left_panel = QWidget()
        left_panel.setMaximumWidth(400)
        left_layout = QVBoxLayout(left_panel)

        # Группа параметров
        self.params_group = ParametersGroup()
        left_layout.addWidget(self.params_group)

        # Отображение рассчитанных параметров
        self.params_display = ParametersDisplay()
        left_layout.addWidget(self.params_display)

        left_layout.addStretch()

        # Правая панель (вкладки с графиками)
        self.tab_widget = QTabWidget()
        self.tab_widget.setObjectName("tab_widget")

        # Вкладка сигнала
        self.signal_tab = SignalTab()
        self.tab_widget.addTab(self.signal_tab, "Сигнал")

        # Вкладка созвездия
        self.constellation_tab = ConstellationTab()
        self.tab_widget.addTab(self.constellation_tab, "Фазовое созвездие")

        # Вкладка автокорреляции (теперь объединенная)
        self.correlation_tab = CorrelationTab()
        self.tab_widget.addTab(self.correlation_tab, "Автокорреляция")

        # Вкладка функции неопределенности
        self.ambiguity_tab = AmbiguityTab()
        self.tab_widget.addTab(self.ambiguity_tab, "Функция неопределенности")

        # Вкладка таблицы фаз
        self.phase_table_tab = PhaseTableTab()
        self.tab_widget.addTab(self.phase_table_tab, "Таблица фаз кода Френка")

        # Добавляем панели в основной layout
        main_layout.addWidget(left_panel)
        main_layout.addWidget(self.tab_widget, 1)

    def apply_theme(self, dark=True):
        """Применение темы оформления"""
        if dark:
            palette = QPalette()
            palette.setColor(QPalette.Window, QColor(53, 53, 53))
            palette.setColor(QPalette.WindowText, Qt.white)
            palette.setColor(QPalette.Base, QColor(25, 25, 25))
            palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
            palette.setColor(QPalette.ToolTipBase, Qt.white)
            palette.setColor(QPalette.ToolTipText, Qt.white)
            palette.setColor(QPalette.Text, Qt.white)
            palette.setColor(QPalette.Button, QColor(53, 53, 53))
            palette.setColor(QPalette.ButtonText, Qt.white)
            palette.setColor(QPalette.BrightText, Qt.red)
            palette.setColor(QPalette.Link, QColor(42, 130, 218))
            palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
            palette.setColor(QPalette.HighlightedText, Qt.black)
            self.setPalette(palette)

    def get_widgets(self):
        """Возвращает словарь со всеми виджетами для доступа из active.py"""
        widgets = {
            # Параметры
            'n_spin': self.params_group.n_spin,
            'freq_spin': self.params_group.freq_spin,
            'periods_spin': self.params_group.periods_spin,

            # Отображение параметров
            'params_labels': self.params_display.labels,

            # Сигнал
            'start_symbol_spin': self.signal_tab.control_panel.start_symbol_spin,
            'num_symbols_spin': self.signal_tab.control_panel.num_symbols_spin,
            'signal_info': self.signal_tab.control_panel.info_label,
            'signal_canvas': self.signal_tab.canvas,

            # Другие графики
            'constellation_canvas': self.constellation_tab.canvas,
            'correlation_canvas': self.correlation_tab.canvas,
            'correlation_info': self.correlation_tab.info_label,
            'correlation_fd_spin': self.correlation_tab.num_fd_spin,

            # Функция неопределенности
            'ambiguity_canvas': self.ambiguity_tab.canvas,
            'ambiguity_info': self.ambiguity_tab.info_label,
            'ambiguity_stats': self.ambiguity_tab.stats_label,
            'ambiguity_fd_spin': self.ambiguity_tab.num_fd_spin,
            'ambiguity_calc_btn': self.ambiguity_tab.calculate_btn,
            'ambiguity_progress': self.ambiguity_tab.progress_label,
            'ambiguity_gpu_switch': self.ambiguity_tab.gpu_switch,

            # Таблица фаз
            'phase_table': self.phase_table_tab.table,

            # Вкладки
            'tab_widget': self.tab_widget
        }
        return widgets