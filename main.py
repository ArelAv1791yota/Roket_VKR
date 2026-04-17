#!/usr/bin/env python3
"""
Главный файл запуска программы симуляции радиовзрывателя
"""

import sys
from PySide6.QtWidgets import QApplication

from raschet import FrankCodeCalculator
from GUI import MainWindowUI
from active import FrankCodeController


def main():
    """Основная функция запуска приложения"""
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    calculator = FrankCodeCalculator()
    window = MainWindowUI()
    controller = FrankCodeController(window, calculator)

    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()