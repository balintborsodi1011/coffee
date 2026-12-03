"""
main.py — Entry point for COFFEE (Computational Framework for Finite Element Engineers).

Run with:  python main.py

Dependencies:
    pip install -r requirements.txt
"""
import sys
import matplotlib
matplotlib.use("QtAgg")


def main():
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    from feaapp.main_window import MainWindow
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()