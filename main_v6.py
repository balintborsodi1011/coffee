"""
main.py — Entry point for COFFEE (Computational Framework for Finite Element Engineers) v6.

Run with:  python main.py
           python -m feaapp

Dependencies:
    pip install pyside6 matplotlib numpy scipy gmsh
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