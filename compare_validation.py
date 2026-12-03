import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re

# ============================================================
# Files
# ============================================================
COFFEE_FILE = r"E:\coffee\validation\q4_freevibration_uy_end_coffee.csv"
ANSYS_FILE  = r"E:\coffee\validation\q4_freevibration_uy_end_ansys.txt"

# ============================================================
# Helper: Load ANSYS POST26 file
# ============================================================
def load_ansys_post26(path):
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
    data = []

    with open(path, "r") as f:
        for line in f:
            m = re.match(rf"\s*({number})\s+({number})\s*$", line)
            if m:
                data.append((float(m.group(1)), float(m.group(2))))

    arr = np.asarray(data)
    order = np.argsort(arr[:, 0])
    return arr[order, 0], arr[order, 1]

# ============================================================
# Load Coffee
# ============================================================
coffee = pd.read_csv(COFFEE_FILE)
t_coffee = coffee["Time [s]"].to_numpy()
uy_coffee = coffee["Displacement Uy [m]"].to_numpy()

order = np.argsort(t_coffee)
t_coffee = t_coffee[order]
uy_coffee = uy_coffee[order]

# ============================================================
# Load ANSYS
# ============================================================
t_ansys, uy_ansys = load_ansys_post26(ANSYS_FILE)

# ============================================================
# Helper: Remove initial ramp (automatic)
# ============================================================
def remove_ramp(t, y, threshold_ratio=0.05):
    """
    Removes the initial transient ramp by detecting when the signal
    becomes oscillatory. Uses derivative magnitude threshold.
    """
    dy = np.abs(np.gradient(y))
    thresh = threshold_ratio * np.max(dy)

    idx = np.argmax(dy > thresh)
    return t[idx:], y[idx:]

t_coffee_clean, uy_coffee_clean = remove_ramp(t_coffee, uy_coffee)
t_ansys_clean,  uy_ansys_clean  = remove_ramp(t_ansys,  uy_ansys)

# ============================================================
# Helper: FFT frequency extraction
# ============================================================
def compute_fft(t, y, pad_factor=20):
    dt = np.mean(np.diff(t))
    n  = len(y)

    # Zero padding
    n_pad = pad_factor * n
    Y = np.fft.rfft((y - np.mean(y)), n=n_pad)
    f = np.fft.rfftfreq(n_pad, dt)

    mag = np.abs(Y)
    return f, mag


# ============================================================
# FFT for both datasets
# ============================================================
f_coffee, mag_coffee = compute_fft(t_coffee_clean, uy_coffee_clean)
f_ansys,  mag_ansys  = compute_fft(t_ansys_clean,  uy_ansys_clean)

# ============================================================
# Extract dominant frequencies
# ============================================================
def dominant_frequency(f, mag):
    idx = np.argmax(mag)
    return f[idx]

freq_coffee = dominant_frequency(f_coffee, mag_coffee)
freq_ansys  = dominant_frequency(f_ansys,  mag_ansys)

deviation_pct = 100 * (freq_coffee - freq_ansys) / freq_ansys

# ============================================================
# Print results
# ============================================================
print("=" * 70)
print("              FREE VIBRATION FREQUENCY COMPARISON")
print("=" * 70)
print(f"Coffee dominant frequency: {freq_coffee:.4f} Hz")
print(f"ANSYS  dominant frequency: {freq_ansys:.4f} Hz")
print(f"Deviation:                {deviation_pct:+.2f} %")
print("=" * 70)

# ============================================================
# Plot 1: Cleaned displacement histories
# ============================================================
plt.figure(figsize=(11, 5))
plt.plot(t_coffee_clean, uy_coffee_clean, label="Coffee", linewidth=1.2)
plt.plot(t_ansys_clean,  uy_ansys_clean,  label="ANSYS", linewidth=1.2)
plt.xlabel("Time [s]")
plt.ylabel("Uy [m]")
plt.title("Free Vibration (Ramp Removed)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# ============================================================
# Plot 2: FFT magnitude spectra
# ============================================================
plt.figure(figsize=(11, 5))
plt.plot(f_coffee, mag_coffee, label=f"Coffee (f={freq_coffee:.2f} Hz)")
plt.plot(f_ansys,  mag_ansys,  label=f"ANSYS (f={freq_ansys:.2f} Hz)")
plt.xlabel("Frequency [Hz]")
plt.ylabel("FFT Magnitude")
plt.title("FFT Comparison — Coffee vs. ANSYS")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
