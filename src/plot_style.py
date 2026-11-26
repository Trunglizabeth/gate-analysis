import matplotlib.pyplot as plt
#vẽ hình cho giống với template ICLR 2024

TEXT_WIDTH = 5.5          # inch: độ rộng chữ của template ICLR
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]  # bảng màu thân thiện với người mù màu

def set_paper_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",   # công thức trông giống LaTeX
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "lines.linewidth": 1.2, "lines.markersize": 3,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
        "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })

def figsize(width_frac=1.0, aspect=0.62):
    """width_frac=1: rộng cả trang; 0.5: hai hình đặt cạnh nhau."""
    w = TEXT_WIDTH * width_frac
    return (w, w * aspect)