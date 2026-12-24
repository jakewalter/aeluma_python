"""
Shared figure style for paper and talk figures.

A plain journal look in grayscale: boxed axes, inward ticks on all four sides,
Helvetica-like text, line-only marks, black for real events and mid-gray for fakes.
Figures carry no titles or explanatory legends; that text goes in a caption file
written next to the figure (see save()).

    import figstyle as fs
    fs.apply()
    fig, ax = plt.subplots(figsize=(fs.WIDTH, 3))
    fs.panel_label(ax, "a")
    fs.save(fig, "/path/to/name", caption="...")

Every label (axis, colorbar, legend entry) starts with a capital letter, rest as
written ("Distance from terminus (km)"). save() enforces it via sentence_case();
symbols, math and one-letter variables are left alone ("α", "$P$", "x (km)").
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

REAL, FAKE = "black", "0.55"   # grayscale throughout
INK, GRAY, LIGHT = "black", "0.55", "0.88"
WIDTH = 7.2  # inches, two-column journal width

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.7, "axes.spines.top": True, "axes.spines.right": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": False, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "legend.fontsize": 6.5, "legend.frameon": True, "legend.edgecolor": "black",
    "legend.fancybox": False, "legend.framealpha": 1, "legend.borderpad": 0.4,
    "legend.handlelength": 1.8, "savefig.dpi": 300, "pdf.fonttype": 42,
}


def apply():
    for f in glob.glob("/usr/share/fonts/opentype/urw-base35/NimbusSans-*.otf"):
        font_manager.fontManager.addfont(f)  # Helvetica metric clone, if installed
    plt.rcParams.update(RC)


def panel_label(ax, s, x=-0.02, y=1.03):
    ax.text(x, y, f"({s})", transform=ax.transAxes, ha="right", va="bottom", fontsize=9)


def _cap(t):
    """Capitalize the first letter of the first word, unless it is a symbol,
    math, or a one-letter variable (x, y, k) whose case carries meaning."""
    if not t or t.startswith(("$", "_")):
        return t
    c = t[0]
    if not ("a" <= c <= "z" or c in "àáâäæçèéêëíîïñóôöøùúûüß"):
        return t
    if len(t.split()[0].rstrip(",:;")) == 1:
        return t
    return c.upper() + t[1:]


def sentence_case(fig):
    """Apply _cap to every axis label, colorbar label and legend entry."""
    axes = list(fig.get_axes())
    for ax in list(axes):
        axes += list(getattr(ax, "child_axes", []))
    for ax in axes:
        for lab in (ax.xaxis.label, ax.yaxis.label):
            lab.set_text(_cap(lab.get_text()))
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                t.set_text(_cap(t.get_text()))
    for leg in fig.legends:
        for t in leg.get_texts():
            t.set_text(_cap(t.get_text()))


def save(fig, base, caption=None, exts=("png", "pdf")):
    """Write base.png/base.pdf (and base_caption.txt when a caption is given)."""
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    sentence_case(fig)
    for ext in exts:
        fig.savefig(f"{base}.{ext}", bbox_inches="tight", pad_inches=0.03)
    if caption:
        with open(f"{base}_caption.txt", "w") as fh:
            fh.write(caption.strip() + "\n")
    plt.close(fig)
    print("wrote", base + "." + "/.".join(exts))


apply()
