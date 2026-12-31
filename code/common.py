"""Shared SciencePlots style and integrators for the report."""
import json
import os

import matplotlib as mpl
import numpy as np
import scienceplots  # Registers the SciencePlots styles with Matplotlib.

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, '..', 'figures')
RES = os.path.join(HERE, '..', 'results')
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

BLUE, RED, BLACK = '#195789', '#A94332', '#232C37'
GREY, LIGHT_BLUE, LIGHT_RED = '#627184', '#527FAB', '#BF776B'
GRID = '#DDE3EB'
SERIES_COLORS = [BLUE, RED, BLACK, LIGHT_BLUE, LIGHT_RED, GREY]
SERIES_LINES = ['-', '--', '-.', (0, (5, 2)), (0, (2, 1)), ':']
SERIES_MARKERS = ['o', 's', '^', 'D', 'v', 'x']
SPEED_MAP = LinearSegmentedColormap.from_list('speed', ['#CDD9EB', BLUE, BLACK])
TIME_MAP = LinearSegmentedColormap.from_list('time', [BLUE, '#9CAEC9', LIGHT_RED, RED])

plt.style.use(['science', 'no-latex'])
mpl.rcParams.update({
    'figure.dpi': 220, 'savefig.dpi': 300, 'savefig.pad_inches': 0.08,
    'font.family': 'serif', 'font.serif': ['cmr10'], 'font.size': 11,
    'mathtext.fontset': 'cm',
    'pgf.texsystem': 'pdflatex', 'pgf.rcfonts': False,
    'pgf.preamble': (r'\usepackage{amsmath,amssymb}'
                     r'\DeclareUnicodeCharacter{2212}{\ensuremath{-}}'),
    'text.color': BLACK, 'axes.labelcolor': BLACK, 'axes.edgecolor': BLACK,
    'xtick.color': BLACK, 'ytick.color': BLACK,
    'axes.titlesize': 11.5, 'axes.titlepad': 8, 'axes.labelsize': 12,
    'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5,
    'xtick.major.size': 4, 'ytick.major.size': 4,
    'xtick.minor.size': 2, 'ytick.minor.size': 2,
    'axes.grid': True, 'axes.grid.axis': 'y', 'axes.grid.which': 'major', 'axes.axisbelow': True,
    'grid.color': GRID, 'grid.linewidth': 0.65,
    'axes.spines.top': True, 'axes.spines.right': True,
    'axes.spines.bottom': True, 'axes.spines.left': True,
    'axes.linewidth': 0.75, 'axes.prop_cycle': mpl.cycler(color=SERIES_COLORS),
    'lines.linewidth': 1.8, 'legend.fontsize': 9.5, 'legend.frameon': True,
    'legend.edgecolor': GRID, 'legend.fancybox': False, 'legend.facecolor': 'white',
    'legend.framealpha': 0.97, 'legend.borderpad': 0.35, 'legend.handlelength': 2.15,
})

def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'), backend='pgf')
    plt.close(fig)

def dump(name, obj):
    with open(os.path.join(RES, name + '.json'), 'w') as f:
        json.dump(obj, f, indent=2, default=float)

def panel(ax, label, x=0, y=1.035):
    ax.text(x, y, f'({label.strip("()")})', transform=ax.transAxes,
            fontweight='bold', fontsize=11,
            color=BLACK, va='bottom', ha='left')

def rk4(f, y, t0, t1, dt, record=None, every=1):
    """Classical RK4 for an autonomous or non-autonomous vector field f(y, t); vectorised in y."""
    n = int(round((t1-t0)/dt)); t = t0
    out_t, out_y = [t], [y.copy()]
    for k in range(n):
        k1 = f(y, t); k2 = f(y+0.5*dt*k1, t+0.5*dt)
        k3 = f(y+0.5*dt*k2, t+0.5*dt); k4 = f(y+dt*k3, t+dt)
        y = y + dt/6*(k1+2*k2+2*k3+k4); t = t0+(k+1)*dt
        if record and (k+1) % every == 0:
            out_t.append(t); out_y.append(y.copy())
    if record:
        return np.array(out_t), np.array(out_y)
    return y
