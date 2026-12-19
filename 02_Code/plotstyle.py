# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : plotstyle.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : One shared Matplotlib style and colour set for every figure of the project.
# Inputs  : none
# Outputs : Matplotlib settings
# Usage   : import plotstyle as ps; ps.apply()
# ==================================================================================================
"""One figure style for every plot in the project (light surface, print friendly)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

# Categorical slots in fixed order (validated colour-blind-safe order; never cycled).
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = SERIES
INK, INK2, GRID, AXIS, MUTED = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#b6d5f8'
# Ordinal ramp for the ordered classes low < medium < high (one hue, light -> dark).
CLASS_COLORS = ['#84b9f3', '#2370cd', '#0e3d7e']
BLUES = LinearSegmentedColormap.from_list('blues', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
DIVERGING = LinearSegmentedColormap.from_list('div', ['#1b64be', '#84b9f3', '#efefef', '#f4a3a3', '#c62f30'])
HEAT = ListedColormap([(0.957, 0.447, 0.188, a) for a in [i / 255 for i in range(256)]])  # transparent -> orange


# Apply the shared Matplotlib style (fonts, sizes, colours, grid, saving).
def apply():
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Segoe UI', 'Helvetica Neue', 'Arial', 'DejaVu Sans'],
        'font.size': 9.5, 'axes.titlesize': 10.5, 'axes.titleweight': 'semibold', 'axes.titlecolor': INK,
        'axes.titlelocation': 'left', 'axes.titlepad': 10, 'axes.labelcolor': INK2, 'axes.edgecolor': AXIS,
        'axes.linewidth': .8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
        'axes.axisbelow': True, 'grid.color': GRID, 'grid.linewidth': .6, 'xtick.color': INK2, 'ytick.color': INK2,
        'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False, 'legend.fontsize': 9,
        'lines.linewidth': 2, 'lines.markersize': 6, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.dpi': 200, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white', 'figure.dpi': 100})


def bar_labels(ax, bars, values, fmt='{:.2f}', inside=False):
    """Selective direct labels: value above each bar in secondary ink."""
    for b, v in zip(bars, values):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                    textcoords='offset points', ha='center', va='bottom', fontsize=8, color=INK2)
