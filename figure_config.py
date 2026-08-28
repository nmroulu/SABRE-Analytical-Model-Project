from matplotlib.figure import Figure
import matplotlib.pyplot as plt

# Constants
cm = 1/2.54
path = "C:/Projects/SABRE-Analytical-Model/"
dpi = 300
fontsize = 8
legendfont = 8
pad = 0.01

# Colours
PALETTE = [
    "#234da0ff",
    "#a50a8bff",
    "#ff0000ff",
]

def figure_config(width: float, height: float) -> Figure:
    """
    Configures the matplotlib figure.

    Parameters
    ----------
    width : float
        Width of the figure in centimeters.
    height : float
        Height of the figure in centimeters.
    """
    plt.rc("font", size=fontsize)
    plt.rc("legend", fontsize=legendfont)

    fig = plt.figure(
        figsize=(width*cm, height*cm),
        dpi=dpi,
        layout="constrained"
    )
    
    fig.set_constrained_layout_pads(w_pad=pad, h_pad=pad, wspace=pad, hspace=pad)

    return fig

def save_figure(name: str) -> None:
    """
    Saves the current figure to the path specified globally with the given name.

    Parameters
    ----------
    name : str
        The name of the file to save the figure as (without extension).
    """
    plt.savefig(f"{path}{name}.png")