import matplotlib.pyplot as plt

# Constants
cm = 1/2.54
path = "C:/Projects/SABRE-Analytical-Model/figures/"
dpi = 300
fontsize = 9
legendfont = 8

def figure_config(width: float, height: float) -> None:
    """
    Configures the matplotlib figure.

    Parameters
    ----------
    width : float
        Width of the figure in centimeters.
    height : float
        Height of the figure in centimeters.
    """
    plt.figure(figsize=(width*cm, height*cm), dpi=dpi)
    plt.rc("font", size=fontsize)
    plt.rc("legend", fontsize=legendfont)

def save_figure(name: str) -> None:
    """
    Saves the current figure to the path specified globally with the given name.

    Parameters
    ----------
    name : str
        The name of the file to save the figure as (without extension).
    """
    plt.savefig(f"{path}{name}.png")