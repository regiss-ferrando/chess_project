"""Shared square ordering and composable matplotlib rendering."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def as_array(values):
    if hasattr(values, 'detach'):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def square_dataframe(values):
    values = as_array(values)
    if values.ndim != 1 or len(values) != 64:
        raise ValueError(f'Expected 64 square values in a1..h8 order, got {values.shape}.')
    return pd.DataFrame(np.flipud(values.reshape(8, 8)), index=range(8, 0, -1), columns=list('abcdefgh'))


def plot_square_grid(values, title, *, ax=None, show=True, format_spec='g', annotate_zeros=True):
    grid = square_dataframe(values)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    fig = ax.figure
    image = ax.imshow(grid.values)
    ax.set_xticks(range(8), labels=grid.columns)
    ax.set_yticks(range(8), labels=grid.index)
    ax.set_title(title)
    for row in range(8):
        for column in range(8):
            value = grid.values[row, column]
            if annotate_zeros or value:
                ax.text(column, row, format(value, format_spec), ha='center', va='center', fontsize=8)
    fig.colorbar(image, ax=ax, fraction=.046, pad=.04)
    if show:
        plt.show()
    return fig, ax
