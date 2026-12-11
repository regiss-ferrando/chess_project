"""Inspect attention after selecting its batch, layer and head dimensions."""

import chess
import matplotlib.pyplot as plt

from chessfm.visualization.grids import as_array, square_dataframe, plot_square_grid


def attention_to_square_dataframe(attention_values, *, renormalize=False):
    """Select 64 board keys from a query vector; retain omitted mass by default.

    The vector follows [square keys, turn, BOS, continuation keys]. Removing
    non-square keys does not renormalize the remaining values unless requested.
    """
    values = as_array(attention_values)
    if values.ndim != 1 or len(values) < 64:
        raise ValueError('Select one query row containing at least 64 square keys.')
    values = values[:64].astype(float)
    if renormalize:
        if values.sum() <= 0:
            raise ValueError('Cannot renormalize zero square-attention mass.')
        values = values / values.sum()
    return square_dataframe(values)


def plot_attention_board(attention_values, title='Attention over board squares', *,
                         query_index=None, renormalize=False, ax=None, show=True):
    """Plot a vector, or select query_index from a [query,key] matrix."""
    values = as_array(attention_values)
    if values.ndim == 2 and query_index is not None:
        values = values[query_index]
    frame = attention_to_square_dataframe(values, renormalize=renormalize)
    # Restore a1..h8 order for the shared renderer.
    return plot_square_grid(frame.iloc[::-1].to_numpy().reshape(-1), title,
                            ax=ax, show=show, format_spec='.2f')


def plot_attention_matrix(attention_matrix, title='Attention matrix', max_tokens=65, *, ax=None, show=True):
    matrix = as_array(attention_matrix)
    if matrix.ndim != 2:
        raise ValueError('Expected a [query,key] attention matrix.')
    if max_tokens is not None and max_tokens < 1:
        raise ValueError('max_tokens must be positive or None.')
    matrix = matrix[:max_tokens, :max_tokens]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix)
    ax.set(title=title, xlabel='Key/value token index', ylabel='Query token index')
    ax.figure.colorbar(image, ax=ax, fraction=.046, pad=.04)
    if show:
        plt.show()
    return ax.figure, ax


def query_square_attention(attention_matrix, square_name):
    """Extract a board-square query row from a selected [query,key] matrix."""
    matrix = as_array(attention_matrix)
    if matrix.ndim != 2 or matrix.shape[0] < 64:
        raise ValueError('Expected a matrix containing all 64 board query rows.')
    return matrix[chess.parse_square(square_name)]
