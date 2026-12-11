"""Display the 64-square prefix of a one-dimensional token sequence."""

from chessfm.visualization.grids import as_array, square_dataframe, plot_square_grid


def board_tokens_to_square_dataframe(tokens):
    """Accept 64 or more IDs; turn/BOS/continuation tokens are not displayed."""
    tokens = as_array(tokens)
    if tokens.ndim != 1 or len(tokens) < 64:
        raise ValueError('Expected a one-dimensional sequence with at least 64 board tokens.')
    return square_dataframe(tokens[:64])


def plot_token_grid(tokens, title='Board token IDs', *, ax=None, show=True):
    """Return (figure, axes), displaying the figure when show=True."""
    board_tokens_to_square_dataframe(tokens)
    return plot_square_grid(as_array(tokens)[:64], title, ax=ax, show=show)
