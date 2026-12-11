"""Small grounded pairs for the optional image/text track."""

import chess
import chess.svg

from chessfm.kickoff import windows


def board_caption_pairs(split):
    for row in windows(split):
        board = chess.Board(row['fen'])
        # Describe an occupied origin square, without revealing the target move.
        square = chess.Move.from_uci(row['continuation_uci'][0]).from_square
        piece = board.piece_at(square)
        color = 'white' if piece.color else 'black'
        caption = f'There is a {color} {chess.piece_name(piece.piece_type)} on {chess.square_name(square)}.'
        yield dict(image=chess.svg.board(board, size=224), caption=caption, fen=row['fen'])
