from __future__ import annotations

import chess


def build_move_vocab():
    """Build the sorted UCI vocabulary, including promotion moves."""
    moves = set()

    for from_square in chess.SQUARES:
        for to_square in chess.SQUARES:
            if from_square == to_square:
                continue
            moves.add(chess.Move(from_square, to_square).uci())

    promotion_pieces = [
        chess.QUEEN,
        chess.ROOK,
        chess.BISHOP,
        chess.KNIGHT,
    ]

    promotion_patterns = []

    # White: rank 7 -> rank 8.
    for file_idx in range(8):
        from_square = chess.square(file_idx, 6)
        for file_delta in [-1, 0, 1]:
            to_file = file_idx + file_delta
            if 0 <= to_file < 8:
                to_square = chess.square(to_file, 7)
                promotion_patterns.append((from_square, to_square))

    # Black: rank 2 -> rank 1.
    for file_idx in range(8):
        from_square = chess.square(file_idx, 1)
        for file_delta in [-1, 0, 1]:
            to_file = file_idx + file_delta
            if 0 <= to_file < 8:
                to_square = chess.square(to_file, 0)
                promotion_patterns.append((from_square, to_square))

    for from_square, to_square in promotion_patterns:
        for promotion in promotion_pieces:
            moves.add(
                chess.Move(
                    from_square,
                    to_square,
                    promotion=promotion,
                ).uci()
            )

    return {move: idx for idx, move in enumerate(sorted(moves))}

def move_to_id(move_uci, move_vocab):
    return move_vocab[move_uci]

def id_to_move(move_id, id_to_uci):
    return id_to_uci[int(move_id)]



def invert_move_vocab(move_vocab: dict[str, int]) -> dict[int, str]:
    """Invert a move-to-id vocabulary."""
    from chessfm.tokenization.validation import validate_move_vocab
    validate_move_vocab(move_vocab)
    return {idx: move for move, idx in move_vocab.items()}


def summarize_move_vocab(move_vocab: dict[str, int]) -> dict[str, int]:
    """Return basic statistics about a move vocabulary."""
    moves = list(move_vocab.keys())

    promotions = [m for m in moves if len(m) == 5]
    normal = [m for m in moves if len(m) == 4]

    return {
        "total": len(moves),
        "normal_moves": len(normal),
        "promotion_moves": len(promotions),
        "queen_promotions": sum(m.endswith("q") for m in promotions),
        "rook_promotions": sum(m.endswith("r") for m in promotions),
        "bishop_promotions": sum(m.endswith("b") for m in promotions),
        "knight_promotions": sum(m.endswith("n") for m in promotions),
    }
