"""Plan endgame captures and mating attempts from the mover's projection."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import time

import chess

from play import MOVE_ATTEMPT, SQUARE, bare_king_ending, full_move_number, last_opponent_move, ongoing_rejections


@dataclass(frozen=True)
class KingPlan:
    move_number: int
    squares: frozenset[int]
    attempts: list[str]
    mate_in: int | None
    promotion: dict | None = None
    reply_comparison: dict | None = None

    def hint(self) -> dict:
        hint = {"possible_count": len(self.squares)}
        if len(self.squares) <= 10:
            hint["possible_squares"] = [chess.square_name(sq) for sq in sorted(self.squares)]
        if self.promotion:
            hint["promotion_comparison"] = self.promotion
        if self.reply_comparison:
            hint["reply_comparison"] = self.reply_comparison
        return hint


def _matches_check(board: chess.Board, square: int, message: str) -> bool:
    attackers = board.attackers_mask(board.turn, square)
    if attackers & board.kings:
        return False  # An accepted move cannot have put the kings adjacent.
    if "Double check" in message:
        return attackers.bit_count() > 1
    if "Check " not in message and "Knight check" not in message:
        return not attackers
    if attackers.bit_count() != 1:
        return False
    if attackers & board.knights:
        return "Check by knight" in message or "Knight check" in message
    return _line_check(square, chess.lsb(attackers)) in message


def _line_check(square: int, attacker: int) -> str:
    file, rank = chess.square_file(square), chess.square_rank(square)
    if chess.square_rank(attacker) == rank:
        return "Check on rank"
    if chess.square_file(attacker) == file:
        return "Check on file"
    rising = chess.square_file(attacker) - file == chess.square_rank(attacker) - rank
    is_long = rising == ((file < 4) == (rank < 4))
    return "Check on long diagonal" if is_long else "Check on short diagonal"


def _checked_positions(board: chess.Board, message: str) -> Iterator[chess.Board]:
    """The only opposing piece besides the king must be the announced checker."""
    king = board.king(board.turn)
    if king is None or "Double check" in message:
        return
    checks = set(message.split(" · "))
    if checks & {"Check on rank", "Check on file"}:
        kinds = (chess.ROOK, chess.QUEEN)
    elif checks & {"Check on long diagonal", "Check on short diagonal"}:
        kinds = (chess.BISHOP, chess.QUEEN, chess.PAWN)
    elif checks & {"Check by knight", "Knight check"}:
        kinds = (chess.KNIGHT,)
    else:
        return

    for square in chess.SquareSet(~board.occupied):
        for kind in kinds:
            if kind == chess.PAWN and chess.square_rank(square) in (0, 7):
                continue
            checked = board.copy(stack=False)
            checked.turn = not board.turn
            checked.set_piece_at(square, chess.Piece(kind, checked.turn))
            if not _matches_check(checked, king, message):
                continue
            checked.turn = board.turn
            for other in chess.SquareSet(~checked.occupied):
                if checked.is_attacked_by(board.turn, other):
                    continue
                position = checked.copy(stack=False)
                position.set_piece_at(other, chess.Piece(chess.KING, not board.turn))
                if position.is_check():  # The other king cannot block the announced line.
                    yield position


def last_checker_capture(state: dict, attempts: list[str]) -> str | None:
    """Try a capture only if every acceptance safely leaves an opposing bare king."""
    opponent = "black" if state["your_color"] == "white" else "white"
    if (
        state["rule_variant"] in {"rand", "crazykrieg"}
        or state["material_summary"][opponent].get("pieces_remaining") != 2
    ):
        return None
    board = chess.Board(state["your_fen"])
    if not (board.rooks or board.queens) or board.occupied_co[not board.turn]:
        return None
    positions = list(_checked_positions(board, last_opponent_move(state)))
    if not positions:
        return None
    for action in attempts:
        if action == "ask_any":
            continue
        move = chess.Move.from_uci(action)
        possible = False
        for position in positions:
            if not position.is_legal(move):
                continue
            if not position.is_capture(move):
                break  # The move could just interpose or escape.
            position.push(move)
            majors = position.queens | position.rooks
            unsafe = position.is_stalemate() or any(
                not (majors & ~chess.BB_SQUARES[reply.to_square])
                for reply in position.generate_legal_captures()
            )
            position.pop()
            if unsafe:
                break
            possible = True
        else:
            if possible:
                return action
    return None


def _last_own_move(state: dict) -> dict:
    return next((
        entry for turn in reversed(state["referee_turns"][-2:])
        if turn["turn"] == full_move_number(state) - 1
        for entry in reversed(turn[state["your_color"]])
        if entry.get("actor") == "self" and entry.get("kind") in {"move", "capture"}
    ), {})


def en_passant_recapture(state: dict, refused: str, attempts: list[str]) -> str | None:
    """Find a pawn that can take the intruder after a refused fallback on the file."""
    if (
        state["rule_variant"] not in {"cincinnati", "wild16"} or bare_king_ending(state)
        or len(refused) != 4 or not MOVE_ATTEMPT.fullmatch(refused)
        or ongoing_rejections(state) != {refused}
    ):
        return None
    last = _last_own_move(state)
    file = refused[0]
    home, start, passed, end = "1234" if state["your_color"] == "white" else "8765"
    if (
        refused != file + home + file + end
        or last.get("kind") != "move" or last.get("move_uci") != file + start + file + end
        or last_opponent_move(state) != f"Opponent move — Pawn captured at {file.upper()}{end}"
    ):
        return None
    board = chess.Board(state["your_fen"])
    king = board.king(board.turn)
    slide = chess.Move.from_uci(refused)
    origin = slide.from_square
    if (
        king is None or board.occupied_co[not board.turn] or file in "ah"
        or abs(king - origin) != 1 or board.piece_type_at(origin) not in (chess.ROOK, chess.QUEEN)
        or not board.is_pseudo_legal(slide)
    ):
        return None

    # With a friendly piece on the far side, the slider cannot be pinned
    # against the adjacent king. Our double push cleared both squares on
    # the file. Only an en passant capture could have blocked the slide.
    shield = 2 * origin - king
    pawn = shield + (8 if board.turn else -8)
    if not board.piece_at(shield) or board.piece_type_at(pawn) != chess.PAWN:
        return None
    # This pawn is a knight's move from our king, so it cannot be pinned.
    capture = chess.square_name(pawn) + file + passed
    if capture not in attempts or not MOVE_ATTEMPT.fullmatch(attempts[0]):
        return None

    # Leave other exposed majors to the ordinary planner. On the home
    # rank also keep a fallback that could block an open line to one.
    board.push(chess.Move.from_uci(capture))
    block = chess.parse_square(attempts[0][2:4])
    for major in chess.scan_forward(board.rooks | board.queens):
        if board.is_attacked_by(not board.turn, major):
            continue
        if chess.square_rank(major) != chess.square_rank(origin):
            return None
        for attacker in chess.scan_forward(chess.ray(major, block) & ~board.occupied):
            path = chess.between(major, attacker)
            if path & chess.BB_SQUARES[block] and not path & board.occupied:
                return None
    return capture


def _refused_pushes(state: dict, board: chess.Board, *, include_double: bool = False) -> dict[int, str]:
    """Recent refusals by pawns still in place, never proof of occupancy."""
    side = state["your_color"]
    pushes = {}
    for row in state["referee_turns"][-10:]:
        if row["turn"] >= full_move_number(state):
            continue
        for entry in row[side]:
            action = entry.get("move_uci") or ""
            if entry.get("actor") != "self" or not MOVE_ATTEMPT.fullmatch(action):
                continue
            origin, target = chess.parse_square(action[:2]), chess.parse_square(action[2:4])
            if entry.get("kind") == "illegal_move":
                if board.piece_type_at(origin) != chess.PAWN:
                    continue
                step = 8 if board.turn else -8
                if (
                    include_double and target - origin == 2 * step
                    and chess.square_rank(origin) == (1 if board.turn else 6)
                ):
                    # The nearer square could hold a pawn stopped by our own.
                    # The farther square could also explain the refusal.
                    target = origin + step
                if not board.piece_at(target) and target - origin == step:
                    pushes[target] = action
            elif pushes and entry.get("kind") in {"move", "capture"}:
                # An accepted move onto, off or through the square supersedes the refusal.
                crossed = chess.between(origin, target) | chess.BB_SQUARES[origin] | chess.BB_SQUARES[target]
                for square in chess.scan_forward(crossed):
                    pushes.pop(square, None)
    return pushes


def blocker_pressure(state: dict, attempts: list[str]) -> dict:
    """Compare an unsupported probe with shorter slides that keep attacking the target."""
    opponent = "black" if state["your_color"] == "white" else "white"
    if (
        state["rule_variant"] in {"rand", "crazykrieg"}
        or state["material_summary"][opponent].get("pieces_remaining") not in (2, 3)
        or last_opponent_move(state) != "Opponent move — Move complete"
    ):
        return {}
    board = chess.Board(state["your_fen"])
    if not board.pawns or not (board.rooks | board.queens) or board.occupied_co[not board.turn]:
        return {}
    pushes = _refused_pushes(state, board)
    if not pushes:
        return {}
    comparisons = []
    for action in attempts:
        if action == "ask_any":
            continue
        move = chess.Move.from_uci(action)
        origin, target = move.from_square, move.to_square
        if target not in pushes or board.piece_type_at(origin) not in (chess.ROOK, chess.QUEEN):
            continue
        # Vacating the origin may uncover a supporting slider.
        after = board.copy(stack=False)
        after.remove_piece_at(origin)
        if after.is_attacked_by(board.turn, target):
            continue
        stops = chess.between(origin, target) & ~chess.BB_PAWN_ATTACKS[not board.turn][target]
        approaches = {}
        for square in sorted(chess.scan_forward(stops), key=lambda sq: chess.square_distance(sq, target)):
            slide = chess.Move(origin, square).uci()
            # Only count guards whose line cannot be interrupted by an unseen piece.
            guards = after.attackers_mask(board.turn, square) & (board.knights | chess.BB_KING_ATTACKS[square])
            if slide in attempts and guards:
                approaches[slide] = [chess.square_name(sq) for sq in chess.scan_forward(guards)]
                if len(approaches) == 2:
                    break
        if approaches:
            comparisons.append({"refused_push": pushes[target], "unsupported": action, "moves_and_guards": approaches})
            if len(comparisons) == 2:
                break
    if not comparisons:
        return {}
    return {
        "note": "An earlier refusal may reflect a pin or a blocker that moved. Even a checking capture "
                "can lose the unguarded piece to the king. Weigh shorter attacks and their visible guards "
                "against possible captures or mates. Hidden replies can still win material or mate.",
        "comparisons": comparisons,
    }


def guarded_major_slides(state: dict, attempts: list[str]) -> list[str]:
    """Moves keeping our last rook or queen under king protection in a quiet ending."""
    if (
        state["rule_variant"] not in {"wild16", "berkeley"}
        or any(state["material_summary"][side].get("pieces_remaining") != 2 for side in ("white", "black"))
        or last_opponent_move(state) != "Opponent move — Move complete"
    ):
        return []
    message = _last_own_move(state).get("message") or ""
    if "check" in message.lower() or (state["rule_variant"] == "berkeley" and not message):
        return []
    board = chess.Board(state["your_fen"])
    king = board.king(board.turn)
    if king is None or board.occupied.bit_count() != 2 or board.occupied_co[not board.turn]:
        return []
    guard = chess.BB_KING_ATTACKS[king]
    major = (board.rooks | board.queens) & guard
    if not major:
        return []
    origin = chess.square_name(chess.lsb(major))
    return [
        action for action in attempts
        if action[:2] == origin and guard & chess.BB_SQUARES[chess.parse_square(action[2:4])]
    ]


def guarded_major_alternative(state: dict, attempts: list[str], *, fallback: bool = False) -> str | None:
    """Try a supported slide from this plan before an exposed slide that cannot mate."""
    public = state["rule_variant"] == "berkeley"
    if len(attempts) < 2 or (public and not fallback):
        return None
    slides = guarded_major_slides(state, attempts)
    if not slides or attempts[0] in slides or attempts[0][:2] != slides[0][:2]:
        return None
    board = chess.Board(state["your_fen"])
    # A piece next to an edge king can block an escape or invite a mating
    # capture. Leave the choice to the planner in that case.
    if board.kings & (chess.BB_BACKRANKS | chess.BB_FILE_A | chess.BB_FILE_H):
        return None

    if public:
        # A one-step slide cannot hit an intervening blocker. A pin can
        # still cause a public refusal. Prefer a landing where the enemy
        # king has fewer nearby squares from which to prevent recapture.
        origin = chess.parse_square(slides[0][:2])
        adjacent = chess.BB_KING_ATTACKS[origin]
        slides = [a for a in slides if adjacent & chess.BB_SQUARES[chess.parse_square(a[2:])]]
        if not slides:
            return None
        # Only adjacent attacks by the major are guaranteed unobstructed.
        excluded = board.occupied | chess.BB_KING_ATTACKS[chess.lsb(board.kings)] | (
            adjacent & board.attacks_mask(origin)
        )
        slides.sort(key=lambda a: (chess.BB_KING_ATTACKS[chess.parse_square(a[2:])] & ~excluded).bit_count())

    # Preserve any possible mate. An adjacent king could take the unguarded
    # checker. At greater distance the other enemy piece can occupy at most
    # one escape square. Clear rays maximize our attacks after the king moves.
    primary = chess.Move.from_uci(attempts[0])
    board.push(primary)
    attacks = board.attacks_mask(primary.to_square)
    covered = chess.BB_KING_ATTACKS[chess.lsb(board.kings)] | board.kings
    possible = attacks & ~(covered | chess.BB_KING_ATTACKS[primary.to_square])
    for square in chess.scan_forward(possible):
        if (chess.BB_KING_ATTACKS[square] & ~(covered | attacks)).bit_count() <= 1:
            return None
    return slides[0]


def rook_blocker_capture(state: dict, backup: str, attempts: list[str], rejected: set[str]) -> str | None:
    """Before an exposed rook sidestep, try taking the piece it failed to cross."""
    if (
        state["rule_variant"] != "wild16" or bare_king_ending(state)
        or last_opponent_move(state) != "Opponent move — Move complete"
        or "check" in (_last_own_move(state).get("message") or "").lower()
        or not rejected or rejected != ongoing_rejections(state)
        or backup not in attempts or len(backup) != 4 or not MOVE_ATTEMPT.fullmatch(backup)
    ):
        return None
    board = chess.Board(state["your_fen"])
    king = board.king(board.turn)
    source, target = chess.parse_square(backup[:2]), chess.parse_square(backup[2:])
    step = 8 if board.turn else -8
    if (
        king is None or board.piece_type_at(source) != chess.ROOK
        or chess.square_rank(source) != chess.square_rank(target) or abs(source - target) != 1
        or not board.is_pseudo_legal(chess.Move(source, target)) or not 0 <= source + 2 * step < 64
    ):
        return None
    # Only confirmed forward slides on this file, including the two-step.
    # A pin also defeats the one-step move. Otherwise it takes the blocker,
    # which could be a pawn attacking the planned landing.
    square = source + step
    capture = backup[:2] + chess.square_name(square)
    two_steps = backup[:2] + chess.square_name(source + 2 * step)
    if capture not in attempts or capture in rejected or two_steps not in rejected:
        return None
    for action in rejected:
        if len(action) != 4 or action[:3] != capture[:3] or not MOVE_ATTEMPT.fullmatch(action):
            return None
        end = chess.parse_square(action[2:])
        if (end - source) * step <= 0 or not board.is_pseudo_legal(chess.Move(source, end)):
            return None
    # Moving the rook may uncover its own defender. Preserve a supported
    # backup or one that covers more squares around our king.
    sidestep = board.copy(stack=False)
    sidestep.push(chess.Move(source, target))
    if sidestep.is_attacked_by(board.turn, target):
        return None
    board.push(chess.Move(source, square))
    around = chess.BB_KING_ATTACKS[king]
    if (board.attacks_mask(square) & around).bit_count() < (sidestep.attacks_mask(target) & around).bit_count():
        return None
    return capture


def guarded_rook_probe(state: dict, backup: str, attempts: list[str], rejected: set[str]) -> str | None:
    """Try sliding through a square our king could not enter in a quiet Wild 16 ending."""
    side = state["your_color"]
    other = "black" if side == "white" else "white"
    remaining = state["material_summary"][other].get("pieces_remaining")
    if (
        state["rule_variant"] != "wild16" or remaining not in (2, 3)
        or state["material_summary"][side].get("pieces_remaining") != 2
        or last_opponent_move(state) != "Opponent move — Move complete"
        or "check" in (_last_own_move(state).get("message") or "").lower()
        or len(rejected) < 2 or rejected != ongoing_rejections(state)
        or backup not in attempts or len(backup) != 4 or not MOVE_ATTEMPT.fullmatch(backup)
        or backup[:2] == backup[2:]
    ):
        return None
    board = chess.Board(state["your_fen"])
    king = board.king(board.turn)
    if (
        king is None or board.occupied.bit_count() != 2 or board.occupied_co[not board.turn]
        or board.kings & (chess.BB_BACKRANKS | chess.BB_FILE_A | chess.BB_FILE_H)
        or any(len(action) != 4 or action[:2] != chess.square_name(king) for action in rejected)
    ):
        return None
    move = chess.Move.from_uci(backup)
    origin, target = move.from_square, move.to_square
    if board.piece_type_at(origin) != chess.ROOK or not board.is_pseudo_legal(move):
        return None
    # With the rook diagonally adjacent, a lone enemy king cannot
    # attack both intervening corners. Another defender must be active.
    refused_squares = {action[2:] for action in rejected}
    corners = chess.BB_KING_ATTACKS[king] & chess.BB_KING_ATTACKS[origin]
    if (
        chess.square_distance(king, origin) != 1 or corners.bit_count() != 2
        or not corners & chess.BB_SQUARES[target]
        or any(chess.square_name(sq) not in refused_squares for sq in chess.scan_forward(corners))
    ):
        return None
    beyond = 2 * target - origin
    if not 0 <= beyond < 64 or chess.square_distance(king, beyond) != 1:
        return None
    probe = backup[:2] + chess.square_name(beyond)
    if probe not in attempts or probe[2:] in refused_squares:
        return None
    # Keep the backup if it could mate. Clear lines give our maximum
    # coverage. Each other enemy piece could block one more flight.
    board.push(move)
    attacks = board.attacks_mask(target)
    covered = board.occupied | chess.BB_KING_ATTACKS[king]
    for square in chess.scan_forward(attacks & ~covered):
        if (chess.BB_KING_ATTACKS[square] & ~(covered | attacks)).bit_count() < remaining:
            return None
    return probe


def _checking_line(state: dict) -> list[dict]:
    """A noncapturing check and, at most, one subsequent quiet turn."""
    last = _last_own_move(state)
    moves = [last]
    if last.get("message") == "Move attempt — Move complete":
        prior = {
            **state, "move_number": state["move_number"] - 2,
            "referee_turns": [row for row in state["referee_turns"][-3:] if row["turn"] < full_move_number(state)],
        }
        if last_opponent_move(prior) != "Opponent move — Move complete":
            return []
        moves.insert(0, _last_own_move(prior))
    if "check" not in moves[0].get("message", "").lower():
        return []
    if any(m.get("kind") != "move" or not MOVE_ATTEMPT.fullmatch(m.get("move_uci", "")) for m in moves):
        return []
    return moves


def _king_steps(
    board: chess.Board, moves: list[dict], pawn: int | None = None, *, other_defender: bool = True,
) -> dict[int, chess.Board]:
    """Rewind the visible moves, then trace replies consistent with the announcements."""
    if pawn is not None:
        board = board.copy(stack=False)
        board.set_piece_at(pawn, chess.Piece(chess.PAWN, not board.turn))
    history = []
    for item in reversed(moves):
        move = chess.Move.from_uci(item["move_uci"])
        before = board.copy(stack=False)
        piece = before.remove_piece_at(move.to_square)
        path = chess.between(move.from_square, move.to_square)
        if not piece or before.piece_at(move.from_square) or board.is_check() or path & board.occupied or (
            piece.piece_type == chess.KING and chess.square_distance(move.from_square, move.to_square) > 1
        ):
            return {}
        before.set_piece_at(move.from_square, chess.Piece(chess.PAWN, board.turn) if move.promotion else piece)
        history.append((before, board, item["message"], path))
        board = before

    replies = chess.BB_ALL
    for before, board, message, path in reversed(history):
        origins = replies & ~(before.occupied | board.occupied | path)
        replies = 0
        for origin in chess.scan_forward(origins):
            if not before.is_attacked_by(board.turn, origin) and _matches_check(board, origin, message):
                replies |= chess.BB_KING_ATTACKS[origin]
                # After a quiet move a different defender may have moved.
                if other_defender and "check" not in message.lower():
                    replies |= chess.BB_SQUARES[origin]
    positions = {}
    for square in chess.scan_forward(replies & ~board.occupied):
        if not board.is_attacked_by(board.turn, square):
            position = board.copy(stack=False)
            position.set_piece_at(square, chess.Piece(chess.KING, not board.turn))
            positions[square] = position
    return positions


def _mating_candidates(
    board: chess.Board, positions: dict[int, chess.Board], attempts: list[str],
    blocks: dict[int, dict[int, chess.Board]],
) -> list[dict]:
    """Compare mating nets, excluding any that offer a major to the projected king."""
    hints = []
    for action in attempts:
        if action == "ask_any":
            continue
        move = chess.Move.from_uci(action)
        mates, draws = [], []
        blocked_mates, blocked_draws = {}, {}
        checks = 0
        for square, position in positions.items():
            if not position.is_legal(move):
                continue
            position.push(move)
            check = position.is_check()
            checks += check
            replies = position.generate_legal_moves()
            reply = next(replies, None)
            if reply is None:
                (mates if check else draws).append(chess.square_name(square))
            elif reply.to_square in blocks and next(replies, None) is None:
                # A refused push might mark the only flight. Replay the move
                # with a pawn there, including the pawn's own legal replies.
                alternate = blocks[reply.to_square].get(square)
                if alternate is not None and alternate.is_legal(move):
                    alternate.push(move)
                    if not any(alternate.legal_moves):
                        result = blocked_mates if alternate.is_check() else blocked_draws
                        result[chess.square_name(square)] = chess.square_name(reply.to_square)
                    alternate.pop()
            exposed = any(
                position.piece_type_at(reply.to_square) in (chess.ROOK, chess.QUEEN)
                for reply in position.generate_legal_captures()
            )
            position.pop()
            if exposed:
                break
        else:
            if mates or blocked_mates:
                # Support on the visible board can still be blocked by a hidden piece.
                board.push(move)
                covered = board.is_attacked_by(not board.turn, move.to_square)
                board.pop()
                hint = {
                    "attempt": action, "mates_on": mates, "stalemates_on": draws,
                    "supported": covered, "checks": checks,
                }
                if blocked_mates:
                    hint["mate_if_blocked"] = blocked_mates
                if blocked_draws:
                    hint["stalemate_if_blocked"] = blocked_draws
                hints.append(hint)
    hints.sort(key=lambda h: (
        -len(h["mates_on"]) - len(h.get("mate_if_blocked", {})),
        len(h["stalemates_on"]), not h["supported"], -h["checks"], -len(h["mates_on"]),
    ))
    return hints


def connected_major_attacks(state: dict, attempts: list[str]) -> dict:
    """Suggest a partner's attack after a quiet slide, without changing fallback."""
    opponent = "black" if state["your_color"] == "white" else "white"
    if (
        state["rule_variant"] in {"rand", "crazykrieg"}
        or state["material_summary"][opponent].get("pieces_remaining") not in (2, 3, 4)
        or last_opponent_move(state) != "Opponent move — Move complete"
    ):
        return {}
    last = _last_own_move(state)
    action = last.get("move_uci", "")
    if (
        last.get("kind") != "move" or last.get("message") != "Move attempt — Move complete"
        or not MOVE_ATTEMPT.fullmatch(action) or len(action) != 4
    ):
        return {}
    board = chess.Board(state["your_fen"])
    king = board.king(board.turn)
    target = chess.parse_square(action[2:])
    if (
        king is None or board.occupied_co[not board.turn]
        or board.piece_type_at(target) not in (chess.ROOK, chess.QUEEN)
    ):
        return {}
    partners = board.attackers_mask(board.turn, target) & (board.queens | board.rooks)
    # Avoid moving a piece that directly covers our king at the edge.
    if chess.BB_SQUARES[king] & (chess.BB_BACKRANKS | chess.BB_FILE_A | chess.BB_FILE_H):
        partners &= ~board.attackers_mask(board.turn, king)
    if not partners:
        return {}
    origins = {chess.square_name(sq) for sq in chess.scan_forward(partners)}
    choices = [move for move in attempts if move[:2] in origins]
    if not choices:
        return {}
    positions = _king_steps(board, [last])
    ideas = []
    covered = set()
    for hint in _mating_candidates(board, positions, choices, {}):
        # Without a check to locate the king, require multiple mating
        # squares. An unsupported slide should have no intervening square.
        move = chess.Move.from_uci(hint["attempt"])
        if not hint["supported"] and chess.between(move.from_square, move.to_square):
            continue
        if len(hint["mates_on"]) < 2 or covered.issuperset(hint["mates_on"]):
            continue
        ideas.append(hint)
        covered.update(hint["mates_on"])
        if len(ideas) == 3:
            break
    if not ideas:
        return {}
    return {
        "last_slide": action,
        "assumption": (
            "Before reversing this slide, compare attacks by its partner. "
            "These assume clear lines after two quiet moves. The king could be elsewhere. "
            "Hidden defenders can block, capture or give mate."
        ),
        "king_destinations_tested": len(positions),
        "moves": ideas,
    }


def mating_followups(state: dict, attempts: list[str]) -> dict:
    """Conditional mates if the king stepped away and other enemy pieces stay out of play."""
    opponent = "black" if state["your_color"] == "white" else "white"
    if (
        state["rule_variant"] in {"rand", "crazykrieg"}
        or state["material_summary"][opponent].get("pieces_remaining") not in (2, 3)
        or last_opponent_move(state) != "Opponent move — Move complete"
    ):
        return {}
    moves = _checking_line(state)
    if not moves:
        return {}
    board = chess.Board(state["your_fen"])
    if not board.kings or not (board.queens or board.rooks) or board.occupied_co[not board.turn]:
        return {}

    positions = _king_steps(board, moves)
    blocks = {}
    double_push = False
    if board.pawns and positions:
        # A stationary pawn leaves only the king to move unless there
        # is a third piece that could have made the quiet reply.
        other_defender = state["material_summary"][opponent]["pieces_remaining"] == 3
        for target, push in _refused_pushes(state, board, include_double=True).items():
            if not chess.BB_SQUARES[target] & chess.BB_BACKRANKS:
                double_push |= chess.parse_square(push[2:4]) != target
                blocks[target] = _king_steps(board, moves, target, other_defender=other_defender)

    hints = _mating_candidates(board, positions, attempts, blocks)
    if not hints:
        return {}
    assumption = "If the king moved and other enemy pieces do not interfere. Hidden defenses can change the result."
    if len(moves) == 2:
        assumption = (
            "If the king escaped the previous check, then stayed or took one more step on clear lines."
            " Hidden defenses can change the result."
        )
    if any("mate_if_blocked" in h or "stalemate_if_blocked" in h for h in hints[:3]):
        assumption += (
            " In *_if_blocked, each king square maps to its only escape."
            " These outcomes require an enemy pawn there. A refused push suggests a blocker,"
            " but it could have moved or the push could have been pinned."
        )
        if double_push:
            assumption += " A double push could have been blocked on either square."
        assumption += " Avoid possible stalemate."
    result = {
        "assumption": assumption,
        "king_destinations_tested": len(positions),
        "moves": hints[:3],
    }
    if len(moves) == 2:
        result["quiet_turn_since_check"] = True
    return result


def blocked_pawn_warning(
    state: dict, attempts: list[str], *, deadline: float, now: Callable[[], float] = time.monotonic,
) -> dict:
    """Compare moves if an enemy pawn in front of ours cannot release a stalemate."""
    opponent = "black" if state["your_color"] == "white" else "white"
    material = state["material_summary"][opponent]
    if (
        state["rule_variant"] not in {"cincinnati", "wild16"}
        or material.get("pieces_remaining") != 2 or material.get("pawns_captured") != 7
        or last_opponent_move(state) != "Opponent move — Move complete"
        or ongoing_rejections(state) or now() >= deadline
    ):
        return {}
    message = _last_own_move(state).get("message")
    if not message or "check" in message.lower():
        return {}
    # Pawn captures on either turn contradict this stationary blockade.
    for side, number in ((opponent, state["move_number"] // 2), (state["your_color"], full_move_number(state))):
        notices = [entry.get("message") for row in state["referee_turns"][-2:] if row["turn"] == number
                   for entry in row[side] if entry.get("kind") == "status"]
        if notices != ["No pawn captures"]:
            return {}
    board = chess.Board(state["your_fen"])
    if not board.kings or not board.pawns or not (board.rooks | board.queens) or board.occupied_co[not board.turn]:
        return {}
    positions = []
    pawns = []
    for source in chess.scan_forward(board.pawns):
        if now() >= deadline:
            return {}
        square = source + (8 if board.turn else -8)
        if (
            not 8 <= square < 56 or board.piece_at(square)
            or chess.BB_PAWN_ATTACKS[not board.turn][square] & board.occupied
        ):
            continue
        # A stationary pawn needs a quiet king step. Keep only destinations
        # with an adjacent empty origin on the same unattacked board.
        layout = board.copy(stack=False)
        layout.set_piece_at(square, chess.Piece(chess.PAWN, not board.turn))
        safe = sum(chess.BB_SQUARES[k] for k in chess.SquareSet(~layout.occupied)
                   if not layout.is_attacked_by(board.turn, k))
        destinations = [k for k in chess.scan_forward(safe) if chess.BB_KING_ATTACKS[k] & safe]
        if destinations:
            pawns.append(chess.square_name(square))
        for king in destinations:
            position = layout.copy(stack=False)
            position.set_piece_at(king, chess.Piece(chess.KING, not board.turn))
            positions.append(position)
    if not positions:
        return {}

    risks, ideas = [], []
    for action in attempts:
        if len(action) != 4 or not MOVE_ATTEMPT.fullmatch(action):
            continue
        move = chess.Move.from_uci(action)
        mates = checks = 0
        draw = False
        safe_move = True
        for position in positions:
            if now() >= deadline:
                return {}
            if not position.is_legal(move):
                safe_move = False
                continue
            position.push(move)
            check = position.is_check()
            checks += check
            if not any(position.legal_moves):
                mates += check
                draw |= not check
            elif safe_move and not draw:
                # A different pawn line may open after our move.
                safe_move = not any(
                    reply.to_square == move.to_square or position.is_en_passant(reply)
                    or position.piece_type_at(reply.to_square) in (chess.ROOK, chess.QUEEN)
                    for reply in position.generate_legal_captures()
                )
            position.pop()
        if draw and not mates:
            risks.append(action)
        if mates and safe_move and not draw:
            ideas.append({"attempt": action, "mates": mates, "checks": checks})
    if not risks or not ideas or now() >= deadline:
        return {}
    ideas.sort(key=lambda item: (-item["mates"], -item["checks"]))
    return {
        "assumption": "If the king stepped and the other unit is a pawn blocked by ours."
                      " The risks can stalemate and never mate in these positions."
                      " If the pawn moved or promoted, even a flagged move could win.",
        "possible_pawn_squares": pawns, "positions_tested": len(positions),
        "stalemate_risks": risks, "alternatives": ideas[:3],
    }


def _locations(state: dict, board: chess.Board, previous: KingPlan | None) -> set[int]:
    # The opponent's last move must have ended off our pieces and attacks.
    empty = chess.SquareSet(~board.occupied)
    safe = {sq for sq in empty if not board.is_attacked_by(board.turn, sq)}
    ply = state["move_number"]
    if previous and previous.move_number == ply:
        return safe.intersection(previous.squares) or safe
    opponent = last_opponent_move(state)
    if "capture" in opponent.lower() and (match := SQUARE.search(opponent)):
        # With no other enemy piece left, only the king could have captured.
        return safe.intersection({chess.parse_square(match.group().lower())}) or safe

    # After a quiet king reply our layout still matches the instant of our
    # last check announcement. Advance each consistent origin by one square.
    last = _last_own_move(state).get("message")
    if not opponent or not last:
        return safe
    if previous and previous.move_number == ply - 2:
        empty &= previous.squares
    replies = 0
    for origin in empty:
        if _matches_check(board, origin, last):
            replies |= chess.BB_KING_ATTACKS[origin]
    return safe.intersection(chess.scan_forward(replies)) or safe


def _common_finish(
    positions: dict[int, chess.Board], move: chess.Move, deadline: float, now: Callable[[], float],
) -> bool:
    """Require the same mating move after every legal reply in every position."""
    common = None
    for position in positions.values():
        board = position.copy(stack=False)
        # Only the current attempt list can authorize castling. Never assume
        # a right for either step of a two-move proof.
        board.castling_rights = chess.BB_EMPTY
        if not board.is_legal(move):
            return False
        board.push(move)
        if board.is_stalemate():
            return False
        for reply in board.legal_moves:
            if now() >= deadline or board.is_capture(reply):
                return False
            board.push(reply)
            mates = set()
            candidates = board.legal_moves if common is None else common
            for finish in candidates:
                if now() >= deadline:
                    return False
                if common is not None and not board.is_legal(finish):
                    continue
                board.push(finish)
                if board.is_checkmate():
                    mates.add(finish)
                board.pop()
            if not mates:
                return False
            common = mates
            board.pop()
    # A first move can already mate in some of the tracked positions.
    return bool(common) and now() < deadline


def king_plan(
    state: dict, attempts: list[str], refused: set[str], previous: KingPlan | None,
    *, setup_until: float | None = None, now: Callable[[], float] = time.monotonic,
) -> KingPlan | None:
    """Screen every remaining move against each feasible king location."""
    if not bare_king_ending(state):
        return None
    board = chess.Board(state["your_fen"])
    if not board.kings or board.occupied_co[not board.turn]:
        return None
    # FEN metadata is stripped at projection. Only API-listed castling
    # attempts are considered, even when a home rook remains on the board.
    board.castling_rights = board.rooks & chess.BB_BACKRANKS
    positions = {}
    for square in _locations(state, board, previous):
        position = board.copy(stack=False)
        position.set_piece_at(square, chess.Piece(chess.KING, not board.turn))
        if not any(position.is_legal(chess.Move.from_uci(action)) for action in refused):
            positions[square] = position
    if not positions:
        return None

    # Keep room to maneuver under diffuse uncertainty. Only veto material
    # losses if all tracked locations fit in one king's 3-by-3 neighborhood.
    centers = chess.BB_ALL
    for square in positions:
        centers &= chess.BB_KING_ATTACKS[square] | chess.BB_SQUARES[square]

    scores = {}
    queen_captures = {}
    safe_coverage = set()
    protected_alternative = False
    exposed = set()
    compare_replies = (
        not refused and len(positions) > 1 and board.occupied.bit_count() == 2
        and bool(board.queens or board.rooks)
    )
    next_counts = {}
    for action in attempts:
        if action == "ask_any":
            continue  # There is no enemy unit a pawn can legally capture.
        move = chess.Move.from_uci(action)
        legal = set()
        destinations = {}
        mates = draws = losses = mobility = taken = 0
        for square, position in positions.items():
            if not position.is_legal(move):
                continue
            legal.add(square)
            position.push(move)
            replies = list(position.legal_moves)
            if compare_replies:
                # With only our major and king left, any check is a
                # single line check. The same notice can fit several
                # origins, and their king replies can overlap.
                checkers = position.checkers_mask()
                notice = _line_check(square, chess.lsb(checkers)) if checkers else "quiet"
                destinations.setdefault(notice, set()).update(reply.to_square for reply in replies)
            if move.promotion in (chess.BISHOP, chess.KNIGHT) and position.is_insufficient_material():
                draws += 1
            elif not replies:
                if position.is_check():
                    mates += 1
                else:
                    draws += 1
            mobility += len(replies)
            losses += any(position.piece_type_at(reply.to_square) in (chess.QUEEN, chess.ROOK) for reply in replies)
            if move.promotion == chess.QUEEN:
                taken += any(reply.to_square == move.to_square for reply in replies)
            position.pop()
        if legal:
            if not draws:
                safe_coverage.update(legal)
                if not losses and legal == positions.keys():
                    protected_alternative = True
            if losses and not mates and not move.promotion:
                exposed.add(action)
            scores[action] = (-draws, mates, -losses, len(legal), -mobility)
            if move.promotion == chess.QUEEN:
                queen_captures[action] = taken
            if destinations and not (draws or mates or losses) and legal == positions.keys():
                next_counts[action] = {notice: len(squares) for notice, squares in destinations.items()}
    if not scores:
        return None

    # A refusal is harmless. An immediate draw is irreversible. Remove
    # risky moves only if safer moves cover every remaining possibility.
    ranked = sorted(scores, key=scores.get, reverse=True)
    if safe_coverage == positions.keys():
        ranked = [action for action in ranked if scores[action][0] == 0]
    # The same alternative must work everywhere. Preserve potential mates
    # and promotions, including when other actions have already been refused.
    if centers and protected_alternative:
        ranked = [action for action in ranked if action not in exposed]
    forced = [action for action in ranked if scores[action][1] == len(positions)]
    squares = frozenset(positions)
    if forced:
        return KingPlan(state["move_number"], squares, forced, 1)

    if setup_until is not None and not refused and len(positions) <= 4:
        # Bound the extra search and retain an immediate mating chance if one exists.
        deadline = min(setup_until, now() + 0.05)
        possible_mate = any(scores[action][1] for action in ranked)
        for action in ranked:
            if now() >= deadline:
                break
            draws, mates, losses, legal, _ = scores[action]
            if draws or losses or legal != len(positions) or (possible_mate and not mates):
                continue
            if _common_finish(positions, chess.Move.from_uci(action), deadline, now):
                return KingPlan(state["move_number"], squares, [action], 2)
    first = ranked[0]
    if first in next_counts and min(next_counts[first].values()) >= len(positions):
        # Prefer a smaller worst case only when the current choice
        # cannot narrow the set under any possible announcement.
        best = min((a for a in ranked if a in next_counts), key=lambda a: max(next_counts[a].values()))
        if max(next_counts[best].values()) < len(positions):
            ranked.remove(best)
            ranked.insert(0, best)
            comparison = {
                "possible_after_reply": {best: next_counts[best], first: next_counts[first]},
                "total_king_replies": {a: -scores[a][4] for a in (best, first)},
                "note": "Possible king squares after each announcement and a reply. Fewer locations can still"
                        " leave the king more legal moves.",
            }
            return KingPlan(state["move_number"], squares, ranked, None, reply_comparison=comparison)

    # A promoted bishop is just as capturable as a queen on the same
    # square, even though taking it does not count as a major loss.
    # The queen covers every bishop line. Check for stalemate before
    # using the extra control and keep the model's alternatives available.
    if len(first) == 5 and first.endswith("b"):
        queen = first[:4] + "q"
        if queen in ranked and not scores[queen][0] and queen_captures[queen] < scores[queen][3]:
            ranked.remove(queen)
            ranked.insert(0, queen)
            comparison = {
                "legal_locations": scores[queen][3],
                "king_can_take_either": queen_captures[queen],
                "total_king_replies": {queen: -scores[queen][4], first: -scores[first][4]},
                "note": "Both promotions can be taken from the same locations. The queen covers every bishop line"
                        " without stalemate. These counts span possible king locations.",
            }
            return KingPlan(state["move_number"], squares, ranked, None, comparison)
    return KingPlan(state["move_number"], squares, ranked, None)
