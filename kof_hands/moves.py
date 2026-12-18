"""招式表加载与解析。

优先读服务器交付的 models/seq/moves.yaml；没有就用下面这份（CODEX_TASK.md 2.2 的原表）。
hand 是用户手上做的简化序列，game 是注入游戏的完整序列（小键盘数字，面朝右）。
"""

import os
from dataclasses import dataclass, field

import yaml

ARROW_TO_DIR = {"←": "L", "→": "R", "↑": "U", "↓": "D"}
CHARGE_HOLD_S = 0.4

# name -> (hand, game)，索引 1..10，0 是 none
DEFAULT_MOVES = {
    1: {"name": "qcf", "hand": "↓→", "game": "236"},
    2: {"name": "dp", "hand": "→↓→", "game": "623"},
    3: {"name": "qcb", "hand": "↓←", "game": "214"},
    4: {"name": "hcf", "hand": "←↓→", "game": "41236"},
    5: {"name": "hcb", "hand": "→↓←", "game": "63214"},
    6: {"name": "dqcf", "hand": "↓→↓→", "game": "236236"},
    7: {"name": "qcf_hcb", "hand": "↓→←", "game": "2363214"},
    8: {"name": "qcb_hcf", "hand": "↓←→", "game": "2141236"},
    9: {"name": "charge_bf", "hand": "[←]→", "game": "[4]6"},
    10: {"name": "charge_du", "hand": "[↓]↑", "game": "[2]8"},
}

# 面朝左时 game 序列左右镜像
MIRROR_DIGIT = {1: 3, 3: 1, 4: 6, 6: 4, 7: 9, 9: 7, 2: 2, 5: 5, 8: 8}


@dataclass
class Move:
    idx: int
    name: str
    hand: str
    game: str
    charge: bool = False
    # 手上序列：[(方向, 是否蓄力段)]，蓄力段要求按住 >= CHARGE_HOLD_S
    hand_tokens: list = field(default_factory=list)
    # 注入游戏的序列：[(小键盘数字, 是否蓄力段)]
    game_tokens: list = field(default_factory=list)

    def game_digits(self, facing_left=False, skip_charge=True):
        """要发给游戏的数字序列。蓄力招只补发蓄力之后的部分。"""
        out = []
        for digit, is_charge in self.game_tokens:
            if is_charge and skip_charge:
                continue
            out.append(MIRROR_DIGIT[digit] if facing_left else digit)
        return out

    def hand_dirs(self):
        return [d for d, _ in self.hand_tokens]


def _parse_hand(hand):
    tokens = []
    i = 0
    while i < len(hand):
        ch = hand[i]
        if ch == "[":
            j = hand.index("]", i)
            tokens.append((ARROW_TO_DIR[hand[i + 1]], True))
            i = j + 1
        elif ch in ARROW_TO_DIR:
            tokens.append((ARROW_TO_DIR[ch], False))
            i += 1
        else:
            raise ValueError(f"无法解析 hand 序列: {hand!r}")
    return tokens


def _parse_game(game):
    tokens = []
    i = 0
    while i < len(game):
        ch = game[i]
        if ch == "[":
            j = game.index("]", i)
            tokens.append((int(game[i + 1]), True))
            i = j + 1
        elif ch.isdigit():
            tokens.append((int(ch), False))
            i += 1
        else:
            raise ValueError(f"无法解析 game 序列: {game!r}")
    return tokens


def _build(raw):
    moves = {0: Move(0, "none", "", "", False, [], [])}
    for idx, item in raw.items():
        idx = int(idx)
        if idx == 0 or item is None:
            continue
        hand, game = str(item["hand"]), str(item["game"])
        hand_tokens = _parse_hand(hand)
        moves[idx] = Move(
            idx=idx,
            name=str(item["name"]),
            hand=hand,
            game=game,
            charge=any(c for _, c in hand_tokens),
            hand_tokens=hand_tokens,
            game_tokens=_parse_game(game),
        )
    return moves


def load_moves(path=None):
    """返回 {idx: Move} 和数据来源说明。"""
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return _build(raw), path
    return _build(DEFAULT_MOVES), "built-in (CODEX_TASK.md 2.2)"


def prefix_related(moves):
    """返回 {短招式 idx: [更长的、以它的 hand 序列为前缀的招式 idx]}。"""
    out = {}
    for a in moves.values():
        if a.idx == 0:
            continue
        da = a.hand_dirs()
        longer = []
        for b in moves.values():
            if b.idx == 0 or b.idx == a.idx:
                continue
            db = b.hand_dirs()
            if len(db) > len(da) and db[: len(da)] == da:
                longer.append(b.idx)
        if longer:
            out[a.idx] = longer
    return out
