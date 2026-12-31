"""Deterministic-observation Snake with a fixed, non-respawning apple set.

Interpretation of the task specification
----------------------------------------
* The apple set is created once at ``reset``. Eating an apple removes it.
* No new apples are spawned during the episode.
* The episode terminates successfully when the last apple is eaten.
* Collision with a wall / the body terminates the episode as a failure.
* A fixed layout bank supplies the apple coordinates.  Each episode uses one
  layout; layout indices 0..7 are training layouts and 8..9 are held-out
  evaluation layouts by default.
"""

from __future__ import annotations

from collections import deque
import random
from dataclasses import dataclass
from typing import Iterable

import numpy as np

def _make_layouts(
    n_layouts: int = 120,
    n_apples: int = 4,
    grid: int = 10,
    seed: int = 20261230,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Deterministic bank of fixed apple layouts.

    The first 90 layouts are the training distribution and the last 30 are
    held out.  Each layout is a fixed set of four apples that never respawns.
    """
    rng = random.Random(seed)
    forbidden = {(5, 5), (5, 4), (5, 3)}
    cells = [(r, c) for r in range(grid) for c in range(grid) if (r, c) not in forbidden]
    seen: set[tuple[tuple[int, int], ...]] = set()
    layouts: list[tuple[tuple[int, int], ...]] = []
    while len(layouts) < n_layouts:
        apples = tuple(sorted(rng.sample(cells, n_apples)))
        if apples in seen:
            continue
        if any(abs(r - 5) + abs(c - 5) < 2 for r, c in apples):
            continue
        seen.add(apples)
        layouts.append(apples)
    return tuple(layouts)


LAYOUTS: tuple[tuple[tuple[int, int], ...], ...] = _make_layouts()


def sample_layout(rng, n_apples: int = 4, grid: int = 10) -> tuple[tuple[int, int], ...]:
    """Sample a fixed apple set for one episode (fixed at reset, no respawn)."""
    forbidden = {(grid // 2, grid // 2), (grid // 2, grid // 2 - 1), (grid // 2, grid // 2 - 2)}
    cells = [(r, c) for r in range(grid) for c in range(grid) if (r, c) not in forbidden]

    def draw() -> list[tuple[int, int]]:
        if hasattr(rng, "sample"):
            return list(rng.sample(cells, n_apples))
        idx = rng.choice(len(cells), size=n_apples, replace=False)
        return [cells[int(i)] for i in idx]

    while True:
        apples = tuple(sorted(draw()))
        if not any(abs(r - grid // 2) + abs(c - grid // 2) < 2 for r, c in apples):
            return apples

# action id -> (d_row, d_col)
ACTIONS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACTION_NAMES = ("up", "down", "left", "right")


@dataclass
class StepInfo:
    ate_apple: bool = False
    win: bool = False
    collision: bool = False
    apples_left: int = 0


class SnakeEnv:
    """Small, fast grid Snake environment.

    Observation is a 7-channel float32 tensor/array of shape (7, G, G):
    0 body, 1 head, 2 apple, 3..6 heading one-hot (up/down/left/right).
    """

    def __init__(
        self,
        grid_size: int = 10,
        apple_layout: Iterable[tuple[int, int]] | None = None,
        layout_id: int | None = None,
        max_steps: int = 300,
        step_penalty: float = -0.01,
        apple_reward: float = 1.0,
        win_bonus: float = 2.0,
        death_penalty: float = -1.0,
    ) -> None:
        self.grid_size = int(grid_size)
        self.layout_id = layout_id
        if apple_layout is None:
            layout_id = 0 if layout_id is None else layout_id
            apple_layout = LAYOUTS[layout_id % len(LAYOUTS)]
        self.apple_template = tuple((int(r), int(c)) for r, c in apple_layout)
        self.max_steps = int(max_steps)
        self.step_penalty = float(step_penalty)
        self.apple_reward = float(apple_reward)
        self.win_bonus = float(win_bonus)
        self.death_penalty = float(death_penalty)

        self.rng = random.Random(0)
        self.body: deque[tuple[int, int]] = deque()
        self.heading = 3  # right
        self.apples: set[tuple[int, int]] = set()
        self.steps = 0
        self.done = False
        self.win = False
        self.apples_eaten = 0

    # ------------------------------------------------------------------ #
    def seed(self, seed: int) -> None:
        self.rng.seed(int(seed))

    def reset(
        self,
        layout_id: int | None = None,
        apples: Iterable[tuple[int, int]] | None = None,
    ) -> np.ndarray:
        if apples is not None:
            self.apple_template = tuple((int(r), int(c)) for r, c in apples)
            self.layout_id = -1
        else:
            if layout_id is not None:
                self.layout_id = int(layout_id)
            if self.layout_id is None:
                self.layout_id = self.rng.randrange(len(LAYOUTS))
            self.apple_template = tuple(
                (int(r), int(c)) for r, c in LAYOUTS[self.layout_id % len(LAYOUTS)]
            )
        mid = self.grid_size // 2
        self.body = deque(((mid, mid), (mid, mid - 1), (mid, mid - 2)))
        self.heading = 3
        self.apples = set(self.apple_template)
        # Guard against a layout that overlaps the starting snake.
        self.apples -= set(self.body)
        self.steps = 0
        self.done = False
        self.win = False
        self.apples_eaten = 0
        return self.observation()

    # ------------------------------------------------------------------ #
    def observation(self) -> np.ndarray:
        g = self.grid_size
        obs = np.zeros((7, g, g), dtype=np.float32)
        for r, c in self.body:
            obs[0, r, c] = 1.0
        hr, hc = self.body[0]
        obs[1, hr, hc] = 1.0
        for r, c in self.apples:
            obs[2, r, c] = 1.0
        obs[3 + self.heading, :, :] = 1.0
        return obs

    # ------------------------------------------------------------------ #
    def _valid_moves(self) -> list[int]:
        hr, hc = self.body[0]
        reverse = {0: 1, 1: 0, 2: 3, 3: 2}
        moves: list[int] = []
        for a, (dr, dc) in enumerate(ACTIONS):
            if a == reverse[self.heading]:
                continue
            nr, nc = hr + dr, hc + dc
            if not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size):
                continue
            # Moving into the tail is safe if the snake is not growing.
            growing = (nr, nc) in self.apples
            occupied = set(self.body)
            if not growing:
                occupied.discard(self.body[-1])
            if (nr, nc) in occupied:
                continue
            moves.append(a)
        return moves

    def step(self, action: int):
        if self.done:
            raise RuntimeError("step() called on a terminal episode; call reset()")
        action = int(action)
        if action < 0 or action > 3:
            raise ValueError(f"invalid action {action}")

        reverse = {0: 1, 1: 0, 2: 3, 3: 2}
        if action == reverse[self.heading]:
            action = self.heading  # invalid reversal is a no-op turn

        self.heading = action
        dr, dc = ACTIONS[action]
        hr, hc = self.body[0]
        new_head = (hr + dr, hc + dc)
        self.steps += 1

        collision = not (
            0 <= new_head[0] < self.grid_size and 0 <= new_head[1] < self.grid_size
        )
        if not collision:
            growing = new_head in self.apples
            occupied = set(self.body)
            if not growing:
                occupied.discard(self.body[-1])
            collision = new_head in occupied

        if collision:
            self.done = True
            self.win = False
            return self.observation(), self.death_penalty, True, False, StepInfo(
                collision=True, apples_left=len(self.apples)
            )

        ate = new_head in self.apples
        self.body.appendleft(new_head)
        if ate:
            self.apples.remove(new_head)
            self.apples_eaten += 1
            reward = self.apple_reward
        else:
            self.body.pop()
            reward = self.step_penalty

        if not self.apples:
            self.done = True
            self.win = True
            reward += self.win_bonus
            return self.observation(), reward, True, False, StepInfo(
                ate_apple=ate, win=True, apples_left=0
            )

        truncated = self.steps >= self.max_steps
        if truncated:
            self.done = True
        return self.observation(), reward, False, truncated, StepInfo(
            ate_apple=ate, apples_left=len(self.apples)
        )

    # ------------------------------------------------------------------ #
    def bfs_policy(self) -> int:
        """Shortest-path policy to the nearest apple, avoiding the body."""
        hr, hc = self.body[0]
        g = self.grid_size
        body = set(self.body)
        body.discard(self.body[-1])

        best_path = None
        for apple in self.apples:
            q = deque([(hr, hc)])
            parent: dict[tuple[int, int], tuple[tuple[int, int], int] | None] = {
                (hr, hc): None
            }
            found = False
            while q:
                r, c = q.popleft()
                if (r, c) == apple:
                    found = True
                    break
                for a, (dr, dc) in enumerate(ACTIONS):
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < g and 0 <= nc < g):
                        continue
                    if (nr, nc) in body and (nr, nc) != apple:
                        continue
                    if (nr, nc) in parent:
                        continue
                    parent[(nr, nc)] = ((r, c), a)
                    q.append((nr, nc))
            if not found:
                continue
            path = []
            cur = apple
            while parent[cur] is not None:
                prev, a = parent[cur]
                path.append(a)
                cur = prev
            path.reverse()
            if best_path is None or len(path) < len(best_path):
                best_path = path
        if best_path:
            return best_path[0]

        valid = self._valid_moves()
        if not valid:
            return self.heading
        # No route: prefer the move with the most free neighbours.
        best_a, best_score = valid[0], -1e9
        for a in valid:
            dr, dc = ACTIONS[a]
            nr, nc = hr + dr, hc + dc
            score = 0
            for dr2, dc2 in ACTIONS:
                rr, cc = nr + dr2, nc + dc2
                if 0 <= rr < g and 0 <= cc < g and (rr, cc) not in body:
                    score += 1
            if score > best_score:
                best_a, best_score = a, score
        return best_a