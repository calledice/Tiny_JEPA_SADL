"""
SnakeWorld: the main Tiny-JEPA-SADL environment (pure numpy, zero deps).

Rules (fixed-apple Snake):
- 32x32 grayscale canvas; the playfield is a ``grid x grid`` board with
  ``grid`` in {4, 8, 16, 32} (32 must be divisible by ``grid``).
- Actions: 0=up, 1=down, 2=left, 3=right (absolute directions).  A reversal
  of the current heading is ignored (the snake keeps moving forward).
- The initial snake has length 3 at the board centre heading right.
- ALL apples are generated once at reset (``n_apples`` distinct free cells,
  drawn from the episode RNG, or passed explicitly via ``apples=``).  They
  are fixed for the whole episode: eating one removes it and NEVER respawns.
- The episode ends when every generated apple has been eaten
  (``done_reason == "all_apples"``, +1 reward per apple), or on a wall/self
  collision (``done_reason in {"wall", "self"}``, reward -1).  After the
  episode has ended, ``step`` is a no-op returning reward 0 and the same
  frame.
- ``shaped`` is +1.0 on eat, -1.0 on death, and otherwise the clipped
  potential ``clip(0.2 * (d_before - d_after), -0.2, 0.2)`` where ``d`` is
  the Manhattan cell distance from the head to the nearest remaining apple.
- Rendering: solid (cell-1)x(cell-1) blocks with a 1px dark gap, background
  0.0, body 0.5, apple 0.8, head 1.0.

``collect_episodes`` returns OrbyWorld-compatible batch keys
(``frames, actions, rewards, shaped, pellet, agentxy``) plus ``valid``
(N,T) bool (True only for real transitions) and state labels for linear
probes (``head_rc, dir_rc, length, nearest_apple_rc, apples_left``).  Episodes are variable length,
so after termination the remaining steps are padded by repeating the final
frame/coordinates, with action 0 and zero reward; ``valid`` marks them so
the trainer never samples padded transitions.
"""

from collections import deque

import numpy as np

CANVAS = 32
N_ACTIONS = 4
ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # up, down, left, right (r, c)
DEFAULT_GRID = 8
DEFAULT_APPLES = 5
INIT_LENGTH = 3
EAT_REWARD = 1.0
DEATH_REWARD = -1.0
SHAPED_STEP = 0.2
HEAD_VAL = 1.0
BODY_VAL = 0.5
APPLE_VAL = 0.8


class SnakeWorld:
    """Fixed-apple Snake on a grid rendered to a 32x32 float32 frame.

    Parameters
    ----------
    seed : int or None
        Seeds the episode RNG used to place apples at reset.
    grid : int
        Board side length; must divide 32 (4, 8, 16 or 32).
    n_apples : int
        Number of apples generated once per episode (no respawn).
    apples : iterable of (row, col) or None
        Optional explicit apple layout for the first reset; if None the
        apples are sampled uniformly without replacement from free cells.
    """

    def __init__(self, seed=None, grid=DEFAULT_GRID, n_apples=DEFAULT_APPLES,
                 apples=None):
        grid = int(grid)
        if grid < 3 or CANVAS % grid != 0:
            raise ValueError("grid must be >= 3 and divide 32 (4, 8, 16, 32)")
        self.grid = grid
        self.cell = CANVAS // grid
        self.n_actions = N_ACTIONS
        self.n_apples = int(n_apples)
        self.rng = np.random.default_rng(seed)
        self.reset(apples=apples)

    # ------------------------------------------------------------------ reset
    def reset(self, apples=None):
        g = self.grid
        r0, c0 = g // 2, g // 2
        if c0 - (INIT_LENGTH - 1) < 0:
            raise ValueError("grid too small for the initial snake body")
        self.body = [(r0, c0 - i) for i in range(INIT_LENGTH)]  # head .. tail
        self.direction = (0, 1)  # right
        if apples is not None:
            parsed = [(int(r), int(c)) for r, c in apples]
            if len(set(parsed)) != len(parsed):
                raise ValueError("apples must be distinct cells")
            for r, c in parsed:
                if not (0 <= r < g and 0 <= c < g):
                    raise ValueError(f"apple {(r, c)} out of bounds")
                if (r, c) in self.body:
                    raise ValueError(f"apple {(r, c)} overlaps the snake")
            self.apples = sorted(parsed)
        else:
            n = int(self.n_apples)
            free = [(r, c) for r in range(g) for c in range(g)
                    if (r, c) not in self.body]
            if n < 1 or n > len(free):
                raise ValueError(
                    f"n_apples must be in [1, {len(free)}] for grid={g}")
            pick = self.rng.choice(len(free), size=n, replace=False)
            self.apples = sorted(free[int(i)] for i in pick)
        self.done = False
        self.done_reason = None
        self.steps = 0
        self.apples_eaten = 0
        self.last_shaped = 0.0
        self.last_reward = 0.0
        return self.render()

    # ---------------------------------------------------------------- helpers
    @property
    def head(self):
        return self.body[0]

    @property
    def length(self):
        return len(self.body)

    def _center(self, r, c):
        return np.array([(c + 0.5) * self.cell, (r + 0.5) * self.cell],
                        dtype=np.float64)

    @property
    def agent(self):
        """Head centre in pixel coords (x, y), matching OrbyWorld."""
        r, c = self.head
        return self._center(r, c)

    @property
    def apple_xy(self):
        """Nearest remaining apple centre (x, y), or None if none left."""
        cell = self._nearest_apple_cell()
        if cell is None:
            return None
        return self._center(*cell)

    @property
    def pellet(self):
        """OrbyWorld-compatible target: nearest apple, else the head cell."""
        xy = self.apple_xy
        return self.agent if xy is None else xy

    def _nearest_apple_cell(self, cell=None):
        if not self.apples:
            return None
        r, c = self.head if cell is None else cell
        return min(self.apples, key=lambda p: (abs(p[0] - r) + abs(p[1] - c),
                                               p[0], p[1]))

    def state_vector(self):
        g = self.grid
        out = [g, self.head[0], self.head[1], self.direction[0],
               self.direction[1], self.length, self.apples_eaten,
               int(self.done)]
        out += [int(self.done_reason == k)
                for k in ("all_apples", "wall", "self")]
        out += [int(v) for rc in self.body for v in rc]
        out.append(len(self.apples))
        out += [int(v) for rc in self.apples for v in rc]
        return out

    # ----------------------------------------------------------------- render
    def render(self):
        arr = np.zeros((CANVAS, CANVAS), dtype=np.float32)
        cell = self.cell
        inner = max(1, cell - 1)
        for r, c in self.body:
            arr[r * cell:r * cell + inner, c * cell:c * cell + inner] = BODY_VAL
        for r, c in self.apples:
            arr[r * cell:r * cell + inner, c * cell:c * cell + inner] = \
                APPLE_VAL
        hr, hc = self.head
        arr[hr * cell:hr * cell + inner, hc * cell:hc * cell + inner] = HEAD_VAL
        return arr

    # ------------------------------------------------------------------- step
    def step(self, action):
        a = int(action)
        if not 0 <= a < N_ACTIONS:
            raise ValueError(f"action must be in [0, {N_ACTIONS}), got {a}")
        if self.done:
            self.last_shaped = 0.0
            self.last_reward = 0.0
            return self.render(), 0.0
        dr, dc = ACTIONS[a]
        hd = self.direction
        if (dr, dc) == (-hd[0], -hd[1]):
            # Reversal is ignored: keep heading forward.
            dr, dc = hd
        hr, hc = self.head
        nr, nc = hr + dr, hc + dc
        self.steps += 1
        if not (0 <= nr < self.grid and 0 <= nc < self.grid):
            self._die("wall")
            return self.render(), DEATH_REWARD
        if (nr, nc) in self.body[:-1]:  # tail cell vacates, so not a collision
            self._die("self")
            return self.render(), DEATH_REWARD

        nearest_before = self._nearest_apple_cell()
        d_before = (abs(nearest_before[0] - hr) + abs(nearest_before[1] - hc)
                    if nearest_before is not None else 0)
        eating = (nr, nc) in self.apples
        if eating:
            self.apples.remove((nr, nc))
            self.apples_eaten += 1
            self.body = [(nr, nc)] + self.body
            reward, shaped = EAT_REWARD, 1.0
            if not self.apples:
                self.done = True
                self.done_reason = "all_apples"
        else:
            self.body = [(nr, nc)] + self.body[:-1]
            nearest_after = self._nearest_apple_cell()
            d_after = (abs(nearest_after[0] - nr)
                       + abs(nearest_after[1] - nc)
                       if nearest_after is not None else 0)
            reward = 0.0
            shaped = float(np.clip(SHAPED_STEP * (d_before - d_after),
                                   -SHAPED_STEP, SHAPED_STEP))
        self.direction = (dr, dc)
        self.last_shaped = float(shaped)
        self.last_reward = float(reward)
        return self.render(), reward

    def _die(self, reason):
        self.done = True
        self.done_reason = reason
        self.last_shaped = DEATH_REWARD
        self.last_reward = DEATH_REWARD


def greedy_action(world):
    """Shortest-path action to the nearest reachable apple (BFS).

    Avoids walls, the snake body (the vacating tail cell is treated as
    free) and immediate reversal.  If no apple is reachable, returns a safe
    move when one exists, otherwise the current heading.
    """
    if world.done or not world.apples:
        return 0
    g = world.grid
    hr, hc = world.head
    hd = world.direction
    obstacles = set(world.body[:-1])
    apple_set = set(world.apples)
    starts = []
    seen = set(obstacles)
    seen.add((hr, hc))
    for a, (dr, dc) in enumerate(ACTIONS):
        if (dr, dc) == (-hd[0], -hd[1]):
            continue
        nr, nc = hr + dr, hc + dc
        pos = (nr, nc)
        if not (0 <= nr < g and 0 <= nc < g) or pos in obstacles:
            continue
        if pos in apple_set:
            return a
        if pos not in seen:
            seen.add(pos)
            starts.append((a, pos))
    q = deque(starts)
    while q:
        a, (r, c) = q.popleft()
        for dr, dc in ACTIONS:
            nr, nc = r + dr, c + dc
            pos = (nr, nc)
            if not (0 <= nr < g and 0 <= nc < g) or pos in seen:
                continue
            if pos in apple_set:
                return a
            seen.add(pos)
            q.append((a, pos))
    if starts:
        return int(starts[0][0])
    dr, dc = hd
    for a, d in enumerate(ACTIONS):
        if d == (dr, dc):
            return a
    return 0


def collect_episodes(n_episodes, ep_len, seed=0, greedy_prob=0.65,
                     grid=DEFAULT_GRID, n_apples=DEFAULT_APPLES):
    """Roll out fixed-apple Snake episodes with a mixed greedy/random policy.

    Episodes terminate early on death or once all generated apples are eaten
    and are padded to ``ep_len``; ``valid`` (N, ep_len) is True only for
    real transitions.  Returned keys ``frames, actions, rewards, shaped,
    pellet, agentxy`` mirror ``_orby.collect_episodes``; ``pellet_xy`` and
    ``agent_xy`` are aliases of ``pellet`` / ``agentxy`` for
    ``train_on_data``.
    """
    rng = np.random.default_rng(seed)
    N, T = int(n_episodes), int(ep_len)
    frames = np.zeros((N, T + 1, CANVAS, CANVAS), dtype=np.float32)
    actions = np.zeros((N, T), dtype=np.int64)
    rewards = np.zeros((N, T), dtype=np.float32)
    shaped = np.zeros((N, T), dtype=np.float32)
    pellet = np.zeros((N, T + 1, 2), dtype=np.float32)
    agentxy = np.zeros((N, T + 1, 2), dtype=np.float32)
    valid = np.zeros((N, T), dtype=bool)
    head_rc = np.zeros((N, T + 1, 2), dtype=np.int16)
    dir_rc = np.zeros((N, T + 1, 2), dtype=np.int8)
    length_arr = np.zeros((N, T + 1), dtype=np.int16)
    nearest_apple_rc = np.full((N, T + 1, 2), -1, dtype=np.int16)
    apples_left_arr = np.zeros((N, T + 1), dtype=np.int16)
    lengths = np.zeros(N, dtype=np.int64)
    apples_eaten = np.zeros(N, dtype=np.int64)
    success = np.zeros(N, dtype=bool)
    death_wall = np.zeros(N, dtype=bool)
    death_self = np.zeros(N, dtype=bool)
    for ep in range(N):
        w = SnakeWorld(seed=int(rng.integers(1_000_000_000)), grid=grid,
                       n_apples=n_apples)
        frames[ep, 0] = w.render()
        agentxy[ep, 0] = w.agent
        pellet[ep, 0] = w.pellet

        def _record(k):
            head_rc[ep, k] = w.head
            dir_rc[ep, k] = w.direction
            length_arr[ep, k] = w.length
            na = w._nearest_apple_cell()
            nearest_apple_rc[ep, k] = (-1, -1) if na is None else na
            apples_left_arr[ep, k] = len(w.apples)

        _record(0)
        t = 0
        while t < T and not w.done:
            if rng.random() < greedy_prob:
                a = greedy_action(w)
            else:
                a = int(rng.integers(N_ACTIONS))
            _, rew = w.step(a)
            actions[ep, t] = a
            rewards[ep, t] = rew
            shaped[ep, t] = w.last_shaped
            valid[ep, t] = True
            frames[ep, t + 1] = w.render()
            agentxy[ep, t + 1] = w.agent
            pellet[ep, t + 1] = w.pellet
            t += 1
            _record(t)
        lengths[ep] = t
        apples_eaten[ep] = w.apples_eaten
        success[ep] = w.done_reason == "all_apples"
        death_wall[ep] = w.done_reason == "wall"
        death_self[ep] = w.done_reason == "self"
        for k in range(t + 1, T + 1):
            frames[ep, k] = frames[ep, t]
            agentxy[ep, k] = agentxy[ep, t]
            pellet[ep, k] = pellet[ep, t]
            head_rc[ep, k] = head_rc[ep, t]
            dir_rc[ep, k] = dir_rc[ep, t]
            length_arr[ep, k] = length_arr[ep, t]
            nearest_apple_rc[ep, k] = nearest_apple_rc[ep, t]
            apples_left_arr[ep, k] = apples_left_arr[ep, t]
    return {
        "frames": frames,
        "actions": actions,
        "rewards": rewards,
        "shaped": shaped,
        "pellet": pellet,
        "agentxy": agentxy,
        "pellet_xy": pellet,
        "agent_xy": agentxy,
        "valid": valid,
        "head_rc": head_rc,
        "dir_rc": dir_rc,
        "length": length_arr,
        "nearest_apple_rc": nearest_apple_rc,
        "apples_left": apples_left_arr,
        "lengths": lengths,
        "apples_eaten": apples_eaten,
        "success": success,
        "death_wall": death_wall,
        "death_self": death_self,
        "grid": int(grid),
        "n_apples": int(n_apples),
        "n_actions": N_ACTIONS,
    }


if __name__ == "__main__":
    # Small visual/behavioural sanity print (no deps).
    w = SnakeWorld(seed=42)
    print("apples:", w.apples, "body:", w.body)
    print("frame_sum:", round(float(w.render().sum()), 4))
    for t in range(40):
        if w.done:
            break
        a = greedy_action(w)
        fr, rew = w.step(a)
        if rew != 0.0:
            print(f"step{t} a={a} reward={rew} len={w.length} "
                  f"apples_left={len(w.apples)} done={w.done_reason}")
    print("final:", w.state_vector()[:10])
