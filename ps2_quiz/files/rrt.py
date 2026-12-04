from typing import List, Callable, Optional, Sequence

import numpy as np

from environment import State, ManipulatorEnv
from angle_util import angle_difference, angle_linspace


def wrapped_l1_distance(q1: np.ndarray, q2: np.ndarray,
                        weights: Optional[Sequence[float]] = None) -> float:
    """
    Weighted L1 distance in joint space with angle wrapping.

    distance = sum_i w_i * |wrap(q1_i - q2_i)|,   wrap to (-180, 180]

    :param q1: configuration, shape (4,), degrees
    :param q2: configuration, shape (4,), degrees
    :param weights: optional per-joint weights, shape (4,)
    """
    diffs = np.abs(np.array([angle_difference(a, b) for a, b in zip(q1, q2)]))
    if weights is not None:
        diffs = diffs * np.asarray(weights, dtype=float)
    return float(diffs.sum())


class RRTPlanner:

    def __init__(self,
                 env: ManipulatorEnv,
                 distance_fn: Optional[Callable] = None,
                 max_angle_step: float = 10.0,
                 goal_tolerance: float = 5.0,
                 max_iterations: int = 20000,
                 collision_resolution: float = 1.0,
                 goal_bias: float = 0.01,
                 weights: Optional[Sequence[float]] = None):
        """
        :param env: manipulator environment
        :param distance_fn: function distance_fn(state1, state2) -> float
        :param max_angle_step: max allowed step for each joint in degrees
        :param goal_tolerance: L1 distance (deg) at which the goal is considered reached
        :param max_iterations: RRT iteration budget
        :param collision_resolution: max angle change (deg) between two checked
                                     intermediate configurations of a segment
        :param goal_bias: probability of sampling the goal itself (L04 improvement)
        :param weights: optional joint weights for the default L1 distance
        """
        self._env = env
        self._weights = None if weights is None else np.asarray(weights, dtype=float)
        self._default_distance = distance_fn is None
        self._distance_fn = distance_fn if distance_fn is not None else (
            lambda s1, s2: wrapped_l1_distance(s1.angles, s2.angles, weights))
        self._max_angle_step = float(max_angle_step)
        self._goal_tolerance = float(goal_tolerance)
        self._max_iterations = int(max_iterations)
        self._collision_resolution = max(float(collision_resolution), 1e-3)
        self._goal_bias = float(goal_bias)

        self._nodes: List[State] = []
        self._parents: List[int] = []
        self._configs = np.empty((0, ManipulatorEnv.N_LINKS))

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _wrap(q: np.ndarray) -> np.ndarray:
        """Wrap angles to (-180, 180]."""
        q = (np.asarray(q, dtype=float) + 180.0) % 360.0 - 180.0
        q[q == -180.0] = 180.0
        return q

    def _steer(self, q_near: np.ndarray, q_rand: np.ndarray) -> np.ndarray:
        """One fixed-length step from q_near towards q_rand (per-joint clipped)."""
        delta = np.array([angle_difference(a, b) for a, b in zip(q_rand, q_near)])
        delta = np.clip(delta, -self._max_angle_step, self._max_angle_step)
        return self._wrap(q_near + delta)

    def _segment_is_free(self, q_from: np.ndarray, q_to: np.ndarray) -> bool:
        """
        Check the whole segment by discretizing it: collision-free endpoints do
        not imply a collision-free swept motion of the links.

        Number of steps is chosen so that no joint changes by more than
        ``collision_resolution`` degrees between consecutive checked states.
        """
        max_diff = float(np.max(np.abs(
            [angle_difference(a, b) for a, b in zip(q_to, q_from)])))
        n_steps = max(1, int(np.ceil(max_diff / self._collision_resolution)))
        # angle_linspace includes both endpoints, shapes: (n_steps + 1, 4)
        for q in angle_linspace(np.asarray(q_from), np.asarray(q_to), n_steps):
            if self._env.check_collision(State(self._wrap(q))):
                return False
        return True

    def _nearest_index(self, q_rand: np.ndarray) -> int:
        if self._default_distance:
            # vectorized wrapped L1 over the whole tree
            diffs = np.abs((self._configs - q_rand + 180.0) % 360.0 - 180.0)
            if self._weights is not None:
                diffs = diffs * self._weights
            return int(np.argmin(diffs.sum(axis=1)))
        dummy = State(self._wrap(q_rand))
        dists = [self._distance_fn(State(self._wrap(q)), dummy) for q in self._configs]
        return int(np.argmin(dists))

    def _goal_reached(self, q: np.ndarray, goal: State) -> bool:
        return wrapped_l1_distance(q, goal.angles) <= self._goal_tolerance

    def _reconstruct(self, index: int, goal: State) -> List[State]:
        path = []
        while index != -1:
            path.append(self._nodes[index])
            index = self._parents[index]
        path.reverse()
        # finish exactly at the requested goal configuration
        path.append(goal)
        return path

    # ------------------------------------------------------------------- main
    def plan(self,
             start_state: State,
             goal_state: State) -> List[State]:
        """
        Rapidly-exploring Random Tree.

        Returns a list of configurations [q_start, ..., q_goal] or an empty list
        if no solution was found within ``max_iterations``.
        """
        if self._env.check_collision(start_state):
            raise ValueError("Start configuration is in collision")

        self._nodes = [start_state]
        self._parents = [-1]
        self._configs = np.array([self._wrap(start_state.angles)])

        for _ in range(self._max_iterations):
            # L04 improvement: occasionally sample the goal (sequence stays dense)
            if np.random.rand() < self._goal_bias:
                q_rand = self._wrap(goal_state.angles)
            else:
                q_rand = self._wrap(np.random.uniform(-180.0, 180.0, ManipulatorEnv.N_LINKS))

            near_idx = self._nearest_index(q_rand)
            q_near = self._configs[near_idx]
            q_new = self._steer(q_near, q_rand)

            # valid configuration AND valid swept segment
            if self._segment_is_free(q_near, q_new):
                self._nodes.append(State(q_new))
                self._parents.append(near_idx)
                self._configs = np.vstack([self._configs, q_new])

                if self._goal_reached(q_new, goal_state):
                    return self._reconstruct(len(self._nodes) - 1, goal_state)

        return []

    # --------------------------------------------------------------- reporting
    @property
    def tree_size(self) -> int:
        """Number of visited/expanded states in the tree."""
        return len(self._nodes)
