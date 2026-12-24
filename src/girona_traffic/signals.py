"""Signal transitions shared by every controller."""

from __future__ import annotations

YELLOW_SECONDS = 3
ALL_RED_SECONDS = 1
MIN_GREEN_SECONDS = 10


def transition_states(current: str, target: str) -> tuple[str, str]:
    """Return the yellow and the all-red state shown between two green phases.

    A link that is green in both phases stays green. A link that loses its green shows yellow.
    """
    yellow, all_red = [], []
    for before, after in zip(current, target, strict=True):
        if before in "Gg" and after in "Gg":
            kept = "g" if "g" in (before, after) else "G"
            yellow.append(kept)
            all_red.append(kept)
        else:
            yellow.append("y" if before in "Gg" else "r")
            all_red.append("r")
    return "".join(yellow), "".join(all_red)


class SignalMachine:
    """One junction, advanced in one-second ticks: `state` is what to show during this second."""

    def __init__(
        self,
        greens: tuple[str, ...],
        yellow: int = YELLOW_SECONDS,
        all_red: int = ALL_RED_SECONDS,
        min_green: int = MIN_GREEN_SECONDS,
    ) -> None:
        self.greens = greens
        self.yellow = yellow
        self.all_red = all_red
        self.min_green = min_green
        self.phase = 0
        self.green_elapsed = 0
        self._transition: list[str] = []

    @property
    def state(self) -> str:
        return self._transition[0] if self._transition else self.greens[self.phase]

    @property
    def in_transition(self) -> bool:
        return bool(self._transition)

    @property
    def can_switch(self) -> bool:
        return not self._transition and self.green_elapsed >= self.min_green

    def request(self, phase: int) -> bool:
        """Start switching to `phase`. Return False, changing nothing, if it cannot start."""
        if not 0 <= phase < len(self.greens):
            raise ValueError(f"Phase must be in [0, {len(self.greens)}), got {phase}.")
        if phase == self.phase or not self.can_switch:
            return False
        yellow, all_red = transition_states(self.greens[self.phase], self.greens[phase])
        self._transition = [yellow] * self.yellow + [all_red] * self.all_red
        self.phase = phase
        self.green_elapsed = 0
        return True

    def tick(self) -> None:
        if self._transition:
            self._transition.pop(0)
        else:
            self.green_elapsed += 1
