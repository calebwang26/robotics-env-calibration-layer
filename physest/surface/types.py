"""Record types for the support-surface step (tracker item B24).

A SurfaceEstimate is what `identify_surface` returns & what
`friction_with_surface` reads: a ranked list of guesses for what the object is
sitting on, each with a confidence, plus how much confidence is left on
"cannot tell". Plain frozen dataclasses with no logic beyond a few read-only
helpers, like `physest/search/types.py`.

How the numbers fit together (enforced by `identify.parse_surface`):

    each candidate's confidence  <=  the confidence of its surface class
    sum of class confidences + unknown  ==  1

So a class can hold more confidence than its named materials do ("it is
clearly some hard, smooth top, maybe wood"), & `unknown` is whatever the
model did not commit to anything.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SurfaceCandidate:
    """One guess for the support surface's material."""

    material: str        # the material table's own name, e.g. "laminate"
    surface_class: str   # that entry's kind of surface, e.g. "hard"
    confidence: float    # 0 to 1


@dataclass(frozen=True)
class SurfaceEstimate:
    """What the object is sitting on, as far as the photo(s) show."""

    candidates: tuple[SurfaceCandidate, ...] = ()   # best first
    classes: tuple[tuple[str, float], ...] = ()     # (surface class, confidence), best first
    unknown: float = 1.0      # confidence that it cannot be told; 1 = no idea
    what_it_is: str = ""      # the model's own words, e.g. "round wooden dining table"
    evidence: str = ""        # the visible cues it went by
    model: str = ""           # which model answered ("" for a hand-built estimate)

    @property
    def known(self):
        """Confidence that the kind of surface is known at all (1 - unknown)."""
        return 1.0 - self.unknown

    @property
    def best(self):
        """The top material candidate, or None when no material was named."""
        return self.candidates[0] if self.candidates else None

    def top_materials(self, n=3):
        """The n most likely material names, best first."""
        return tuple(c.material for c in self.candidates[:n])

    def top_classes(self, n=3):
        """The n most likely surface classes, best first."""
        return tuple(name for name, _ in self.classes[:n])

    def class_confidence(self, surface_class):
        return dict(self.classes).get(surface_class, 0.0)


# A surface that could not be identified: every bit of confidence on "unknown".
UNKNOWN_SURFACE = SurfaceEstimate()
