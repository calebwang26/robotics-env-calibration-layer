"""Record types for joints read from product documentation (tracker item B11).

A joint is how one part of an object moves relative to the rest: a drawer
slides (prismatic), a door swings (revolute), a glued panel doesn't move
(fixed). A simulator needs, for each joint: its type, its axis & how far it
can move. This file defines how those facts are stored, each one with the
evidence for it.

The object frame every axis is given in (stand in front of the furniture,
looking at its front):

    x  left to right (the width)
    y  front to back (the depth); a drawer opens toward -y, out at you
    z  up (the height)

The frame fixes directions only. Documentation almost never says WHERE on
the object an axis sits (which edge a hinge is on is the most it gives), so
no axis position is stored; that needs the scan.

Every range is measured from the closed position: a door with range_max
1.92 rad can turn from 0 (shut) to 1.92 rad (110 degrees open).

Plain dataclasses with no logic, like physest/search/types.py.
"""

from dataclasses import dataclass

JOINT_TYPES = ("revolute", "prismatic", "fixed")
AXES = ("x", "y", "z")

# How a fact is supported, strongest first.
#   stated    a quote from the page text says it, & code checked that the
#             quote really is in that text.
#   inferred  the text names the part ("drawer") but not this fact; it
#             follows from what such parts normally do. A guess, flagged.
#   figure    read by the model from a picture in a PDF manual. There is no
#             text to check it against, so it is never marked verified.
BASES = ("stated", "inferred", "figure")

# Confidence ceilings applied in code, whatever the model claims.
MAX_CONFIDENCE = {"stated": 1.0, "inferred": 0.5, "figure": 0.3}

# What documentation cannot give, however well it is read. These come from
# pushing & pulling the real object, which is Part A's job. A page may say
# that a feature exists ("soft-closing"); see ProductJoints.notes for those.
INTERACTION_ONLY = (
    "joint friction (force needed to keep the part moving)",
    "damping (how fast the motion dies out)",
    "stiffness & spring return (soft-close, push-to-open, self-closing hinges)",
    "sticking: extra force to start moving from rest, catches & detents",
    "play & backlash in the runner or hinge",
)


@dataclass(frozen=True)
class Sourced:
    """One fact plus where it came from."""

    value: object  # str, float or int, depending on the field
    basis: str = "stated"  # one of BASES
    quote: str = ""  # exact words from the source ("" for a figure)
    url: str = ""  # the page or PDF it came from
    page: int | None = None  # PDF page number, for figures
    verified: bool = False  # True only if code found the quote in the source text
    confidence: float = 0.0  # 0 to 1, after the ceilings above


@dataclass(frozen=True)
class JointRecord:
    """One moving part (or several identical ones) of a product."""

    moving_part: str  # e.g. "drawer", "door", "lid"
    count: int  # how many identical joints, e.g. 4 drawers
    joint_type: Sourced  # value: one of JOINT_TYPES
    axis: Sourced | None = None  # value: one of AXES in the frame above; None = unknown
    axis_description: str = ""  # plain words, e.g. "vertical hinge on the left edge"
    range_max: Sourced | None = None  # value: radians (revolute) or metres (prismatic)
    range_units: str = ""  # "rad" or "m"; "" when range_max is None

    # None for range_max means "the documentation doesn't say". That is a
    # normal answer & must never be replaced by a typical value here.


@dataclass(frozen=True)
class ProductJoints:
    """Everything read about one product's joints."""

    product: str
    joints: tuple[JointRecord, ...] = ()
    notes: tuple[Sourced, ...] = ()  # verified mentions of mechanism features, e.g. "soft-closing"
    sources: tuple[str, ...] = ()  # URLs that were read
    dropped: tuple[str, ...] = ()  # claims the checks threw away, & why
