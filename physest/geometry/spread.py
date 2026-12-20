"""How wrong the uniform-density assumption typically is (tracker item B23).

These numbers are MEASURED, not guessed: they were fitted on the "fit" half
of XDen-1K (414 real objects) by `xden_check.fit_spread`, comparing the
uniform-density prediction from each object's shape against its
X-ray-derived center of mass & inertia. Running

    uv run python -m physest.geometry.xden_check --root <xden1k folder>

prints the fitted values next to the ones shipped here.

The truth they were fitted against is X-ray-derived (reconstructed density),
never weighed or swung. If the reconstruction smooths over real density
differences, these spreads are too small.

Each is a root-mean-square error, which is what "one standard deviation"
means. The errors have heavier tails than a bell curve (many objects are
almost exactly uniform, a few, like scissors or screwdrivers, are far off),
so about 85% of cases fall within one std & about 94% within two, against
68% & 95% for a true bell curve.
"""

# Center of mass: std of (predicted - true) along an axis, as a fraction of
# the object's size along that axis. Density differences mostly run along an
# object's long direction (a metal blade & a plastic handle), so the longest
# side gets its own, larger, number.
COM_STD_FRACTION_LONGEST = 0.049
COM_STD_FRACTION_OTHER = 0.018

# An axis counts as "longest" if its side is within this factor of the
# longest side, so a cube's three axes are all treated alike.
LONGEST_TOLERANCE = 0.999

# Inertia about the center of mass, given the right mass: std of the
# prediction as a fraction of its value (same for Ixx, Iyy & Izz).
INERTIA_REL_STD = 0.17

PROVENANCE = ("spread fitted on 414 XDen-1K objects against X-ray-derived "
              "(not measured) center of mass & inertia; see RESULTS.md, B23")


def com_std_fractions(size):
    """Per-axis std of the center of mass as a fraction of each side."""
    longest = max(size)
    return [COM_STD_FRACTION_LONGEST if side >= LONGEST_TOLERANCE * longest
            else COM_STD_FRACTION_OTHER for side in size]
