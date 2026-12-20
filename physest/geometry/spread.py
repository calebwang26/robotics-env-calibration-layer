"""How wrong the uniform-density assumption typically is (tracker item B23).

These numbers are MEASURED, not guessed. They were fitted by
`xden_check.fit_mesh_spread` on real scan meshes of 140 XDen-1K objects (a
fixed random sample of the "fit" half), comparing the uniform-density
prediction from each mesh against the object's X-ray-derived center of mass
& inertia. Running

    uv run python -m physest.geometry.xden_check --root <xden1k folder>

prints the fitted values next to the ones shipped here.

Read these caveats before trusting them:

- The truth is X-ray-derived (a density grid reconstructed from two X-rays),
  never weighed or swung. Its cells are about 1.6 mm, so along a side only a
  few cells thick the "error" is partly the truth's own coarseness.
- The mesh & the X-ray grid are two separate captures of each object, lined
  up by the dataset's authors. Any misalignment counts as error here.
- Each number is a root-mean-square error, which is what "one standard
  deviation" means. The errors have much heavier tails than a bell curve:
  most objects are nearly uniform & a few are far off (a half-full bottle,
  scissors with plastic handles). So more than 68% of cases fall within one
  std, & fewer than 95% within two. RESULTS.md, section B23, has the
  measured coverage.
- A first fit used the X-ray grid's own filled cells as the "shape" instead
  of a scan mesh & gave much smaller numbers (0.049, 0.018 & 0.17). Those
  were too optimistic for real meshes, because the filled cells already
  show where the material is (the liquid in a bottle, say), which a surface
  scan cannot. They are kept in RESULTS.md as a best case.
"""

# Center of mass: std of (predicted - true) along an axis, as a fraction of
# the object's size along that axis. Density differences mostly run along an
# object's long direction (a metal blade & a plastic handle), so the longest
# side gets its own, larger, number.
COM_STD_FRACTION_LONGEST = 0.08
COM_STD_FRACTION_OTHER = 0.05

# An axis counts as "longest" if its side is within this factor of the
# longest side, so a cube's three axes are all treated alike.
LONGEST_TOLERANCE = 0.999

# Inertia about the center of mass, given the right mass: std of the
# prediction as a fraction of its value (same for Ixx, Iyy & Izz).
INERTIA_REL_STD = 0.28

PROVENANCE = ("spread fitted on scan meshes of 140 XDen-1K objects against "
              "X-ray-derived (not measured) center of mass & inertia; see "
              "RESULTS.md, B23")


def com_std_fractions(size):
    """Per-axis std of the center of mass as a fraction of each side."""
    longest = max(size)
    return [COM_STD_FRACTION_LONGEST if side >= LONGEST_TOLERANCE * longest
            else COM_STD_FRACTION_OTHER for side in size]
