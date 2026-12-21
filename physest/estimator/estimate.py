"""From a predicted density distribution to a mass estimate in the shared format.

Every model here predicts the natural log of effective density as a bell curve:
a center `mu` & a spread `sigma`, both in log units. Working in logs fits the
problem: densities span four orders of magnitude, & errors are naturally
"a factor of 2 off", not "10 kg/m^3 off". A bell curve in log space is called
a lognormal distribution in ordinary units.

Mass follows from density with no extra uncertainty, because the bounding-box
volume is measured:

    mass = density * volume   =>   ln(mass) = ln(density) + ln(volume)

so the mass distribution has center mu + ln(volume) & the same sigma.

The estimate handed to Part A must cover everything Part A corrects: mass,
friction & the center-of-mass offset. Only mass is learned here, because ABO
has labels for nothing else. Friction comes from the material table
(physest/materials) when the object's material is known, & is that table's
wide default otherwise. The center of mass is a wide, clearly marked default.
So Part A always gets a complete starting point & can see which parts of it
are guesses.
"""

import math

from estimates import ObjectEstimate, ParamEstimate
from physest.datasets.abo import Limits
from physest.materials import friction_estimate


def bbox_volume(dims_m):
    length, width, height = dims_m
    return length * width * height


def size_problem(dims_m, limits=Limits()):
    """"" if the box could be a real object's, otherwise what is wrong with it.

    A size in the wrong unit (0.8 mm cubes, a 180 m side) goes straight into
    the mass, cubed. The limits are the ones the training listings had to pass
    (physest.datasets.abo.Limits: every side 1 mm to 5 m), so outside them the
    model has never seen an example either.
    """
    if all(limits.min_m <= d <= limits.max_m for d in dims_m):      # False for nan too
        return ""
    return (f"a side of {' x '.join(f'{d:.4g}' for d in dims_m)} m is outside "
            f"{limits.min_m:g} to {limits.max_m:g} m")


def log_density_to_log_mass(mu_log_density, dims_m):
    """Shift the center of a log-density prediction to log-mass (kg)."""
    return mu_log_density + math.log(bbox_volume(dims_m))


def lognormal_mean_std(mu, sigma):
    """Mean & standard deviation, in ordinary units, of a quantity whose log is
    a bell curve with center mu & spread sigma.

    Note the mean is NOT exp(mu). exp(mu) is the median (the 50/50 point). The
    mean is pulled upward by the long right tail: exp(mu + sigma^2 / 2).
    """
    mean = math.exp(mu + sigma**2 / 2)
    std = mean * math.sqrt(math.expm1(sigma**2))
    return mean, std


# ---- the default for the center of mass ---------------------------------------
# Part A lets the center of mass sit up to a quarter of the object's size away
# from the geometric center along each axis (0.03 m on its 0.12 m box side,
# 0.02 m on the 0.08 m side). The default says "we know nothing beyond that":
# a flat (uniform) spread over +- size / 4. A flat spread from a to b has
# std = (b - a) / sqrt(12), here (size / 2) / sqrt(12), about 14% of the size.
# So: mean 0 (the geometric center), std = 0.144 * size. The hard limit (the
# edge of the object, size / 2) is about 3.5 stds out.
COM_STD_FRACTION = 0.5 / math.sqrt(12)
_COM_NOTE = ("no evidence: geometric center, with the std of a flat spread over "
             "+- a quarter of the object's {side} ({size:.3f} m), the range Part A calibrates over")


def friction_for(material):
    """Friction estimate for an object whose ABO material field is `material`.

    One named material is looked up in the material table, which returns a
    sourced value if it knows the material & its own labelled wide default if
    not. No material, or several (ABO joins them with " | ", & we can't tell
    which one touches the table), gives the wide default.
    """
    names = [m.strip() for m in (material or "").split("|") if m.strip()]
    return friction_estimate(names[0] if len(names) == 1 else None)


def object_estimate(item_id, dims_m, mu_log_density, sigma_log, label="", material=None,
                    familiarity=None):
    """Build the ObjectEstimate that Part B hands to Part A.

    mu_log_density, sigma_log  the prediction for ln(density in kg/m^3)
    dims_m                     measured bounding box (length, width, height), meters
    material                   the object's material as text, if known
    familiarity                None, or {"similarity": s, "weight": w} from
                               familiarity.py when the prediction's range has
                               been widened by it (see _mass_param)

    What goes in:
      mass      mean +- std in kg, source "learned_estimator". The shared format
                stores a plain mean & std, so the lognormal is summarised by its
                true mean & std (see lognormal_mean_std). For wide predictions
                the mean sits noticeably above the median, exp(mu); the note
                records the median.
      friction  from the material table (see friction_for); its source & note
                say whether it is a sourced value or the wide default.
      com_x, com_y  0 +- 14% of the object's length (x) & width (y), source
                "default". Length is taken as the x axis & width as y.
    """
    mu_mass = log_density_to_log_mass(mu_log_density, dims_m)
    how = (f"ln(density) = {mu_log_density:.3f} +- {sigma_log:.3f}, times the bounding-box volume")
    params = {"mass": _mass_param(mu_mass, sigma_log, how, "learned density model",
                                  "a wide prior over everyday densities", familiarity),
              "friction": friction_for(material)}
    params.update(center_of_mass_default(dims_m))
    return ObjectEstimate(id=item_id, label=label, dimensions_m=tuple(dims_m), params=params)


def object_estimate_without_size(item_id, mu_log_mass, sigma_log, label="", material=None,
                                 familiarity=None):
    """The same, for an object whose size is not known: the model predicted
    ln(mass) straight from the photo. Mass & friction are filled in; the center
    of mass is left out, because its default is a fraction of the object's size
    & there is no size to take a fraction of."""
    how = f"no size given: ln(mass) = {mu_log_mass:.3f} +- {sigma_log:.3f}"
    return ObjectEstimate(id=item_id, label=label, dimensions_m=None, params={
        "mass": _mass_param(mu_log_mass, sigma_log, how, "learned mass model, photo only",
                            "an assumed range for an object on a table, 1 g to 20 kg (an "
                            "assumption, not a measurement; give a size if there is one)",
                            familiarity),
        "friction": friction_for(material)})


def _mass_param(mu_log_mass, sigma_log, how, model, prior, familiarity=None):
    """The mass ParamEstimate, labelled by how much of it is the model.

    weight 1 (or no familiarity check)  source "learned_estimator"
    weight between 0 & 1                source "learned_estimator", & the note
                                        says the range was widened
    weight 0                            source "default": the photo is unlike
                                        anything in training. The center is
                                        still the model's (B35), but it is a
                                        low-trust guess with the prior's full
                                        range, so code that treats "default"
                                        as "no real evidence" stays right
    """
    mean, std = lognormal_mean_std(mu_log_mass, sigma_log)
    w = 1.0 if familiarity is None else float(familiarity["weight"])
    if w >= 1.0:
        source, lead = "learned_estimator", model
    else:
        seen = (f"the photo is unlike the training photos (similarity "
                f"{familiarity['similarity']:.2f} to the nearest one)")
        if w <= 0.0:
            source, lead = "default", (f"low-trust guess: {seen}, so only the center comes from the "
                                       f"{model}; the range is as wide as that of {prior}")
        else:
            source, lead = "learned_estimator", (f"{model}, widened: {seen}, so the center is the model's "
                                                 f"& only the range is widened (weight {w:.2f} on "
                                                 f"the model) toward that of {prior}")
    note = (f"{lead}: {how}; median mass {math.exp(mu_log_mass):.4g} kg. "
            "mean & std are those of the lognormal, so the mean is above the median")
    return ParamEstimate(mean, std, "kg", source, note=note)


def center_of_mass_default(dims_m):
    """{"com_x", "com_y"}: the wide, centred default described above. A public
    function so other code (e.g. the search pipeline) can use the same default
    instead of keeping its own copy."""
    length, width, _ = dims_m
    return {
        "com_x": ParamEstimate(0.0, COM_STD_FRACTION * length, "m", "default",
                               note=_COM_NOTE.format(side="length", size=length)),
        "com_y": ParamEstimate(0.0, COM_STD_FRACTION * width, "m", "default",
                               note=_COM_NOTE.format(side="width", size=width)),
    }
