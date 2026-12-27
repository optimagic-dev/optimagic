"""Create the reference values for the tests of the benchmark functions.

Run this script from the root of the repository with:

    pixi run python .tools/benchmark_references/create_reference_values.py

It downloads the original problem definitions from the CUTEst collection, evaluates them
and stores the results in ``tests/optimagic/benchmarking/reference_values``. The script
does not import optimagic, such that the reference values are independent of the
functions they are compared to.

The following values are stored for each problem:

- ``start_params``.
- ``lower_bounds`` and ``upper_bounds``. ``None`` means that there is no bound. The
  bounds are not stored for the More-Wild set, which ignores them.
- ``residuals``: The sorted absolute values of all residuals at two points and at the
  ``extra_points``. They are sorted because the order and the sign of residuals are
  arbitrary. The points are chosen such that all parameters are different and not zero,
  because many errors do not matter if parameters are equal or zero.

A few files contradict the paper they cite or their own description. The corrections are
defined and explained below. A correction fails if the text to be replaced does not
occur in the file exactly as often as expected.

"""

import argparse
import json
import math
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
from sif import SifProblem

# The version of the CUTEst problems from 2026-06-01.
SIF_COMMIT = "29adac9f1618cd23b67f16fe80910e7c030a657a"
SIF_URL = f"https://bitbucket.org/optrove/sif/raw/{SIF_COMMIT}"

OUTPUT_DIR = Path(__file__).parents[2] / "tests/optimagic/benchmarking/reference_values"


class Correction(NamedTuple):
    old: str
    new: str
    count: int = 1


class Reference(NamedTuple):
    """Description of a reference problem.

    Attributes:
        file: Name of the SIF file.
        parameters: Values of the parameters in the SIF file.
        order: Prefixes of the names of the variables. Defines the order in which the
            variables are stacked into a parameter vector. Variables with the same
            prefix are sorted by their indices. By default, the order of the file is
            used.
        corrections: Corrections of errors in the SIF file.
        start_factor: Factor by which the start parameters are multiplied.
        start_params: Replaces the start parameters of the SIF file.
        extra_points: Additional points at which the residuals are evaluated. They are
            needed if some terms do not matter at the other points.

    """

    file: str
    parameters: dict = {}
    order: tuple = ()
    corrections: tuple = ()
    start_factor: float = 1
    start_params: tuple | None = None
    extra_points: tuple = ()


# ======================================================================================
# Corrections of SIF files
# ======================================================================================

# Problem 31 in More, Garbow and Hillstrom (1981) contains x_i * (2 + 5 * x_i ** 2) and
# x_j * (1 + x_j) for all residuals. In the file, squares and cubes are interchanged in
# the middle part, but not in the corners. Q are the cubes and E are the squares.
BROYDNBD_CORRECTIONS = (
    Correction(
        " ZE G(I)      Q(J)                     -KAPPA3",
        " ZE G(I)      E(J)                     -KAPPA3",
    ),
    Correction(
        " ZE G(I)      E(I)                     KAPPA2",
        " ZE G(I)      Q(I)                     KAPPA2",
    ),
)

# The number starts two columns too early, such that it is cut off. According to the
# other residuals and problem 22 in Luksan (1996), the coefficient is -10.
LUKSAN22_CORRECTIONS = (
    Correction(
        " XE E(K)      X(N)    -10.0",
        " XE E(K)      X(N)      -10.0",
    ),
)

# The last residual uses the index of a loop that has already ended. In problem 28 in
# More, Garbow and Hillstrom (1981) and in the file MOREBV.SIF, it contains 2 * x_n.
MOREBVNE_CORRECTIONS = (
    Correction(
        " XE G(N)      X(N-1)    -1.0           X(I)      2.0",
        " XE G(N)      X(N-1)    -1.0           X(N)      2.0",
    ),
)

# According to the description in the file, the linear terms of the second set of
# constraints are summed over the same index as the sine terms.
YATP2CNE_CORRECTIONS = (
    Correction(" XE EC(I)     X(I,J)     1.0", " XE EC(J)     X(I,J)     1.0"),
)

# The constant 1 / (2 * pi) is rounded to eight digits.
HELIX_CORRECTIONS = (Correction("0.15915494", repr(1 / (2 * math.pi))),)

# The last value of u is 0.0625 in problem 15 in More, Garbow and Hillstrom (1981).
KOWOSB_CORRECTIONS = (
    Correction(
        " P  E11       U         0.0624",
        " P  E11       U         0.0625",
    ),
)

# In problem 19 in More, Garbow and Hillstrom (1981), the time is (i - 1) / 10. Because
# of a missing minus, it is (i + 1) / 10 in the file.
OSBORNEB_CORRECTIONS = (
    Correction(" IA I-1       I         1\n", " IA I-1       I         -1\n"),
)

# The first correction fixes the sign of (i - n / 2) ** 3. It is wrong in the file,
# because constants are subtracted in the SIF format. The other changes are not
# corrections. The function in the More-Wild set (function 21 in dfovec.f and dfoxs.f)
# differs from the one in CUTEst: Constants that depend on the number of parameters are
# fixed at the (rounded) values for 100 parameters, the sums include the term with j = i
# and the i-th sum depends on x_i instead of x_j.
MANCINO_CORRECTIONS = (
    Correction(
        " Z  MANCINO   G(I)                     CI",
        " RM -CI       CI        -1.0\n Z  MANCINO   G(I)                     -CI",
    ),
    Correction(" RM A         F4         -1.0", " RE A                   -8.710996D-4"),
    Correction(" RI RN        N", " RE RN                  100.0"),
    Correction(" RI RN-1      N-1", " RE RN-1                99.0"),
    Correction(" DO J         I+1  ", " DO J         I    ", count=3),
    Correction(
        " ZV E(I,J)    X                        X(J)",
        " ZV E(I,J)    X                        X(I)",
        count=2,
    ),
)

# ======================================================================================
# Problem sets
# ======================================================================================

_FLOSP2 = Reference("FLOSP2HH", {"M": 2}, ("OM", "PH", "PS"))
# One of the exponential terms is only relevant if the parameters are close to 140.
_SEMICON = Reference(
    "SEMICON2",
    {"N": 100, "LN": 90},
    extra_points=(tuple(140 + 0.5 * np.sin(np.arange(1, 101))),),
)
_DISTILLATION_ORDER = ("X", "T", "V")
_METHANE_ORDER = (
    *[name for i in range(8) for name in (f"T{i}", f"X{i},1", f"X{i},2")],
    *[f"V{i}" for i in range(7)],
)

CARTIS_ROBERTS = {
    "arglale": Reference("ARGLALE", {"N": 100, "M": 400}),
    "arglble": Reference("ARGLBLE", {"N": 100, "M": 400}),
    "argtrig": Reference("ARGTRIG", {"N": 100}),
    "artif": Reference("ARTIF", {"N": 100}),
    "arwhdne": Reference("ARWHDNE", {"N": 100}),
    "bdvalues": Reference("BDVALUES", {"NDP": 102}),
    "bratu_2d": Reference("BRATU2D", {"P": 10}, ("U",)),
    "bratu_2d_t": Reference("BRATU2DT", {"P": 10}, ("U",)),
    "bratu_3d": Reference("BRATU3D", {"P": 5}, ("U",)),
    # brownale and watsonne are defined by the functions below.
    "brownale": None,
    "broydn_3d": Reference("BROYDN3D", {"N": 100}),
    "broydn_bd": Reference("BROYDNBD", {"N": 100}, corrections=BROYDNBD_CORRECTIONS),
    "cbratu_2d": Reference("CBRATU2D", {"P": 7}, ("U", "X")),
    "chandheq": Reference("CHANDHEQ", {"N": 100}),
    "chemrcta": Reference("CHEMRCTA", {"N": 50}, ("U", "T")),
    "chemrctb": Reference("CHEMRCTB", {"N": 100}),
    "chnrsbne": Reference("CHNRSBNE", {"N": 50}),
    "drcavty1": Reference("DRCAVTY1", {"M": 10}, ("Y",)),
    "drcavty2": Reference("DRCAVTY2", {"M": 10}, ("Y",)),
    "drcavty3": Reference("DRCAVTY3", {"M": 10}, ("Y",)),
    "eigena": Reference("EIGENA", {"N": 10}, ("D", "Q")),
    "eigenb": Reference("EIGENB", {"N": 10}, ("D", "Q")),
    "flosp2hh": _FLOSP2._replace(file="FLOSP2HH"),
    "flosp2hl": _FLOSP2._replace(file="FLOSP2HL"),
    "flosp2hm": _FLOSP2._replace(file="FLOSP2HM"),
    "flosp2th": _FLOSP2._replace(file="FLOSP2TH"),
    "flosp2tl": _FLOSP2._replace(file="FLOSP2TL"),
    "flosp2tm": _FLOSP2._replace(file="FLOSP2TM"),
    "freurone": Reference("FREURONE", {"N": 100}),
    "hatfldg": Reference("HATFLDG"),
    "hydcar20": Reference("HYDCAR20", order=_DISTILLATION_ORDER),
    "hydcar6": Reference("HYDCAR6", order=_DISTILLATION_ORDER),
    "integreq": Reference("INTEGREQ", {"N": 100}),
    "luksan11": Reference("LUKSAN11"),
    "luksan12": Reference("LUKSAN12"),
    "luksan13": Reference("LUKSAN13"),
    "luksan14": Reference("LUKSAN14"),
    "luksan15": Reference("LUKSAN15"),
    "luksan16": Reference("LUKSAN16"),
    "luksan17": Reference("LUKSAN17"),
    "luksan21": Reference("LUKSAN21"),
    "luksan22": Reference("LUKSAN22", corrections=LUKSAN22_CORRECTIONS),
    "methanb8": Reference("METHANB8", order=_METHANE_ORDER),
    "methanl8": Reference("METHANL8", order=_METHANE_ORDER),
    "morebvne": Reference("MOREBVNE", {"N": 100}, corrections=MOREBVNE_CORRECTIONS),
    "msqrta": Reference("MSQRTA", {"P": 10}, ("X",)),
    "msqrtb": Reference("MSQRTB", {"P": 10}, ("X",)),
    "oscigrne": Reference("OSCIGRNE", {"N": 100}),
    # The scaling factor of PENLT1NE is 1e-5. The square root of 1e-5 is correct, see
    # problem 23 in More, Garbow and Hillstrom (1981). PENALTY1 is the same problem,
    # but defined as sum of squares and without the error.
    "penalty_1": Reference("PENALTY1", {"N": 100}),
    "penalty_2": Reference("PENLT2NE", {"N": 100}),
    "powellse": Reference("POWELLSE", {"N": 100}),
    "qr3d": Reference("QR3D", {"M": 5}, ("Q", "R")),
    "qr3dbd": Reference("QR3DBD", {"M": 5}, ("Q", "R")),
    "semicn2u": _SEMICON._replace(file="SEMICN2U"),
    "semicon2": _SEMICON._replace(file="SEMICON2"),
    "spmsqrt": Reference("SPMSQRT", {"M": 34}, ("X",)),
    "vardimne": Reference("VARDIMNE", {"N": 100}),
    "watsonne": None,
    # YATP1CNE is the version of YATP1NE that was corrected by the authors of CUTEst.
    "yatpsq_1": Reference("YATP1CNE", {"N": 10}, ("X", "Y", "Z")),
    "yatpsq_2": Reference(
        "YATP2CNE", {"N": 10}, ("X", "Y", "Z"), corrections=YATP2CNE_CORRECTIONS
    ),
}


def _good_and_bad_start(name, reference):
    """The second start vector of a function is ten times the first one."""
    return {
        f"{name}_good_start": reference,
        f"{name}_bad_start": reference._replace(start_factor=10),
    }


# The functions, dimensions and start vectors are listed in the files dfovec.f, dfo.dat
# and dfoxs.f of https://github.com/POptUS/BenDFO. The start vectors of box_3d, cube,
# heart_eight and osborne_one differ from the ones in CUTEst.
MORE_WILD = {
    **_good_and_bad_start("linear_full_rank", Reference("ARGLINA", {"N": 9, "M": 45})),
    **_good_and_bad_start("linear_rank_one", Reference("ARGLINB", {"N": 7, "M": 35})),
    **_good_and_bad_start(
        "linear_rank_one_zero_columns_rows", Reference("ARGLINC", {"N": 7, "M": 35})
    ),
    **_good_and_bad_start("rosenbrock", Reference("ROSENBR")),
    **_good_and_bad_start(
        "helical_valley",
        Reference(
            "HELIX",
            corrections=HELIX_CORRECTIONS,
            # The function has different branches for positive, zero and negative x_1.
            extra_points=((1.5, 0.7, 0.4), (1.5, -0.7, 0.4), (0, 2, 0.5), (0, -2, 0.5)),
        ),
    ),
    **_good_and_bad_start("powell_singular", Reference("POWELLSG", {"N": 4})),
    **_good_and_bad_start("freudenstein_roth", Reference("FREUROTH", {"N": 2})),
    **_good_and_bad_start("bard", Reference("BARD")),
    "kowalik_osborne": Reference("KOWOSB", corrections=KOWOSB_CORRECTIONS),
    "meyer": Reference("MEYER3"),
    # The watson problems are defined by the function below.
    "watson_6_good_start": None,
    "watson_6_bad_start": None,
    "watson_9_good_start": None,
    "watson_9_bad_start": None,
    "watson_12_good_start": None,
    "watson_12_bad_start": None,
    "box_3d": Reference("BOX3", start_params=(0, 10, 20)),
    "jennrich_sampson": Reference("JENSMP"),
    **_good_and_bad_start("brown_dennis", Reference("BROWNDEN")),
    **{f"chebyquad_{n}": Reference("CHEBYQAD", {"N": n}) for n in range(6, 12)},
    "brown_almost_linear": None,
    "osborne_one": Reference("OSBORNEA", start_params=(0.5, 1.5, 1, 0.01, 0.02)),
    **_good_and_bad_start(
        "osborne_two", Reference("OSBORNEB", corrections=OSBORNEB_CORRECTIONS)
    ),
    **{f"bdqrtic_{n}": Reference("BDQRTIC", {"N": n}) for n in (8, 10, 11, 12)},
    **{
        f"cube_{n}": Reference("CUBE", {"N": n}, start_params=(0.5,) * n)
        for n in (5, 6, 8)
    },
    **_good_and_bad_start(
        "mancino_5", Reference("MANCINO", {"N": 5}, corrections=MANCINO_CORRECTIONS)
    ),
    "mancino_8": Reference("MANCINO", {"N": 8}, corrections=MANCINO_CORRECTIONS),
    "mancino_10": Reference("MANCINO", {"N": 10}, corrections=MANCINO_CORRECTIONS),
    **_good_and_bad_start(
        "mancino_12", Reference("MANCINO", {"N": 12}, corrections=MANCINO_CORRECTIONS)
    ),
    **_good_and_bad_start(
        "heart_eight",
        Reference(
            "HEART8", start_params=(-0.3, -0.39, 0.3, -0.344, -1.2, 2.69, 1.59, -1.5)
        ),
    ),
    "brown_almost_linear_medium": None,
}


# ======================================================================================
# Functions for which the SIF files are only correct for one number of parameters
# ======================================================================================


def brown_almost_linear(x):
    """Problem 27 in More, Garbow and Hillstrom (1981).

    The product in BROWNAL.SIF and BROWNALE.SIF only contains the first ten parameters.

    """
    n = len(x)
    return np.array([*(x[:-1] + x.sum() - (n + 1)), np.prod(x) - 1])


def watson(x):
    """Problem 20 in More, Garbow and Hillstrom (1981).

    The squared sum in WATSON.SIF and WATSONNE.SIF contains the first twelve parameters.
    WATSONNE.SIF also has a wrong value of 1 / 29.

    """
    residuals = []
    for i in range(1, 30):
        t = i / 29
        first = sum((j - 1) * x[j - 1] * t ** (j - 2) for j in range(2, len(x) + 1))
        second = sum(x[j - 1] * t ** (j - 1) for j in range(1, len(x) + 1))
        residuals.append(first - second**2 - 1)
    return np.array([*residuals, x[0], x[1] - x[0] ** 2 - 1])


FUNCTIONS = {
    "cartis_roberts": {
        "brownale": (brown_almost_linear, [0.5] * 100),
        "watsonne": (watson, [0.0] * 31),
    },
    "more_wild": {
        "brown_almost_linear": (brown_almost_linear, [0.5] * 10),
        "brown_almost_linear_medium": (brown_almost_linear, [0.5] * 100),
        "watson_6_good_start": (watson, [0.5] * 6),
        "watson_6_bad_start": (watson, [5.0] * 6),
        "watson_9_good_start": (watson, [0.5] * 9),
        "watson_9_bad_start": (watson, [5.0] * 9),
        "watson_12_good_start": (watson, [0.5] * 12),
        "watson_12_bad_start": (watson, [5.0] * 12),
    },
}


def check_functions(directory):
    """Compare the functions to the SIF files where the files are correct."""
    for function, reference in [
        (brown_almost_linear, Reference("BROWNAL", {"N": 10})),
        (watson, Reference("WATSON", {"N": 12})),
    ]:
        values = evaluate_reference(reference, directory)
        points = get_evaluation_points(np.array(values["start_params"]))
        for point, expected in zip(points, values["residuals"], strict=True):
            np.testing.assert_allclose(
                np.sort(np.abs(function(point))), expected, rtol=1e-9
            )


# ======================================================================================
# Evaluation
# ======================================================================================


def get_evaluation_points(start_params):
    """Get two points at which all parameters are different and not zero.

    If all start parameters are between zero and one, this also holds for the points,
    because CHEBYQAD.SIF is only defined there.

    The same points are used in tests/optimagic/benchmarking/test_reference_values.py.

    """
    i = np.arange(1, len(start_params) + 1)
    scale = np.maximum(1, np.abs(start_params))
    return [
        start_params + 0.1 * scale * np.sin(i),
        np.where(start_params == 0, 1, start_params) * (1 - 0.5 * np.cos(i) ** 2),
    ]


def evaluate_reference(reference, directory):
    text = (directory / f"{reference.file}.SIF").read_text()
    for old, new, count in reference.corrections:
        if text.count(old) != count:
            raise ValueError(f"Correction of {reference.file} does not match: {old}")
        text = text.replace(old, new)
    problem = SifProblem(text, reference.parameters)
    names = sort_variables(problem.variables, reference.order)

    start_params = reference.start_params
    if start_params is None:
        start_params = [problem.start_params[name] for name in names]
    start_params = reference.start_factor * np.array(start_params, dtype=np.float64)

    def residual_function(x):
        return problem.residuals(dict(zip(names, x.tolist(), strict=True)))

    lower, upper = zip(*[problem.bounds[name] for name in names], strict=True)
    return evaluate_function(
        residual_function, start_params, lower, upper, reference.extra_points
    )


def evaluate_function(function, start_params, lower=(), upper=(), extra_points=()):
    start_params = np.array(start_params, dtype=np.float64)
    extra_points = [round_values(point) for point in extra_points]
    points = [*get_evaluation_points(start_params), *map(np.array, extra_points)]
    return {
        "start_params": round_values(start_params),
        "lower_bounds": round_values(lower) if np.isfinite(lower).any() else None,
        "upper_bounds": round_values(upper) if np.isfinite(upper).any() else None,
        "extra_points": extra_points,
        "residuals": [
            round_values(np.sort(np.abs(function(point)))) for point in points
        ],
    }


def round_values(values):
    """Round to 12 significant digits and replace infinite values by None."""
    return [float(f"{v:.12g}") if math.isfinite(v) else None for v in values]


def sort_variables(names, order):
    if not order:
        return names
    if set(order) == set(names):
        return list(order)

    def key(name):
        prefix = next(p for p in order if name.startswith(p))
        indices = [int(i) for i in name.removeprefix(prefix).split(",")]
        return order.index(prefix), indices

    return sorted(names, key=key)


def download_files(directory):
    problems = [*CARTIS_ROBERTS.values(), *MORE_WILD.values()]
    files = {p.file for p in problems if p is not None} | {"BROWNAL", "WATSON"}

    def download(name):
        path = directory / f"{name}.SIF"
        if not path.exists():
            with urllib.request.urlopen(f"{SIF_URL}/{name}.SIF", timeout=60) as file:
                path.write_bytes(file.read())

    directory.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(download, sorted(files)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sif-directory",
        type=Path,
        default=Path(__file__).parent / "sif_files" / SIF_COMMIT,
        help="Directory for the downloaded files. Existing files are reused.",
    )
    directory = parser.parse_args().sif_directory
    download_files(directory)
    check_functions(directory)

    OUTPUT_DIR.mkdir(exist_ok=True)
    problem_sets = {"cartis_roberts": CARTIS_ROBERTS, "more_wild": MORE_WILD}
    with ProcessPoolExecutor() as executor:
        for set_name, references in problem_sets.items():
            futures = {}
            for name, reference in references.items():
                if reference is None:
                    function, start_params = FUNCTIONS[set_name][name]
                    future = executor.submit(evaluate_function, function, start_params)
                else:
                    future = executor.submit(evaluate_reference, reference, directory)
                futures[name] = future
            # One line per problem keeps the file and its diffs readable.
            results = {name: future.result() for name, future in futures.items()}
            if set_name == "more_wild":
                for result in results.values():
                    del result["lower_bounds"], result["upper_bounds"]
            lines = [f'"{n}": {json.dumps(r)}' for n, r in results.items()]
            text = "{\n" + ",\n".join(lines) + "\n}\n"
            (OUTPUT_DIR / f"{set_name}.json").write_text(text)


if __name__ == "__main__":
    main()
