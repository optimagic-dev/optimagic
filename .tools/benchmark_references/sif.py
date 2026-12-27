"""Interpret problems in the Standard Input Format (SIF) of CUTEst.

The interpreter reads a SIF file and evaluates its groups, i.e. the residuals of a
nonlinear least-squares problem. It only supports the features of the format that occur
in the benchmark sets of optimagic and raises an error if it encounters anything else.
It is slow but simple, because it is only used to create reference values for tests. SIF
files are treated as data. No code from them is executed.

The format is described in appendix B of Conn, Gould and Toint (1992), LANCELOT: A
Fortran Package for Large-Scale Nonlinear Optimization. In short:

- Each line has up to six fields in fixed columns. The first field is a code that says
  how the other fields are interpreted.
- Problems can have parameters and loops over integer parameters. Names like ``X(I,J)``
  contain the values of the integer parameters I and J.
- A group is ``g(linear terms - constant + weighted sum of elements) / scale``. An
  element is a nonlinear function of a few variables. The functions of the elements and
  groups are defined by Fortran expressions at the end of the file.

"""

import ast
import math
import operator
import re
from collections.abc import Callable

import numpy as np

SECTIONS = [
    "NAME",
    "VARIABLES",
    "GROUPS",
    "CONSTANTS",
    "BOUNDS",
    "START POINT",
    "ELEMENT TYPE",
    "ELEMENT USES",
    "GROUP TYPE",
    "GROUP USES",
    "OBJECT BOUND",
]

FUNCTIONS: dict[str, Callable] = {
    "ABS": abs,
    "ACOS": math.acos,
    "ARCTAN": math.atan,
    "ATAN": math.atan,
    "ATAN2": math.atan2,
    "COS": math.cos,
    "EXP": math.exp,
    "LOG": math.log,
    "MOD": math.fmod,
    "SIN": math.sin,
    "SQRT": math.sqrt,
}

OPERATORS: dict[type, Callable] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Gt: operator.gt,
}


class SifProblem:
    """A problem that is defined in a SIF file.

    Args:
        text: The content of the SIF file.
        parameters: Values of problem parameters, e.g. the number of variables. They
            replace the default values in the file.

    Attributes:
        variables: Names of the variables that are not fixed.
        start_params: Mapping from the names of the variables to the start values.
        bounds: Mapping from the names of the variables to the lower and upper bounds.

    """

    def __init__(self, text, parameters=None):
        self._overrides = dict(parameters or {})
        self._unused_overrides = set(self._overrides)
        self._parameters = {}
        self._variables = {}
        self._groups = {}
        self._constants = {}
        self._default_constant = 0.0
        self._bounds = {}
        self._default_bounds = (0.0, math.inf)
        self._start = {}
        self._name_of_start = None
        self._default_start = 0.0
        self._elements = {}
        self._default_types = {}
        self._internal_variables = {}
        self._group_variables = {}
        self._functions = {}

        lines = [
            line.split("$")[0].rstrip()
            for line in text.splitlines()
            if line.strip() and not line.startswith("*")
        ]
        end_of_data = lines.index("ENDATA")
        self._lines = lines[:end_of_data]
        self._section = ""
        self._run(self._parse_block(loop_variable=None)[0])
        self._read_functions(lines[end_of_data + 1 :])

        if self._unused_overrides:
            raise ValueError(f"Unknown parameters: {self._unused_overrides}")

        bounds = {v: self._bounds.get(v, self._default_bounds) for v in self._variables}
        self._fixed = {v: low for v, (low, high) in bounds.items() if low == high}
        self.variables = [v for v in self._variables if v not in self._fixed]
        self.bounds = {v: bounds[v] for v in self.variables}
        self.start_params = {
            v: self._start.get(v, self._default_start) for v in self.variables
        }

    def residuals(self, params):
        """Evaluate all residuals.

        In problems that are defined as system of equations, each group is a residual.
        In problems that are defined as sum of squares, each group is the square of a
        residual. In the second case, the sign of the residual is unknown and the
        absolute value is returned.

        Args:
            params: Mapping from the names of the variables to their values.

        Returns:
            Array with one entry per group.

        """
        if set(params) != set(self.variables):
            raise ValueError("The names of the parameters are wrong.")
        values = {**self._fixed, **params}
        elements = {
            name: self._evaluate_element(element, values)
            for name, element in self._elements.items()
        }
        return np.array(
            [self._evaluate_group(n, values, elements) for n in self._groups]
        )

    def _evaluate_element(self, element, values):
        key = ("element", element["type"] or self._default_types["element"])
        names = {k: values[variable] for k, variable in element["variables"].items()}
        internal = {
            name: sum(weight * names[k] for k, weight in terms.items())
            for name, terms in self._internal_variables.get(key, {}).items()
        }
        return self._evaluate_function(
            key, {**names, **internal, **element["parameters"]}
        )

    def _evaluate_group(self, name, values, elements):
        group = self._groups[name]
        value = -self._constants.get(name, self._default_constant)
        value += sum(weight * values[v] for v, weight in group["linear"].items())
        value += sum(weight * elements[e] for e, weight in group["elements"])
        group_type = group["type"] or self._default_types.get("group")
        if group_type is not None:
            variable = self._group_variables[group_type]
            value = self._evaluate_function(("group", group_type), {variable: value})
        value /= group["scale"]
        return value if group["is_equation"] else math.sqrt(value)

    def _evaluate_function(self, key, names):
        names = {name.upper(): value for name, value in names.items()}
        for condition, target, expression in self._functions[key]:
            if condition is None or names[condition[0]] == condition[1]:
                names[target] = _evaluate(expression, names)
        return names["function value"]

    # ==================================================================================
    # Read the definition of the problem
    # ==================================================================================

    def _parse_block(self, loop_variable):
        """Convert lines into a tree of statements and loops.

        ``OD`` ends the innermost loop and ``ND`` ends all loops.

        """
        block = []
        while self._lines:
            line = self._lines.pop(0)
            fields = _split_into_fields(line)
            if line[0] != " ":
                section = next(s for s in SECTIONS if line.startswith(s))
                block.append(("section", section))
            elif fields[0] == "DO":
                _, variable, start, _, stop, _ = fields
                step = "1"
                if self._lines and _split_into_fields(self._lines[0])[0] == "DI":
                    step = _split_into_fields(self._lines.pop(0))[2]
                body, all_loops_end = self._parse_block(loop_variable=variable)
                block.append(("loop", variable, start, stop, step, body))
                if all_loops_end and loop_variable is not None:
                    return block, True
            elif fields[0] in ("OD", "ND"):
                if loop_variable is None:
                    raise ValueError("End of a loop without a loop.")
                return block, fields[0] == "ND"
            else:
                block.append(("statement", fields))
        return block, True

    def _run(self, block):
        for kind, *content in block:
            if kind == "section":
                self._section = content[0]
            elif kind == "statement":
                self._run_statement(content[0])
            else:
                variable, start, stop, step, body = content
                step = self._get_integer(step)
                stop = self._get_integer(stop) + (1 if step > 0 else -1)
                for value in range(self._get_integer(start), stop, step):
                    self._parameters[variable] = value
                    self._run(body)

    def _run_statement(self, fields):
        code = fields[0]
        if re.fullmatch(r"[IRA][ERASMDFI=+\-*/(]", code):
            self._set_parameter(fields)
            return
        handlers = {
            "VARIABLES": self._add_variable,
            "GROUPS": self._add_to_group,
            "CONSTANTS": self._add_constant,
            "BOUNDS": self._add_bound,
            "START POINT": self._add_start_value,
            "ELEMENT TYPE": self._ignore,
            "ELEMENT USES": self._add_to_element,
            "GROUP TYPE": self._add_group_type,
            "GROUP USES": self._add_group_use,
            "OBJECT BOUND": self._ignore,
        }
        handlers[self._section](fields)

    def _set_parameter(self, fields):
        code, name, first, number, second, _ = fields
        name = self._expand(name)
        operation = code[1]
        if operation == "E":
            value = _to_float(number)
            if name in self._overrides:
                value = self._overrides[name]
                self._unused_overrides.discard(name)
        elif operation in "RI=":
            value = self._get_parameter(first)
        elif operation == "A":
            value = self._get_parameter(first) + _to_float(number)
        elif operation == "S":
            value = _to_float(number) - self._get_parameter(first)
        elif operation == "M":
            value = self._get_parameter(first) * _to_float(number)
        elif operation == "D":
            value = _to_float(number) / self._get_parameter(first)
        elif operation == "F":
            value = FUNCTIONS[first](_to_float(number))
        elif operation == "(":
            value = FUNCTIONS[first](self._get_parameter(second))
        else:
            binary = {
                "+": operator.add,
                "-": operator.sub,
                "*": operator.mul,
                "/": operator.truediv,
            }
            value = binary[operation](
                self._get_parameter(first), self._get_parameter(second)
            )
        self._parameters[name] = int(value) if code[0] == "I" else float(value)

    def _add_variable(self, fields):
        # The other fields can contain a scale of the variable, which is only a hint for
        # optimizers and does not change the problem.
        self._variables.setdefault(self._expand(fields[1]))

    def _add_to_group(self, fields):
        group = self._groups.setdefault(
            self._expand(fields[1]),
            {
                "is_equation": fields[0].endswith("E"),
                "linear": {},
                "elements": [],
                "scale": 1.0,
                "type": None,
            },
        )
        for name, value in self._get_pairs(fields):
            if name == "'SCALE'":
                group["scale"] = value
            else:
                self._check_is_known(name, self._variables)
                group["linear"][name] = group["linear"].get(name, 0.0) + value

    def _add_constant(self, fields):
        for name, value in self._get_pairs(fields):
            if name == "'DEFAULT'":
                self._default_constant = value
            else:
                self._check_is_known(name, self._groups)
                self._constants[name] = value

    def _add_bound(self, fields):
        code, _, name, number, parameter, _ = fields
        short = {"FR": "R", "LO": "L", "UP": "U", "FX": "X", "MI": "M", "PL": "P"}
        kind = short.get(code, code[-1])
        name = self._expand(name)
        lower, upper = self._bounds.get(name, self._default_bounds)
        if kind == "R":
            lower, upper = -math.inf, math.inf
        elif kind == "M":
            lower = -math.inf
        elif kind == "P":
            upper = math.inf
        else:
            is_parameter = code.startswith("Z")
            value = (
                self._get_parameter(parameter) if is_parameter else _to_float(number)
            )
            lower = value if kind in "LX" else lower
            upper = value if kind in "UX" else upper
        if name == "'DEFAULT'":
            self._default_bounds = (lower, upper)
        else:
            self._check_is_known(name, self._variables)
            self._bounds[name] = (lower, upper)

    def _add_start_value(self, fields):
        # A file can contain several sets of start values. The first one is the default.
        self._name_of_start = self._name_of_start or fields[1]
        if fields[1] != self._name_of_start:
            return
        for name, value in self._get_pairs(fields):
            if name == "'DEFAULT'":
                self._default_start = value
            else:
                self._check_is_known(name, self._variables)
                self._start[name] = value

    def _add_to_element(self, fields):
        code, name, key, _, variable, _ = fields
        if name == "'DEFAULT'":
            self._default_types["element"] = key
            return
        element = self._elements.setdefault(
            self._expand(name), {"type": None, "variables": {}, "parameters": {}}
        )
        if code[-1:] == "T":
            element["type"] = key
        elif code[-1:] == "V":
            variable = self._expand(variable)
            # Variables that only occur in elements do not have to be declared before.
            self._variables.setdefault(variable)
            element["variables"][key] = variable
        elif code[-1:] == "P":
            element["parameters"].update(self._get_pairs(fields))
        else:
            raise ValueError(f"Unknown code: {code}")

    def _add_group_type(self, fields):
        code, name, variable, *_ = fields
        if code != "GV":
            raise ValueError("Group parameters are not supported.")
        self._group_variables[name] = variable

    def _add_group_use(self, fields):
        code, name, key, *_ = fields
        if name == "'DEFAULT'":
            self._default_types["group"] = key
            return
        group = self._groups[self._expand(name)]
        if code[-1:] == "T":
            group["type"] = key
        elif code[-1:] == "E":
            group["elements"] += self._get_pairs(fields, default=1.0)
        else:
            raise ValueError(f"Unknown code: {code}")

    def _ignore(self, fields):
        """Skip lines that are not needed to evaluate the residuals."""

    def _get_pairs(self, fields, default=None):
        """Get the pairs of names and values in a line."""
        code, _, first, first_number, second, second_number = fields
        if code.startswith("Z"):
            return [(self._expand(first), self._get_parameter(second))]
        return [
            (self._expand(name), _to_float(number) if number else default)
            for name, number in ((first, first_number), (second, second_number))
            if name and (number or default is not None)
        ]

    def _expand(self, name):
        """Replace the indices in a name by their values, e.g. X(I,J) by X1,2."""
        match = re.fullmatch(r"(.*?)\(([^()]*)\)", name)
        if not match:
            return name
        indices = match[2].split(",")
        return match[1] + ",".join(str(self._get_integer(i)) for i in indices)

    def _get_integer(self, name):
        value = self._parameters.get(name)
        return int(name) if value is None else int(value)

    def _get_parameter(self, name):
        return self._parameters[self._expand(name)]

    @staticmethod
    def _check_is_known(name, known):
        if name not in known:
            raise ValueError(f"Unknown name: {name}")

    # ==================================================================================
    # Read the functions of the elements and groups
    # ==================================================================================

    def _read_functions(self, lines):
        kind, key, is_individual, is_global = None, None, False, False
        global_statements = []
        statements = []
        for line in lines:
            if line[0] != " ":
                word = line.split()[0]
                kind = {"ELEMENTS": "element", "GROUPS": "group"}.get(word, kind)
                is_individual = word == "INDIVIDUALS"
                is_global = word == "GLOBALS"
                if word in ("ELEMENTS", "GROUPS"):
                    global_statements = []
                continue
            if not (is_individual or is_global):
                continue
            code, name, first, first_number, second, second_number = _split_into_fields(
                line
            )
            expression = line[24:]
            if code == "T":
                key = (kind, name)
                statements = list(global_statements)
                self._functions[key] = statements
            elif code == "R":
                terms = self._internal_variables.setdefault(key, {}).setdefault(
                    name, {}
                )
                for variable, number in (
                    (first, first_number),
                    (second, second_number),
                ):
                    if variable:
                        terms[variable] = _to_float(number)
            elif code in ("A", "F", "I", "E"):
                # I and E are assignments that depend on a logical variable.
                condition = (name.upper(), code == "I") if code in ("I", "E") else None
                target = {"A": name, "F": "function value"}.get(code, first)
                target = target.upper() if code != "F" else target
                target_list = global_statements if is_global else statements
                target_list.append([condition, target, expression])
                last = target_list[-1]
            elif code in ("A+", "F+", "I+", "E+"):
                last[2] += expression
            # The remaining codes G and H define derivatives.

        for statements in self._functions.values():
            for i, (condition, target, expression) in enumerate(statements):
                if isinstance(expression, str):
                    statements[i] = (condition, target, _parse_expression(expression))


def _split_into_fields(line):
    line = line.ljust(61)
    columns = [(1, 3), (4, 14), (14, 24), (24, 36), (39, 49), (49, 61)]
    return [line[start:stop].strip() for start, stop in columns]


def _to_float(number):
    return float(number.upper().replace("D", "E"))


def _parse_expression(expression):
    """Parse a Fortran expression. The syntax of the relevant subset equals Python."""
    expression = re.sub(r"(?<=[0-9.])D(?=[+-]?[0-9])", "E", expression.upper())
    return ast.parse(expression.strip(), mode="eval").body


def _evaluate(node, names):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.UnaryOp):
        return OPERATORS[type(node.op)](_evaluate(node.operand, names))
    if isinstance(node, ast.BinOp):
        left, right = _evaluate(node.left, names), _evaluate(node.right, names)
        if (
            isinstance(node.op, ast.Div)
            and isinstance(left, int)
            and type(right) is int
        ):
            raise ValueError("Divisions of integers differ between Fortran and Python.")
        return OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.Compare):
        left, right = node.left, node.comparators[0]
        return OPERATORS[type(node.ops[0])](
            _evaluate(left, names), _evaluate(right, names)
        )
    if isinstance(node, ast.Call):
        return FUNCTIONS[node.func.id](*[_evaluate(a, names) for a in node.args])
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")
