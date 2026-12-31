"""Laedt Fell und Boden aus den JSON-Dateien in design/."""

import json
import re

from .robot_model import PROJECT_DIR


SETS_DIR = PROJECT_DIR / "design" / "sets"
DEFAULT_SET = "australia"


class Design:
    """Werte einer JSON-Datei, erreichbar ueber Pfade wie "colors.shell"."""

    def __init__(self, path):
        self.path = path
        with open(path, encoding="utf-8") as file:
            self.values = json.load(file)

    def __getitem__(self, key):
        value = self.values
        for part in key.split("."):
            try:
                value = value[int(part) if isinstance(value, list) else part]
            except (KeyError, IndexError, TypeError, ValueError):
                raise KeyError(f"{self.path}: Wert '{key}' fehlt") from None
        return value

    def glsl(self, source):
        """Ersetzt @pfad@ im Shader durch Zahl oder Vektor aus der Datei."""
        def literal(match):
            value = self[match[1]]
            numbers = value if isinstance(value, list) else [value]
            try:
                numbers = [repr(float(number)) for number in numbers]
            except (TypeError, ValueError):
                raise ValueError(
                    f"{self.path}: '{match[1]}' muss aus Zahlen bestehen"
                ) from None
            if isinstance(value, list):
                return f"vec{len(numbers)}({', '.join(numbers)})"
            return f"({numbers[0]})"

        return re.sub(r"@([\w.]+)@", literal, source)


def available_sets():
    return sorted(path.stem for path in SETS_DIR.glob("*.json"))


def load_set(name):
    """Fell und Boden des Sets. Die Pfade gelten ab der Datei des Sets."""
    if name not in available_sets():
        raise ValueError(
            f"Set '{name}' gibt es nicht, vorhanden: "
            + ", ".join(available_sets())
        )
    design_set = Design(SETS_DIR / f"{name}.json")
    return tuple(
        Design((SETS_DIR / design_set[part]).resolve())
        for part in ("dog", "floor")
    )
