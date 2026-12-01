from dataclasses import dataclass


@dataclass
class Param:
    """Description d'un paramètre ; l'interface génère le widget correspondant."""
    name: str
    label: str
    kind: str  # "int", "float", "choice", "bool", "text"
    default: object
    minimum: float = None
    maximum: float = None
    options: list = None
    help: str = None
    step: float = None
    fmt: str = None
