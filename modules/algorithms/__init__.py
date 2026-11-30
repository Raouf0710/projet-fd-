"""Registre automatique : tout fichier de ce dossier définissant une classe `Algorithm` est détecté."""
import importlib
import pkgutil

from modules.algorithms.base import Algorithm


def registry():
    for module in pkgutil.iter_modules(__path__):
        importlib.import_module(f"{__name__}.{module.name}")
    algorithms = sorted((cls() for cls in Algorithm.__subclasses__()), key=lambda a: a.order)
    return {a.key: a for a in algorithms}
