"""What a rule is: a name, one input type, its feature names, and a function."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from dboost_project.values import Cell, FeatureValue

RuleFunc = Callable[[Cell], Iterable[FeatureValue]]


@dataclass(frozen=True, slots=True)
class RuleSpec:
    name: str
    input_type: type
    feature_names: tuple[str, ...]
    func: RuleFunc

    def apply(self, cell: Cell) -> tuple[FeatureValue, ...]:
        # rules may return any iterable, and several builtins return generators
        values = tuple(self.func(cell))
        # the declared names and the returned values have to line up, or every
        # feature after this one is silently attributed to the wrong column
        if len(values) != len(self.feature_names):
            raise ValueError(
                f"{self.name} returned {len(values)} values "
                f"for {len(self.feature_names)} features"
            )
        return values


def rule(
    name: str, input_type: type, feature_names: Iterable[str]
) -> Callable[[RuleFunc], RuleSpec]:
    """Decorator binding a function to a name, an input type and its features."""

    def bind(func: RuleFunc) -> RuleSpec:
        return RuleSpec(
            name=name,
            input_type=input_type,
            feature_names=tuple(feature_names),
            func=func,
        )

    return bind