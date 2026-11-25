"""The built-in rule library: strings, integers and floats."""

from __future__ import annotations

import re
import time
import unicodedata

from dboost_project.expansion.spec import RuleSpec, rule

# a leading "s" is absorbed along with the digits after it, so "s00001" collapses
_NUMBERS = re.compile(r"(^s)?\d+")

_EMAIL = re.compile(
    r"^[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+"
    r"@[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
    r"(?:\.(?P<ext>[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?))*$"
)


@rule("string_case", str, ("upper case", "lower case", "title case"))
def string_case(s: str) -> tuple:
    return (s.isupper(), s.islower(), s.istitle())


@rule("string_is_digit", str, ("is digit",))
def string_is_digit(s: str) -> tuple:
    return (s.isdigit(),)


@rule("length", str, ("length",))
def length(s: str) -> tuple:
    return (len(s),)


@rule("signature", str, ("signature",))
def signature(s: str) -> tuple:
    return (",".join(map(unicodedata.category, s)),)


@rule("strp", str, ("strp",))
def strp(s: str) -> tuple:
    return (_NUMBERS.sub("<num>", s),)


@rule("email_checks", str, ("simple email check",))
def email_checks(s: str) -> tuple:
    return (_EMAIL.match(s) is not None,)


@rule("email_domain", str, ("email domain",))
def email_domain(s: str) -> tuple:
    match = _EMAIL.match(s)
    # a dotless address matches the validator but has no extension, and this
    # raises. Known defect in the reference, reproduced deliberately
    return ((match.group("ext").lower() if match else "NONE"),)


@rule("id", str, ("id",))
def identity(s: str) -> tuple:
    return (s,)


@rule("empty", str, ("empty",))
def empty(s: str) -> tuple:
    return (s == "" or s.isspace(),)


STRING_RULES: tuple[RuleSpec, ...] = (
    string_case,
    string_is_digit,
    length,
    signature,
    strp,
    email_checks,
    email_domain,
    identity,
    empty,
)


@rule("int_id", int, ("id",))
def int_identity(x: int) -> tuple:
    return (x,)


@rule("int_kill", int, ("nil",))
def int_kill(x: int) -> tuple:
    return (None,)


# the fields of a broken-down timestamp, in strftime order
_DATE_PARTS = ("tm_year", "tm_mon", "tm_mday", "tm_hour", "tm_min", "tm_sec", "tm_wday", "tm_yday")


@rule("unix2date", int, _DATE_PARTS)
def unix2date(timestamp: int) -> tuple:
    broken_down = time.gmtime(timestamp)
    return (getattr(broken_down, part) for part in _DATE_PARTS)


@rule("is_weekend", int, ("is weekend",))
def is_weekend(timestamp: int) -> tuple:
    return (time.gmtime(timestamp).tm_wday in (5, 6),)


def bit_rule(*positions: int) -> RuleSpec:
    features = tuple(f"bit {position}" for position in positions)

    @rule("bits", int, features)
    def bits(x: int) -> tuple:
        return ((x >> position) & 1 for position in positions)

    return bits


def div_rule(*divisors: int) -> RuleSpec:
    features = tuple(f"div {divisor}" for divisor in divisors)

    @rule("div", int, features)
    def div(x: int) -> tuple:
        return (x % divisor == 0 for divisor in divisors)

    return div


def mod_rule(*moduli: int) -> RuleSpec:
    features = tuple(f"mod {modulus}" for modulus in moduli)

    @rule("mod", int, features)
    def mod(x: int) -> tuple:
        return (x % modulus for modulus in moduli)

    return mod


BITS = bit_rule(0, 1, 2, 3, 4, 5)
DIV = div_rule(3, 5)
MOD = mod_rule(10)

INT_RULES: tuple[RuleSpec, ...] = (
    int_identity,
    int_kill,
    unix2date,
    is_weekend,
    BITS,
    DIV,
    MOD,
)


@rule("float_id", float, ("id",))
def float_identity(f: float) -> tuple:
    return (f,)


@rule("unix2date_float", float, _DATE_PARTS)
def unix2date_float(timestamp: float) -> tuple:
    return unix2date.func(int(timestamp))


@rule("fracpart", float, ("frac part",))
def fracpart(x: float) -> tuple:
    return (x - int(x),)


FLOAT_RULES: tuple[RuleSpec, ...] = (float_identity, unix2date_float, fracpart)

BUILTIN_RULES: tuple[RuleSpec, ...] = STRING_RULES + INT_RULES + FLOAT_RULES