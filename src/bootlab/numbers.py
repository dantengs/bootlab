"""Exact numbers: decimal strings in, exact decimal strings out, and small rational expressions.

Every number that reaches a program is written as the exact decimal it stands for. bt reads JSON numbers
as exact decimals (Projects.ParamsFile.Dec), so a JSON number must be written as its digits, never as a
Python float: `dumps` writes a `Num` as a bare JSON number.
"""
import json
import re
from collections import deque
from fractions import Fraction
from operator import add, mul, sub, truediv


def frac(text) -> Fraction:
    """An exact number from a decimal string such as "0.518149", "1e-40" or "3/10"."""
    return Fraction(str(text).strip())


def decimal_text(q: Fraction) -> str:
    """q as an exact decimal; a q with no finite decimal expansion is an error."""
    d = q.denominator
    twos = fives = 0
    while d % 2 == 0:
        d //= 2
        twos += 1
    while d % 5 == 0:
        d //= 5
        fives += 1
    if d != 1:
        raise ValueError(f"{q} has no finite decimal expansion; write it as a finite decimal")
    k = max(twos, fives)
    n = q.numerator * 10 ** k // q.denominator
    digits = str(abs(n)).rjust(k + 1, "0")
    if k:
        digits = digits[:-k] + "." + digits[-k:]
    return ("-" if n < 0 else "") + digits


class Num(str):
    """A decimal string to be written as a JSON number."""


_MARKER = re.compile(r'"\\u0000(num[0-9]+)\\u0000"')


def dumps(obj, indent=1) -> str:
    """json.dumps that writes each Num as a bare number with all its digits."""
    raw = {}

    def mark(x):
        if isinstance(x, Num):
            key = f"num{len(raw)}"
            raw[key] = str(x)
            return f"\0{key}\0"
        if isinstance(x, dict):
            return {k: mark(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [mark(v) for v in x]
        return x

    text = json.dumps(mark(obj), indent=indent, ensure_ascii=False)
    return _MARKER.sub(lambda m: raw.get(m[1], m[0]), text) if raw else text


# ---------------------------------------------------------------- expressions

_TOKEN = re.compile(r"\s*(?:(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)|(?P<name>[A-Za-z_][A-Za-z0-9_]*)|(?P<op>[-+*/()]))")
_BINARY = {"+": add, "-": sub, "*": mul, "/": truediv}


class Expr:
    """A rational expression of numbers and parameter names with + - * / and brackets."""

    def __init__(self, text):
        self.text = str(text)
        self.names = []
        self._tokens = self._tokenize(self.text)
        self._tokens.append((None, None))
        self._tree = self._sum()
        if len(self._tokens) != 1:
            raise ValueError(f"cannot read {self.text!r}")
        del self._tokens

    @staticmethod
    def _tokenize(text):
        tokens, i = deque(), 0
        while i < len(text):
            m = _TOKEN.match(text, i)
            if not m:
                if text[i:].isspace():
                    break
                raise ValueError(f"cannot read {text!r} at {text[i:]!r}")
            tokens.append((m.lastgroup, m.group(m.lastgroup)))
            i = m.end()
        return tokens

    def _sum(self):
        node = self._product()
        while self._tokens[0][1] in ("+", "-"):
            node = (self._tokens.popleft()[1], node, self._product())
        return node

    def _product(self):
        node = self._unary()
        while self._tokens[0][1] in ("*", "/"):
            node = (self._tokens.popleft()[1], node, self._unary())
        return node

    def _unary(self):
        kind, value = self._tokens.popleft()
        if value == "-":
            return ("neg", self._unary())
        if value == "+":
            return self._unary()
        if kind == "num":
            return ("num", Fraction(value))
        if kind == "name":
            if value not in self.names:
                self.names.append(value)
            return ("name", value)
        if value == "(":
            node = self._sum()
            if self._tokens.popleft()[1] != ")":
                raise ValueError(f"unbalanced brackets in {self.text!r}")
            return node
        raise ValueError(f"cannot read {self.text!r}")

    def value(self, env) -> Fraction:
        def ev(n):
            tag = n[0]
            if tag == "num":
                return n[1]
            if tag == "name":
                return env[n[1]]
            if tag == "neg":
                return -ev(n[1])
            return _BINARY[tag](ev(n[1]), ev(n[2]))
        return ev(self._tree)
