"""Safe calculator tool. LLMs are unreliable at arithmetic on 4-5 digit numbers, so every growth
rate, margin or difference in an answer must come from here. Only arithmetic is allowed: the
expression is parsed with `ast` and evaluated node by node, never with eval()."""
from __future__ import annotations

import ast
import operator as op

_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow, ast.Mod: op.mod}
_UNARY = {ast.UAdd: op.pos, ast.USub: op.neg}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("exponent too large")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")


def calculate(expression: str) -> dict:
    """Evaluate an arithmetic expression. Thousands separators like 4,120 are accepted."""
    expr = expression.replace(",", "").replace("%", "/100").strip()
    if len(expr) > 200:
        return {"error": "expression too long"}
    try:
        value = _eval(ast.parse(expr, mode="eval"))
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as err:
        return {"expression": expression, "error": str(err)}
    return {"expression": expression, "result": round(float(value), 6)}
