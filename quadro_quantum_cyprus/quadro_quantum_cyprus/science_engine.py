"""
science_engine.py
Basic science engine for Anjay AI.
"""

import sympy as sp
import numpy as np
import math
from sympy import *

__all__ = [
    "sp",
    "np",
    "math",
    "simplify_expr",
    "solve_equation",
    "differentiate",
    "integrate_expr",
    "matrix_info",
]

def simplify_expr(expr):
    expr = sympify(expr)
    return simplify(expr)

def solve_equation(expr, var="x"):
    v = symbols(var)
    expr = sympify(expr)
    return solve(expr, v)

def differentiate(expr, var="x"):
    v = symbols(var)
    expr = sympify(expr)
    return diff(expr, v)

def integrate_expr(expr, var="x"):
    v = symbols(var)
    expr = sympify(expr)
    return integrate(expr, v)

def matrix_info(M):
    M = Matrix(M)
    return {
        "shape": M.shape,
        "rank": M.rank(),
        "determinant": M.det() if M.rows == M.cols else None,
        "eigenvalues": M.eigenvals() if M.rows == M.cols else None,
    }
