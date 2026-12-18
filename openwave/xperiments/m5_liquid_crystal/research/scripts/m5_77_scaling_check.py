"""M5.77, the author's rule for the coefficient of the plain gradient term, checked symbolically at the desk.

EQUATIONS. Under a uniform scaling by R of a state in three dimensions, the commutator quartic, the eigenvalue
potential and the plain gradient term K (1/2) tr (dQ)^2 scale as
    E(R) = a / R + b R^3 + c R                                                   (S1)
and per unit length of a line, the cross-section scaled by R,
    E(R) = a / R^2 + b R^2 + G(R) ,   G(R) = g_0 + 2 pi K (l1 - l2)^2 w^2 ln(R_w / R) .   (S2)
In (S2) the plain term does not change with R except through the logarithm of the wall's radius R_w over the core's:
the outer part of a winding phi = w theta of an unequal pair l1, l2, whose density is
    (1/2) tr (dQ)^2 = (l1 - l2)^2 |grad phi|^2 .                                 (S3)

CHECKS, each an assertion that fails on a wrong identity:
  1. (S1) with c = 0 has its minimum at R_0^4 = a / 3b.
  2. At R_0 the gradient and quartic energies of (S1) are equal when c = sqrt(3 a b).
  3. The stationarity of (S1) in R reads E_2 - E_4 + 3 E_0 = 0.
  4. (S3), for Q = U diag(l1, l2) U^T with U the turn by phi(x, y) in the plane.
  5. For the same Q the commutator of the two gradients vanishes.
  6. The stationarity of (S2) in R reads E_0 - E_4 = pi K (l1 - l2)^2 w^2, half the slope of the logarithm.
  7. The control: a wrong coefficient (c = sqrt(a b)) does not pass check 2.
  8. Where the eigenvalues change in space the commutator of 5 is not zero: it is
     (l1 - l2) (grad phi x grad(l1 - l2)) times the generator of the turn.
  9. (S2) without the term has its minimum at R_0^4 = a / b, where the quartic and the potential both equal sqrt(a b).
 10. The direction the term moves the size: dE/dR at R_0 is c for (S1), positive, so the core shrinks, and
     -2 pi K (l1 - l2)^2 w^2 / R_0 for (S2), negative for an unequal pair, so the core grows.

COMMAND: python3 -I m5_77_scaling_check.py
"""
import sympy as sp

a, b, c, R, K, l1, l2, w, Rw, g0 = sp.symbols("a b c R K l1 l2 w R_w g_0", positive=True)
x, y = sp.symbols("x y", real=True)


def main():
    # 1 to 3: three dimensions
    E4, E0, E2 = a / R, b * R ** 3, c * R
    roots = sp.solve(sp.diff(E4 + E0, R), R)
    assert len(roots) == 1 and sp.simplify(roots[0] ** 4 - a / (3 * b)) == 0
    R0 = roots[0]
    c_star = sp.sqrt(3 * a * b)
    assert sp.simplify((E2 - E4).subs({R: R0, c: c_star})) == 0
    assert sp.simplify(R * sp.diff(E4 + E0 + E2, R) - (E2 - E4 + 3 * E0)) == 0
    # 7: the control
    assert sp.simplify((E2 - E4).subs({R: R0, c: sp.sqrt(a * b)})) != 0

    # 4 and 5: the winding of an unequal pair
    phi = sp.Function("phi")(x, y)
    U = sp.Matrix([[sp.cos(phi), -sp.sin(phi)], [sp.sin(phi), sp.cos(phi)]])
    Q = U * sp.diag(l1, l2) * U.T
    dx, dy = Q.diff(x), Q.diff(y)
    density = sp.Rational(1, 2) * ((dx * dx).trace() + (dy * dy).trace())
    assert sp.simplify(density - (l1 - l2) ** 2 * (phi.diff(x) ** 2 + phi.diff(y) ** 2)) == 0
    assert sp.simplify(dx * dy - dy * dx) == sp.zeros(2, 2)

    # 6: a line's cross-section
    L4, L0 = a / R ** 2, b * R ** 2
    G = g0 + 2 * sp.pi * K * (l1 - l2) ** 2 * w ** 2 * sp.log(Rw / R)
    stat = sp.simplify(R * sp.diff(L4 + L0 + G, R) / 2 - (L0 - L4 - sp.pi * K * (l1 - l2) ** 2 * w ** 2))
    assert stat == 0

    # 8: eigenvalues that change in space
    m1, m2 = sp.Function("l1")(x, y), sp.Function("l2")(x, y)
    Qv = U * sp.diag(m1, m2) * U.T
    vx, vy = Qv.diff(x), Qv.diff(y)
    d = m1 - m2
    cross = phi.diff(x) * d.diff(y) - phi.diff(y) * d.diff(x)
    gen = sp.Matrix([[0, -1], [1, 0]])
    assert sp.simplify(vx * vy - vy * vx - d * cross * gen) == sp.zeros(2, 2)
    assert sp.simplify(d * cross) != 0

    # 9 and 10: the line without the term, and the direction of the shift
    line_roots = sp.solve(sp.diff(L4 + L0, R), R)
    assert len(line_roots) == 1 and sp.simplify(line_roots[0] ** 4 - a / b) == 0
    RL = line_roots[0]
    assert sp.simplify(L4.subs(R, RL) - sp.sqrt(a * b)) == 0 and sp.simplify(L0.subs(R, RL) - sp.sqrt(a * b)) == 0
    assert sp.simplify(sp.diff(E4 + E0 + E2, R).subs(R, R0) - c) == 0
    slope_line = sp.diff(L4 + L0 + G, R).subs(R, RL)
    assert sp.simplify(slope_line + 2 * sp.pi * K * (l1 - l2) ** 2 * w ** 2 / RL) == 0

    print("1  minimum without the term, three dimensions: R_0^4 = a / 3b")
    print("2  gradient = quartic at R_0 when c = sqrt(3 a b)")
    print("3  stationarity, three dimensions: E_2 - E_4 + 3 E_0 = 0")
    print("4  (1/2) tr (dQ)^2 = (l1 - l2)^2 |grad phi|^2")
    print("5  the commutator of the two gradients of the winding is zero")
    print("6  stationarity, a line's cross-section: E_0 - E_4 = pi K (l1 - l2)^2 w^2")
    print("7  control: c = sqrt(a b) does not pass check 2")
    print("8  with eigenvalues that change in space the commutator is (l1 - l2) (grad phi x grad(l1 - l2)) J, not zero")
    print("9  minimum without the term, a line: R_0^4 = a / b, quartic = potential = sqrt(a b)")
    print("10 the term shrinks a core in three dimensions and widens a line's core")
    print("all 10 checks met")


if __name__ == "__main__":
    main()
