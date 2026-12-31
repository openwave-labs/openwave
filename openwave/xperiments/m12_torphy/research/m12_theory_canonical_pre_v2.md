# M12 TorPhy (Torus Physics): theory canonical (draft)

> Canonical when later documents in this column disagree. Drafted by the
> maintainers at scaffold time (2026-12-14) from the application thread
> ([discussion #790](https://github.com/openwave-labs/openwave/discussions/790)),
> where the author wrote out the pinned system and answered the admission
> questions. The author owns it: corrections by pull request. It records what the
> column is scored against and what is not claimed. Nothing on this page is an
> in-platform result.

## 1. Specification of record, and the pin

| Item | Value |
| --- | --- |
| The pinned system | The field system of the author's comment of 2026-12-13 on discussion #790 ([discussioncomment-20352365](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20352365)), restated in § 3 |
| The generator and the scope | The author's answers of 2026-12-13 to the admission questions ([discussioncomment-20374344](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20374344)): the energy function of § 3 as the model's own generator, the action of § 3, the stepping scheme's axis stage (§ 4), and the scope of § 5 to § 7 |
| Hashes of the two comments | SHA-256 of each comment's `body` field exactly as the GitHub GraphQL API returned it (UTF-8, CRLF line endings kept, nothing canonicalized): `7447f60142dbadc8999bbd3e711a1096226e0f02247310d6948be6d78714ba76` (20352365, 3,925 bytes) and `f41e5b6d19d3fbc0c27bdf9845d3d07e8422c7739bf5b0b1a6ab0e1b27925101` (20374344, 3,027 bytes). A verbatim copy of the thread is in [`archive/d790/`](archive/d790/_INDEX.md) |
| The author's implementation | Private: commit `d8feec0f2b5029b32ee7809f97ac0be1115da183` of the author's laboratory repository (`torus_fiz/t3/em.py`, `T3KernelEM.step`), absent from the public repository (the author's statement). Not read by the maintainers |
| The author's public repository | [fiedorowiczsz-eng/torus-physics](https://github.com/fiedorowiczsz-eng/torus-physics), pinned at release v2.6.0, [`7edbceb`](https://github.com/fiedorowiczsz-eng/torus-physics/tree/7edbceb996451bae17f91d01629939fb9b14bfe8), for the papers and for the record of the withdrawn description (§ 8) |
| Refereed status | The papers are published in the author's repository and on the author's site. The application names no refereed venue |

**One candidate at a time.** The column scores the system of § 3. A changed
equation, an added term or a different lattice is a new candidate, with its
ancestry kept visible (admission term 6). Moving the pin is a pull request that
says what changed.

## 2. Arena

A periodic lattice of $N_x \times N_y \times N_z$ sites, in units where $\hbar$ and
the lattice spacing are 1. Each site $r$ carries a pair of complex amplitudes
$z_r \in \mathbb{C}^2$, with density $\rho_r = z_r^\dagger z_r$. Each link from $r$
along axis $\mu$ carries two real fields, the potential $A_{r\mu}$ and the electric
field $E_{r\mu}$, in temporal gauge. A fixed neutralizing background of density
$\bar\rho$, the initial spatial mean of $\rho$, enters the constraint.

The lattice, its dimension, the spatial coupling and the Maxwell term are
postulates. Deriving them from a single pair is open (the author's statement).

## 3. Dynamics

Tier 1 in the terms of [`ONBOARDING_MODELS.md`](../../../../ONBOARDING_MODELS.md#fit-scorecard):
an action principle, here in its phase-space form. The author adopts the energy
function below, with each plaquette counted once, as the continuous-time generator
of the candidate.

Write $r+\mu$ for the next site along $\mu$ and $U_{r\mu} = e^{iqA_{r\mu}}$. The
evolution equations, as the author wrote them:

```math
\begin{aligned}
F_{r\mu\nu} &= A_{r\mu} + A_{r+\mu,\nu} - A_{r+\nu,\mu} - A_{r\nu} \\
j_{r\mu} &= 2\kappa \ \mathrm{Im}\left( z_r^\dagger U_{r\mu}^{*} z_{r+\mu} \right) \\
i \dot z_r &= \kappa \sum_\mu \left( 2 z_r - U_{r\mu}^{*} z_{r+\mu} - U_{r-\mu,\mu} z_{r-\mu} \right) + \lambda \rho_r z_r \\
\dot A_{r\mu} &= -E_{r\mu} \\
\dot E_{r\mu} &= \sum_{\nu \ne \mu} \left( F_{r\mu\nu} - F_{r-\nu,\mu\nu} \right) - q j_{r\mu}
\end{aligned}
```

The constraint (Gauss's law), imposed on the initial state:

```math
\sum_\mu \left( E_{r\mu} - E_{r-\mu,\mu} \right) = q \left( \rho_r - \bar\rho \right)
```

The generator, with one plaquette term per pair $\mu \lt \nu$:

```math
H = \frac{1}{2} \sum_{r,\mu} E_{r\mu}^2 + \frac{1}{2} \sum_{r} \sum_{\mu \lt \nu} F_{r\mu\nu}^2 + \kappa \sum_{r,\mu} \lVert z_{r+\mu} - U_{r\mu} z_r \rVert^2 + \frac{\lambda}{2} \sum_r \rho_r^2
```

The action, in temporal gauge with $\Pi = -E$ as the momentum of $A$ (the
author's answer of 2026-12-13):

```math
S = \int dt \left[ \frac{i}{2} \sum_r \left( z_r^\dagger \dot z_r - \dot z_r^\dagger z_r \right) - \sum_{r,\mu} E_{r\mu} \dot A_{r\mu} - H \right]
```

Its stationary points are $i \dot z_r = \partial H / \partial z_r^\dagger$,
$\dot A_{r\mu} = -\partial H / \partial E_{r\mu}$ and
$\dot E_{r\mu} = \partial H / \partial A_{r\mu}$, which are the evolution equations
above. The constraint is not an equation of motion of this action. It is imposed
at the start and carried by the flow.

The free coefficients are $\kappa$, $\lambda$ and $q$. Both components carry the
same charge. There is no second link group, no Skyrme term, no external drive and
no relaxation.

**Maintainer checks at admission and scaffold.** Identities evaluated at fixed
states, nothing stepped in time; not platform results, and no cell rests on them.

| Check | Result |
| --- | --- |
| Time derivative of the constraint, from the right-hand sides, at a random state | Zero to rounding |
| Continuity, $\dot\rho_r$ plus the lattice divergence of $j$ | Zero to rounding |
| The evolution equations as Hamilton equations of $H$ | Hold, by finite differences of $H$ |
| Gauge covariance of the right-hand sides | Holds to rounding |
| Time derivative of the total norm $\sum_r \rho_r$ | Zero to rounding |
| The Euler-Lagrange equations of $S$ for a generic $H$ (symbolic) | $i \dot z = \partial H / \partial z^\dagger$, $\dot A = -\partial H / \partial E$, $\dot E = \partial H / \partial A$ |

## 4. The stepping scheme

The author's discrete evolution, a symmetric splitting that approximates the flow
of $H$ to second order in the step $h$. One step applies eleven exact subflows in
the order P, B, X, Y, Z, S, Z, Y, X, B, P, each for $h/2$ except S for $h$.

| Stage | What it does |
| --- | --- |
| P | Advances $A$ by $-E$ times the stage length |
| B | Adds the plaquette force to $E$ |
| X, Y, Z | The exact flow of the whole covariant hopping operator of that axis at fixed $A$, all bonds at once; that axis of $E$ changes by $-q$ times the time integral of the oriented current over the same stage |
| S | Multiplies $z_r$ by $e^{-ih\lambda\rho_r}$ |

Arithmetic is IEEE double precision. The author's own code carries roundoff guards
for "line closure and total norm"; the author asks that M12.1's checks G2 and G3
read the raw evolution, with no projection and no norm reset (the author's answer
of 2026-12-13).

## 5. Particle and charge

**Particle.** None claimed on this pin: the author has no derivation of a
persistent particle on the pinned system. By the author's criterion, a particle candidate
would have to stay localized, with finite size and excess energy, in free
evolution, after perturbations and as the box grows.

**Charge.** Assigned: both components carry the same coupling $q$, an input, and
the source of the electric field is $q(\rho - \bar\rho)$. The author has no
derivation of the unit of charge on this pin.

## 6. The ledger: inputs, calibration targets, predictions

| Kind | On the pinned system |
| --- | --- |
| Inputs (the author's list) | The periodic three-dimensional lattice, time, the two complex amplitudes, the link fields, the Maxwell term, $\kappa$, $\lambda$, $q$, the initial state and the fixed neutralizing background |
| Calibration targets | None |
| Predictions | None filed on the pinned system |

The constants in the application (the coupling at $m = 1/5$, the lepton ratios at
phase 2/9, $6\pi^5$, the exponential metric's values) belong to formulas the author
places outside the candidate (§ 8). Their own ledger is the application's, with
the maintainers' first-pass count in [`m12_background.md`](m12_background.md) § 4.

## 7. The row map, as filed

No row is addressed by a result on the pinned system. After certification the
author would first check the full three-dimensional coupling. The first physical
targets the author names:

| Target | `MODELS.md` row | What would count against it (the author's statement) |
| --- | --- | --- |
| Transverse electromagnetic propagation in vacuum | EM waves (Maxwell) | A gap that persists in the long-wavelength vacuum limit |
| The electrostatic potential | Electric force (Coulomb 1/r, electrostatics) | No stable 1/r range for a resolved source |

The Maxwell term is supplied (the author's statement), so § 9's rule on declared
pieces applies to both rows. The other rows carry what the pinned system does not
address, in [`MODELS.md` § TorPhy (M12)](../../../../MODELS.md#torphy-m12).

**The vacuum of the first target (the author's definition, 2026-12-29).** For the
transverse propagation test the author defines the vacuum as the matter-free state:
$z_r = (0, 0)$, $\bar\rho = 0$ and $A = E = 0$ before the electromagnetic
perturbation, with $\kappa$ and $q$ unchanged
([reply of 2026-12-29](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20889447)).
The maintainers' comment of 2026-12-15
([discussioncomment-20433628](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20433628))
gave the transverse branch about a uniform background of density $\bar\rho$ as
$\omega_T^2 = K + 2\kappa q^2 \bar\rho$ (there $K = 2 - 2\cos k$, for a wave number $k$), with a gap of 0.5 at $\kappa = q = 1/2$ and
$\bar\rho = 1$ that closes where $\bar\rho$ is zero. The author agrees with that gap
and reads that background of positive density as a material medium. For the matter-free
state the author gives the linearized branch as $\omega_T^2 = K$, with no gap in the
long-wavelength limit. The maintainers therefore do not place the gap at positive
density against this target.

## 8. Outside the candidate, and its ancestry

**Declared beside the pinned system** (the author's statements on the thread):
the application's two checks (the coupling at $m = 1/5$ with the lepton ratios and
the reactor angle at phase 2/9; the exponential clock metric with its core), the
closed-form invariants, the exponential clock metric, and the standalone
potentials. None of them is scored. The single-site four-line update of Paper 0
is local kinematics and creates no space and no neighbor coupling (the author's
statement).

**Ancestry.** The process first named on the thread (a lattice in several
dimensions with $U(1)$ and $U(2)$ links and a Skyrme term) did not match the code
at its pin, which held a one-dimensional ring with fixed links. The author
confirmed the reading, withdrew the description, and documented the ring in
[Paper 0 § 5 at v2.6.0](https://github.com/fiedorowiczsz-eng/torus-physics/blob/7edbceb996451bae17f91d01629939fb9b14bfe8/papers/PAPER0_PRIMORDIAL_CREATION_UNIT.md#L105-L122).
The pinned system of § 3 replaced it. The history is in
[`m12_background.md`](m12_background.md) § 4.

## 9. Consumption rules: how this column is scored

These rules are drawn from the admission reply
([discussioncomment-20368182](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20368182)),
the review standards, and [the bar](../../../../MODELS.md#summary-status): "A cell reports what the
model's own process returns."

| Rule | Statement |
| --- | --- |
| A declared or supplied piece is inherited | A property fixed by what the model declares before any run is recorded in the cell's text and earns no icon of its own. The precedents are M9's installed Standard Model rows and M8's imported Einstein equations, in [`MODELS.md`](../../../../MODELS.md) |
| What moves a row | Its observable computed on the pinned system in-platform, with the supplied pieces named. Who decides, and at which status, is the next row |
| Who decides a cell | The maintainers, at review, one cell at a time, from the artifact ([`dev_docs/PR_REVIEW_STANDARDS.md`](../../../../dev_docs/PR_REVIEW_STANDARDS.md) § 7) |
| Strength clauses | The Coulomb, Newton and cosmology rows credit a strength only when it follows from the model's own mechanism, never fitted or supplied (the rows' own simplest tests) |
| A calibrated value is a calibration | It is labeled as one and earns no credit for the values it was fitted to ([`ONBOARDING_MODELS.md`](../../../../ONBOARDING_MODELS.md) § 1.1) |
| The author's map is not the platform's score | Statuses on the author's own site or papers are the author's estimates. The platform's claims are the cells in `MODELS.md` and the scripts behind them |

## 10. Falsifiers

On the pinned system, the two of § 7. On the objects outside the candidate, the
application lists five (the black-hole shadow at $2eM$, a two-pulse
gravitational-wave detector asymmetry, the deuteron quadrupole sign in a full
three-dimensional relaxation, the reactor angle, second-order light deflection);
they are the author's and are not scored here.

## 11. Open, and author-gated

| Item | State |
| --- | --- |
| The postulates | The lattice, its dimension, the spatial coupling and the Maxwell term are postulated; their derivation from a single pair is open |
| A particle | None claimed on this pin. Which configuration is first tested against the author's criterion (§ 5) is the author's program |
| The first row | The author's order: the full three-dimensional coupling, then the two targets of § 7, as tasks the author creates on [`m12_roadmap.md`](m12_roadmap.md) |
