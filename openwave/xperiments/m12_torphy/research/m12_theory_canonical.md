# M12 TorPhy (Torus Physics) · theory canonical, candidate v2

> This page specifies TorPhy v2 for future M12 tasks. For **every reference from M12.1 or M12.2**, including the equations, step and vacuum, use the [complete pre-v2 specification](m12_theory_canonical_pre_v2.md). Both tasks remain closed on that system. No result or score transfers to v2.

The author updated the candidate on 2026-12-31. The [admission record](archive/d790/_INDEX.md), [onboarding evaluation](m12_background.md) and [roadmap](m12_roadmap.md) preserve the history. The column scores one candidate at a time. A change to the equations, terms or lattice requires a new candidate with explicit ancestry. This page registers no task.

## 1. Identity and ancestry

The [previous specification](https://github.com/openwave-labs/openwave/blob/8ab54e86fd13b1b9dfc9836e76eb02077cc3c1ba/openwave/xperiments/m12_torphy/research/m12_theory_canonical.md) is the complete specification for M12.1 and M12.2. Its [verbatim archival copy](m12_theory_canonical_pre_v2.md) has SHA-256 `3b39dc4afb4e1314bdf6994fbd4e06c98434892985219a4e19da8a321035b739`. The old longitudinal oscillation and coupled-step checks apply only there. The archive preserves the admission history, input ledger, caveats and historical source references. The previous matter-free state had two zero amplitudes. Its noncompact field had a supplied Maxwell term.

TorPhy v2 replaces the matter variables, field energy, coupling, vacuum and integrator together. It retains a periodic cubic spatial lattice, an oriented link phase and continuous Hamiltonian time. It is an effective classical lattice model. The label v2 identifies this candidate independently of any repository release number. The same source serves particle and wave tasks.

| Artifact | Pin |
|---|---|
| `solver_v2.cpp` | SHA-256 `7641caddc1433788650543033de7fcb9d2f00238ca84da4905b7bd7af9ed6f98` |
| Author repository | [`fiedorowiczsz-eng/torus-physics`](https://github.com/fiedorowiczsz-eng/torus-physics/tree/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2), commit [`34a0142595295b6cef38762e62ab3faedf780d79`](https://github.com/fiedorowiczsz-eng/torus-physics/commit/34a0142595295b6cef38762e62ab3faedf780d79), tag [`openwave-m12-v2-freeze`](https://github.com/fiedorowiczsz-eng/torus-physics/tree/openwave-m12-v2-freeze), directory `openwave/m12_v2/` |
| Implementation | [C++17 source](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/solver_v2.cpp), [build and record format](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/README.md), [design history and prior exposure](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/m12_3_design_log.md) |
| [`SOURCE_SHA256SUMS`](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/SOURCE_SHA256SUMS) | SHA-256 `fe7b8afa7407a9bd73b3d4a4174e8ee636123f1ed09ed5f9882408220b080684`. |
| Historical tasks | [M12.1](tasks/m12_1_task_details.md) and [M12.2](tasks/m12_2_task_details.md) remain on the pre-v2 equations and scheme. |
| Code for M12.2 | [Registration](https://github.com/fiedorowiczsz-eng/torus-physics/tree/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2) and [results](https://github.com/fiedorowiczsz-eng/torus-physics/tree/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results) remain pinned independently. |

## 2. State, geometry and signs

Use unit spacing on a periodic cubic lattice of side $n$, volume $M=n^3$. At each dual site $i+(1/2,1/2,1/2)$ the unit quaternion $U$ has independent tangent momentum $P$. On each outgoing primal link keep a real phase lift $\theta=qA$ with conjugate momentum $-E/q$. For an oriented normalized pair $(a,b)$ in the channel eigenbasis the Bloch coordinates are $X=|a|^2-|b|^2=E/S$ and $w=2a\bar b=\sqrt{1-X^2}\exp(i\theta)$. Write $r_e=\sqrt{1-X_e^2}$ for the transverse clock amplitude. Reverse the edge by exchanging the two components. Use the same constants everywhere

$$
q=1/2,\qquad J=S=4,\qquad \alpha=1/16,\qquad m=3,\qquad \kappa=1.
$$

Here $\kappa$ multiplies the geometric coupling. It is unrelated to the old hopping coefficient. The divergence $D$ counts outgoing minus incoming. $C$ is oriented circulation in the cyclic planes $yz,zx,xy$. Thus $DC^T=0$. Let $\phi=\mathrm{Arg}\exp(iC\theta)$ and let $W_f$ be the product of the four oriented raw clocks on face $f$. Equivalently, $W_f=\exp(i\phi_f)\prod_{e\in f}r_e$. A reverse traversal uses $\bar w$. The gauge action is $\theta\mapsto\theta-D^T\chi$. All other stored variables are invariant.

## 3. What selects the two spatial costs

The following is the author's conditional construction of the face rule. The reduced code evolves the resulting clocks directly. It does not simulate the auxiliary apparatus. The name Primordial Creation Unit (PCU) refers to the pair in [Paper 0](../theory/_CITATIONS.md). The interactions below require additional assumptions.

Take three addressable channels with exchange rotations and a returned auxiliary channel. Assume a conditional traceless anti-Hermitian generator for each pair at fixed neighbours. On an oriented square also require compatibility with the same instantaneous velocities on three successive junction pairs $(b_1,a_2),(c_1,b_2),(d_1,c_2)$, each with a common generator for both signs of its first input, for every interior configuration. Here $a,b,c,d$ denote pairs. For $f(a)=\bar a_1 a_2$ an edge velocity reads

$$
(i\delta_a a_1+i m_a a_2,\ i\bar m_a a_1-i\delta_a a_2).
$$

Comparing the two signs at a junction equates the diagonal coefficients and gives $m_a f(a)=m_b f(b)$. For configurations with nonzero components, $m_a/\prod_{\ell\ne a}f(\ell)$ is common and independent of each pair in turn. Each expression for that ratio omits its own pair, so the common value is constant. Write it as $\zeta=x+iy$. With $W_f=16\overline{f(a)f(b)f(c)f(d)}$, the mixing contribution is $\dot X_a=-4\,\mathrm{Im}(m_af(a))=\mathrm{Im}(\bar\zeta W_f)/4$. Reversing a traversal reverses the sign of its electric coordinate. The common diagonal contribution cancels when oriented faces are summed on the torus. With homogeneous additive readout, differentiation of $X,w$ gives the face energy up to a constant

$$
\frac S{4q}\big[x-\mathrm{Re}(\bar\zeta W_f)\big].
$$

Require the empty field to minimize the total energy on every periodic size, with at least one excitation of positive cost. Both signs of small uniform quantized flux at $E=0$ give a cost proportional to $x(1-\cos\phi)-y\sin\phi$, forcing $y=0$ as $\phi\to0$. Positive cost then requires $x>0$. Choose $x=2$ as the time convention and $S=2/q$ for the field normalization. This gives $J=Sx/(4q)=4$. The selected nonlinear law is called W1. Rotations of isolated pairs about the $X$ axis conserve $X$ and cannot produce this interaction.

For the six directed dual neighbours define $d_a=U_i\cdot U_{i+a}$ and

$$
Z_a=\frac{2(2d_a+1)}{3(2d_a-1)(d_a+1)}(U_{i+a}-d_aU_i).
$$

This is a chosen threefold comparison with length $(2/3)\tan(3\arccos(d_a)/2)$. In an oriented tangent frame compare two orders of the normalized pulses $\sqrt{1-s^2|z|^2}I+is\,z\cdot\sigma$, where $\sigma$ are Pauli matrices. Dividing their commutator by $2s^2$ gives $-i[z\times(t+\xi)]\cdot\sigma$ when the second input is $t+\xi$. Use half the squared Frobenius norm of this output as the cost, averaged over four zero-mean tetrahedral offsets of covariance $I/32$. The result is $|z\times t|^2+|z|^2/16$. Summing all 24 ordered perpendicular pairs yields the star below. The reference distribution, signal map and use of intensity as energy are assumptions.

## 4. Energy and geometric coupling

$$
\begin{aligned}
V&=\alpha\sum_i\left[\tfrac14\sum_a |Z_a|^2+
 2\sum_{\{a,b\},\,a\perp b}|Z_a\wedge Z_b|^2\right],\\
T&=\sum_i\frac{|P_i|^2}{2\alpha},\qquad
W=J\sum_f(1-\mathrm{Re}\,W_f),\qquad H=V+T+W .
\end{aligned}
$$

There are twelve unordered perpendicular pairs per star. The vacuum is any constant $U$ with $P=E=0$ and flat links. Use $U=(1,0,0,0)$ and $\theta=0$ for the reference vacuum.

Interpolate each dual simplex by $F=Y/|Y|$ with barycentric $Y=\sum_l\lambda_l U_l$. Take the arithmetic mean over four consistent cube triangulations, each using six axis orders about a body diagonal. On a dual cell $s$ of dimension $3-k$ integrate the form $\nu_u(a,b,c)=\det(u,a,b,c)/(2\pi^2)$ at $F$, feeding in the $k$ variations first and the oriented spatial tangents last. Denote the result by $T_s^k$. Use outward primal link and face normals for the dual square and segment. Define

```math
B_i=T_{i^*}^0,\qquad j_e=-T_{e^*}^1,\qquad L_f=T_{f^*}^2,\qquad
dB=-Dj,\qquad dj=C^T L.
```

The identities follow by Stokes cancellation on shared faces. $B$ denotes signed texture density. Magnetic flux is $\phi/q$. Within the regular chart the sum of $B$ is the integer degree $N$. Fix a uniform compensator $-N/M$ before release. For $N=0$ it vanishes. Use

$$
\Omega=\Omega_{T^*S^3}-q^{-1}\sum_e d\theta_e\wedge dE_e
 -\kappa\left(\sum_e d\theta_e\wedge j_e+\sum_f\phi_f L_f\right),\qquad
G=DE/q-\kappa(B-N/M)=0 .
$$

With $\Omega_{T^*S^3}=\sum_i dU_i\wedge dP_i$ restricted to the cotangent bundle and $\iota_{\dot z}\Omega=dH$, the equations in tangent form are

$$
\begin{aligned}
\dot U&=P/\alpha,\qquad \dot\theta=-q\,\partial_E W,\\
\dot E&=qJ C^T\mathrm{Im}\,W_f-q\kappa j(\dot U),\\
\nabla_t P&=-\mathrm{grad}\,V-\kappa\sum_e\dot\theta_e j_e-\kappa\sum_f\phi_f\iota_{\dot U}L_f .
\end{aligned}
$$

Identify covectors with tangent vectors using the round metric. The normal component of $\dot P$ is $-|P|^2U/\alpha$. Both geometric reactions use the same coefficient. The divergence identity gives $\dot G=0$.

The form is chart-local. Write $D_3$ for the face-to-cube incidence map. Applying the same Stokes identity at the endpoints gives $dL=-D_3^T T^3$. Thus $d\Omega=0$ since $d\phi=C\,d\theta$, $dj=C^T L$ and $D_3\phi=0$. The canonical position-momentum pairing remains invertible since the added terms involve only positions. On a contractible patch, choose $d\mathcal A=-\Omega$. The phase-space action is $\int(\mathcal A_z(\dot z)-H)\,dt$. No choice of a global potential is required. With $|\phi|<\pi/3$ the oriented cube sum of the principal flux vanishes, including sectors with nonzero torus periods. No extension through link poles is assumed.

## 5. Discrete map

Use the symmetric composition $V_{h/2}W_{h/2}T_hW_{h/2}V_{h/2}$. The first flow kicks $P$ by the negative tangent gradient times its duration. For W1 solve implicit midpoint in the lifted link variables, holding $U$ fixed, and add $-\kappa(\Delta\theta)^Tj$ to $P$. For the kinetic part let $a,b$ be the two endpoint textures, $u_s$ their normalized straight chord and $\Pi_a=I-aa^T$ sitewise. With fixed principal flux form the endpoint covectors $M_i(v)=\kappa\int_0^1\sum_f\phi_f L_f(u'_s,D_i u_s v)\,ds$ for $i=0,1$. Solve on the near branch

$$
P_0=(\alpha/h)\Pi_a b+M_0,\quad P_1=-(\alpha/h)\Pi_b a-M_1,\quad
\Delta E=-q\kappa\int_0^1 j(u'_s)\,ds,\quad \Delta\theta=0.
$$

The code stores $-j$ internally. Exact submaps conserve Gauss by the two incidence identities. Finite iteration, quadrature and floating-point residuals must be measured. No energy correction is applied. Reject inputs or substeps with neighbour dot ≤ 0.6, $|P|>0.1$, $|E|\ge1$, $|\phi|\ge\pi/3-0.08$, failed tangent, sphere, branch, convergence, lift or quadrature checks. Numerical guards restrict the domain of a claim.

### From equations to the frozen file

| Object | Implementation in [`solver_v2.cpp`](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/solver_v2.cpp) |
| --- | --- |
| Domain and texture gradient | [`chart` and `star`](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/solver_v2.cpp#L313-L380) |
| Face product and electric reaction | [`wvec`, `triangle` and `Wstep`](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/solver_v2.cpp#L381-L511) |
| Chord, magnetic reaction and transported charge | [`curve`, `magnetic` and `Tstep`](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/solver_v2.cpp#L512-L611) |
| Composition | [`step`](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/solver_v2.cpp#L613-L627) uses the same path for a texture and the vacuum. The magnetic omission switch is a fault control only. |
| Observables | [`energy` and `volume`](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/solver_v2.cpp#L630-L723), [frame records](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/solver_v2.cpp#L771-L838) |

## 6. Inputs, returns and falsifiers

The lattice, oriented faces, channel access, conditional control, junction consistency, additive readout, nontrivial global floor, dual interpolation, comparison rule, inertia, background, coupling sign and scale, and initial states are supplied. In the author's proposed interpretation, a lower-level realization of the mixed form uses shared continuous carriers with prepared occupation and coherent orientation in a slow or stiff limit. In one construction, sixteen nonnegative pair intervals $4|\det(u,v)|^2$ select a texture frame and its clock contact before slow elimination. The shared carriers, occupancy and contact rules are additional inputs. The reduced model fixes their effective coefficient to one. Neither a single isolated rotation nor an arbitrary finite sample of carriers establishes it. No microscopic carrier population is evolved. The coupling in § 4 is an effective input here. The inventory includes no derivation of the population from one isolated pair.

Linearize about the reference vacuum. $B$ starts at cubic order, $j$ contains two spatial gradients and $L$ one. The face expansion counts each link four times, giving $W_2=(2J/S^2)\sum E^2+(Jq^2/2)\sum(CA)^2$. Hence $\dot A=-E$ and $\dot E=C^T C A$ in the chosen units. On trivial flux lifts let $\mathcal B=CA$. Then $\dot{\mathcal B}=-CE$, $\dot E=C^T\mathcal B$, $DE=0$ and the cube divergence of $\mathcal B$ vanishes. The symbol has two transverse eigenvalues $K=4\sum_a\sin^2(k_a/2)$ and a longitudinal gauge direction for $k\ne0$. At zero momentum harmonic links remain. The speed $2qJ/S=1$ sets units. Matching the neutral speed by the inertia is a calibration. Maxwell recovery is a weak-field statement. Finite-amplitude departures and propagation are measurable tests.

The particle candidate is a finite-excess-energy unit-degree texture, with a persistent localized core defined by fixed-radius fractions and quantiles across volumes. Degree alone cannot certify persistence. Dispersal, resolved collapse or loss of the specified core under free perturbations count against this proposal. For waves, a persistent gap, missing polarization or failure of the field equations counts against recovery. Prior development explored both observables. A future task must distinguish those choices from prospective outcomes. The dimensionless $\alpha$ in this specification is a stiffness, unrelated to the fine-structure constant. The model takes the charge scale as an input. It makes no claim here about a two-body force, dark matter, particle species, a continuum limit or Lorentz invariance. Maintainers decide each cell from reproducible evidence under the standing M12 rules.

## 7. Candidate tests and exposure boundary

The first target is a localized unit texture after a finite disturbance in free evolution, at fixed spacing as the box grows. The second is transverse electromagnetic propagation about the v2 vacuum of § 4. Both are intended to use this exact source revision. The matter-free definition and dispersion discussion cited in the historical M12.2 roadmap entry are in [pre-v2 § 7](m12_theory_canonical_pre_v2.md#7-the-row-map-as-filed).

The author has seen earlier exploratory core, wave and pair simulations. The [design log](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/m12_3_design_log.md) separates those observations from prospective work. The [development receipt](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/qualification.json) concerns small test fixtures and synthetic decisions. The [static receipt](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/inputs/static.json) checks two rest states and six reserved inputs at time zero. These files convey no physical verdict.

**Reservation applies to reviewers as well.** The charged and free inputs for sides 18 and 24 are reserved, including variants and omission controls. No evolution, substage, derivative probe or reference step has been taken on those inputs. The author requires a separate merged registration and explicit release before any such operation. Checking the inventory below requires only hashing bytes.

## 8. Scope and historical material

The application's closed formulas, exponential clock metric, standalone potentials and two checks remain outside this candidate. See the [archived scope and ancestry](m12_theory_canonical_pre_v2.md#8-outside-the-candidate-and-its-ancestry). The choice of a lattice, the comparison channels, W1 hypotheses and geometric coupling are explicit. A two-body force and its strength would need their own evidence. The index of open questions remains in [the M12 column](../../../../MODELS.md#torphy-m12).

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

## 10. Frozen source inventory

The following 23 lines reproduce [`SOURCE_SHA256SUMS`](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/SOURCE_SHA256SUMS) verbatim. Its own digest is in § 1. From [`openwave/m12_v2/`](https://github.com/fiedorowiczsz-eng/torus-physics/tree/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2), `shasum -a 256 -c SOURCE_SHA256SUMS` checks the files without executing the solver.

```text
b11672b3fa2266822c33dfba5181f4334a16a0a450348b971a8d4bcf6149e34c  README.md
09ab31ab071f76729c3baa1868a21ec273ec48bfc34ca678f69d0d8450c69682  development_m12_3.py
e68dc6278d330194ed5fc51ae809922537bd1d5ae27d44f9df8e81083da0cdee  inputs/C-A_18.bin
250ffa5ffe3a9ec9c2189909cb94c34f8e9b2f9dd7ab74f9613b81e61d28f784  inputs/C-A_24.bin
01c9b0d8051cc794a99112c22371db4e5d363d78be1b7bf2007b59b0063660d7  inputs/C-R_18.bin
4e2e2451bd8e5557e9aa3fe01c5df03e4f638fb5fa4e040672d21735d056f13b  inputs/C-R_24.bin
0519df6ca59f27d806988c8e5b707fa922296ba2989e43a8b7725cba4494dfd1  inputs/F_18.bin
9a7c594b12ee607ff3d39bc4170f3fa587520a1e52f2217b2cbc074c8b13aded  inputs/F_24.bin
d571475755135e2471d1667ae628587834cb9109874a6de1457e998684e810d8  inputs/static.json
48b65d844f04088fd47757688263a06fa83d8251f3151d03226953db08ec8d34  m12_3_design_log.md
260570824b95ddbfd401ea343b03c128eea77642ebc04c9bbcd8ad48b4088123  measure_m12_3.py
78c89d8685d7b413e176a3ffb30a6299018bdf75ad6e399727972bd293db8faf  prepare_m12_3.py
ee42db683027e0e040cf391d1f46c01165b93e2fd5db26de55e6d245ae0adc92  qualification.json
de4032dec5c1bbeb90269dd19d7096a92f2a714266bd974047560cadafe54382  reader_m12_3.py
d98d76c120d1e87e55fa91ff4a85d4b00ffa2b938d6e11cc1df6ae6f88920c52  record_m12_3.py
bf1826dc437fc99994aa0661229ad6c1c170aa23b506029fac7c70ac4d7bfef2  reference.py
994ff5da3893fd65e9cada617cdafcf7b615b4718f58065249d35e340121840c  rest_18.bin
49ba5ef9d95af072b0b077c401d41802c33cd60e33d17114787786766614cdae  rest_24.bin
3b890954d4908a3bcc6bb3c80f1c6f1b42c2e98c713d149aadf0cfbc260c86ea  smoke.py
7641caddc1433788650543033de7fcb9d2f00238ca84da4905b7bd7af9ed6f98  solver_v2.cpp
792631ac3bb92c59f064018ea4f8ec109f26a53a86c6abada02259bf69ad918c  test_m12_3.py
c719ee3a82e976d9b2db6529c050edec8781d287904527d32d58572e9213e814  torphy.py
4bd024380f18696f0f18010067754cb70cf941b926742c7178666938146df6be  verdict_m12_3.py
```
