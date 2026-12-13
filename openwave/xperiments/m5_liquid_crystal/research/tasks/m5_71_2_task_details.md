# M5.71.2: one entity on a closed orbit against M5's δ and g, with the test of the two laws

> Opened 2026-12-13 as the side task of the series [M5.71](m5_71_task_details.md) (the medium under the field), on the author's answer of that day: "As a small side task, run the one-entity reading against δ and g, including the δ ∝ L² versus √J test above." Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md). It runs beside [M5.71.1](m5_71_1_task_details.md), whose first item is the field's clock law that this task compares with.

**Status: a stub.** No plan was written when this document was opened; nothing runs before a plan, its audit and the user's go. A derivation: symbolic algebra and short scripts, no long run.

## The reading under test

The post of 2026-12-13 from OpenWave showed one possibility: a point entity of mass $`m`$ in an isotropic harmonic well, on a closed orbit of frequency $`\omega`$, carries a constant symmetric tensor (the conserved tensor of that oscillator, the Fradkin tensor):

```math
x(t) = P \cos \omega t + Q \sin \omega t , \qquad A = \frac{p \ p^{T} + m^{2} \omega^{2} \ x \ x^{T}}{2m} = \frac{m \omega^{2}}{2} \left( P P^{T} + Q Q^{T} \right)
```

For an ellipse with semi-axes $`a`$ and $`b`$ the tensor is $`\tfrac{1}{2} m \omega^{2} \ \mathrm{diag}(a^{2}, b^{2}, 0)`$, its trace is the energy $`E`$, and the angular momentum is $`L = m \omega a b`$. The post listed five identities of the orbit and marked each reading of them in M5's terms as a hypothesis or as speculative: the shape $`\mathrm{diag}(1, \delta, 0)`$ with $`\delta = (b/a)^{2}`$; $`L`$ conserved by the orbit; the return of the tensor under a half turn; the average of the product of the 4-velocity with itself, $`\mathrm{diag}(g, 1, \delta, 0)`$ with $`g = 2 c^{2} / (a \omega)^{2}`$; and the average over a turn of the orbit's plane, which leaves the minor pair equal. The author checked the algebra on their side ("The five identities hold (checked symbolically here)"). The identities are algebra; the readings are what this task tests.

## The author's test

"For one entity, δ = (b/a)² = (L/mωa²)², so the minor split grows as L². The field's clock law (the review's Eq. (1)) has the split amplitude growing as √J. These differ. The ensemble average of your row 5, with one common phase, must reconcile them. If it cannot, the single-orbit reading of δ fails while the ensemble reading may survive. A short derivation, with the words fixed before the result, would settle it."

## What a plan has to settle

1. **The two splits.** The orbit's $`\delta = (b/a)^{2}`$ is a ratio of eigenvalues of the entity's tensor; the review's $`\delta`$ in its Eq. (1) is an amplitude of the traceless order tensor of the medium; M5's working $`\delta`$ sits in $`D = \mathrm{diag}(g, 1, \delta, 0)`$. The plan writes the three definitions side by side and the map between them, or states which map the texts leave open.
2. **What is held fixed.** The law $`\delta \propto L^{2}`$ holds at fixed $`m`$, $`\omega`$ and $`a`$. At fixed $`L`$ the energy $`\tfrac{1}{2} m \omega^{2} (a^{2} + b^{2})`$ of one orbit is lowest on the circle $`a = b`$, where the ratio $`(b/a)^{2}`$ is one: the well by itself favors no small split, and the ellipticity of an orbit is set by its energy and its angular momentum together. The plan states which quantities an entity of the medium holds fixed, and where a small split would come from.
3. **The ensemble.** The average of row 5 with one common phase: its definition (which variables are averaged, with which weight), the twist charge $`J`$ of the ensemble in terms of the entities' $`L`$, and the split of the averaged tensor as a function of $`J`$.
4. **Words fixed before the derivation.** For the single-orbit reading and for the ensemble reading separately: holds (the split follows the field's law, with the assumptions listed), fails (it follows another law, stated), or underdetermined (the law depends on an assumption the texts do not fix, named). The author's sentence already fixes one outcome: the single-orbit reading can fail while the ensemble reading survives.
5. **M5's numbers.** With M5's working $`g = 4.5 \times 10^{10}`$ the reading of the fourth identity gives a peak orbit speed $`a \omega`$ of about $`6.7 \times 10^{-6} \ c`$ (confirmed by the author). The plan states what, if anything, the reading fixes of M5's working $`\delta`$, and which input of the field level it would remove.
6. **Checks.** Every identity by symbolic algebra and by a numerical orbit; the ensemble average by a second, sampled evaluation; each check with the input that makes it fail.

## What the result could show, under the series' test of value

Whether the reading of one entity can stand as the origin of the field's minor split. A reading that fails here is recorded as failed, and [M5.71.3](m5_71_3_task_details.md) starts from what survives.
