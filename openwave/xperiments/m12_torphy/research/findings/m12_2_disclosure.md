# M12.2 · Prior access to the first P

On 30 December 2026, before the registration merge, the maintainers [reported in §2](https://github.com/openwave-labs/openwave/pull/861#pullrequestreview-6562944753) an observation on C4 and C5. From the public input bytes their script applied the first coarse P, `A − E/80`. It inspected the resulting intermediate state, computed the plaquettes, magnetic force, proposed B impulse and half that impulse (the ideal BS gap), and reported the change in A and the initial energy and norm. They reported both magnetic-activity floors cleared by three orders of magnitude. Two independent agents repeated that check. No B update, hopping or on-site stage followed on either case. They ran no candidate, reference or comparison on C4 or C5.

[The author's pre-merge decision](https://github.com/openwave-labs/openwave/pull/861#issuecomment-8227417881) treats this specific observation as input qualification for the retirement rule. Both cases, input bytes, schedules and thresholds stand unchanged. **The first P was observed.** The disclosure applies to this specific prior inspection only. No later stage or outcome may be inferred from it. Separate any subsequent access in a dated log.

The [approval in #861](https://github.com/openwave-labs/openwave/pull/861#pullrequestreview-6563727428) accepted this reading. The [registration tag](https://github.com/fiedorowiczsz-eng/torus-physics/tree/openwave-m12-2-registration) points to `34e981366ec986c23cc4b737028957258147e8a0`. The [access log](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/logs/access.jsonl) records the release, collection, handoff and assessment after the registration merged. The [dated record](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/admission/disclosure.md) preserves the instructions in force.

## Reporting the results

The [independent second review](m12_2_second_audit.md) and its [claim register](../data/m12_2_claims.json) come from the author's side. Maintainers review this pull request separately.

When a candidate misses a limit and a witness also fails, list the missed limit first, identify the witness and retain every additional supported reason. An `INVALID` with a missed candidate limit documents an open candidate–reference disagreement with attribution unresolved. Neither case had a missed limit or a failed witness. See the [method note](m12_2_method_note.md).
