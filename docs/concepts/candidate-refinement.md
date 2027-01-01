# Candidate Refinement

Suppose an optimizer proposes `7` and an evaluator repairs it to `5` before
calling the objective. The optimizer needs to know which proposal finished
and which point earned the score. Both numbers matter.

| To find out... | Read | In this example |
| --- | --- | --- |
| What did the optimizer propose? | `success.source_proposal.candidate` | `7` |
| Which point did the objective evaluate? | `success.request.candidate` or `success.candidate` | `5` |
| What does the optimizer receive? | `record.request.candidate` and `record.candidate` | `7` and `5` |
| Did the optimizer keep the point? | The optimizer state after feedback | Depends on the admission rule |

## Reporting a Transformation

A successful attempt owns the request for the evaluated point. If you write
an evaluator that changes the point, use `request.at_candidate(...)` to retain
the proposal ID and evaluation spec. Describe the change separately:

```python
from variopt.artifacts import (
    CandidateRefinement,
    EvaluationRequest,
    EvaluationSuccess,
    ObservationPayload,
    Proposal,
)

issued = EvaluationRequest(proposal=Proposal(candidate=7, proposal_id="p1"))
success = EvaluationSuccess(
    request=issued.at_candidate(5),
    payload=ObservationPayload(value=25.0, score=25.0),
    refinement=CandidateRefinement(
        source_candidate=7, refined_candidate=5, changed_leaf_paths=((),)
    ),
)
record = success.scalar_observation()
assert record.request.candidate == 7
assert record.candidate == 5
```

The source must match the issued proposal and the refined point must match the
evaluated request. `Study` checks candidates with `problem.space.candidates_equal`.
When building artifacts directly, pass that method as `candidate_equal=` if
Python equality does not return a scalar truth value or compares the wrong
parts of a candidate.

If you call `tell_attempts()` directly, CSA, the genetic algorithms and
differential evolution check successful evaluations against the optimizer's
space. In the example above, the proposal ID must still belong to `7`, even
if the evaluator considers `7` and `5` equivalent. CSA consumes a failed
attempt by ID alone and adds no observation to the bank.

Choose `changed_leaf_paths` according to what the evaluator knows:

| Value | Meaning for CSA proposal adaptation |
| --- | --- |
| `None` | The paths are unknown. CSA may infer them from the two points. |
| `()` | Attribute the change to no paths. CSA skips inference. |
| `((),)` | The scalar root changed. The inner empty tuple is its path. |
| `((1,),)` | Only the second element of a tuple changed. |

Omit the refinement itself when there is no transformation to report.
If adaptation is off, CSA ignores the path information.

## Ownership Boundary

Refinement is not owned by `EvaluationProtocol`.

- `Kernel` owns bounded local-search episodes and is the usual source of
  built-in refinement metadata.
- `Evaluator` owns execution mechanics. A custom evaluator may carry refinement
  metadata if it deliberately transforms a candidate before protocol evaluation.
- `EvaluationProtocol` owns only the meaning of evaluating the actual candidate
  it receives.
- `Study` transports payload attempt batches at execution boundaries,
  materializes successful payloads into request-aligned records at run-method
  feedback, records accounting, and preserves aligned successful-outcome
  refinement metadata in terminal reports.
- `RunMethod.tell(...)` remains record-based. A run method that needs
  execution-side metadata can override `RunMethod.tell_attempts(...)`.

This split keeps local search and repair-style execution behavior out of the
problem's semantic evaluation rule.

## Accounting

Refinement metadata does not count evaluations by itself. Logical evaluation cost
is carried by successful and failed attempt slots.

By default, `Study.optimize(...)` budgets the reported logical
`evaluation_count`. A local-search kernel can evaluate several inner candidates
before returning one refined result. To budget outer attempt slots instead, set
`count_evaluation_cost=False`. See [Study and Execution Models](study-and-execution-models.md)
for how stale-async runs count slots.

## Local Search

A local search keeps the payload of the evaluation it selects, including
that evaluation's `elapsed_seconds`. Its `evaluation_count` includes all the
probes, even failed ones. If the evaluator repairs the first point and no
neighbor improves on it, the repair still appears in the result.

A path report applies to its own source. If a search starts at `(0, 0)`,
probes `(1, 0)` and the evaluator repairs the probe to `(0, 1)`, both coordinates
changed during repair. Only the second changed relative to the original
proposal. The kernel reports `((1,),)` for that episode. When the selected
probe started at the original point, the kernel keeps the evaluator's own
report, including an explicit empty tuple.

## Reading and Rebuilding Results

Each entry in `successes` represents one successful attempt. Two entries can
have identical candidates and scores but different costs or diagnostics.
`RunResult` selects the first minimum score by default. To select a different
tied attempt, pass its zero-based position as `best_index`.
`NondominatedRunSurface` keeps every nondominated occurrence in input order.

Use `RunReport.from_records()`, `RunResult.from_observations()` or
`NondominatedRunSurface.from_records()` to import an existing history. A
record's candidate must be the evaluated point. Its request can refer to
either endpoint of the refinement, never a third point. Custom records must
already refer to the issued proposal to serve as feedback.

Keep a custom record's request and candidate stable while a success or report
uses it. `RunReport` checks the record when you construct the report and
retains the record itself. It does not copy your candidates. To correct a
record, create a new one and call `success.with_payload(new_record)`.

Pickle omits the equality function. A custom serializer must preserve the
proposal ID, evaluation spec and shared references to the requested and
evaluated candidates. Pickle stores built-in integers and floats by value,
so these must retain their exact type and value, including the sign of zero.
To replace a record after transport, pass
`candidate_equal=problem.space.candidates_equal` to `with_payload`.

If you already have successes, pass `successes=` to the constructor to keep
their individual costs and diagnostics. To change refinement information,
replace the affected success and rebuild the history. The `refinements` view
is empty when no success has a refinement. Otherwise it has one entry per
success, with `None` for unrefined attempts.

## Current Limitations

- Terminal result surfaces are not optimizer checkpoints and do not currently
  define `to_dict()` / `from_dict()` serialization.
- Durable local-search memory across episodes belongs to `RunMethod` state, not
  to a `Kernel`.
- Refinement metadata is provenance. It does not imply that the refined candidate
  was accepted into optimizer state.
