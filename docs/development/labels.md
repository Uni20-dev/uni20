# Issue and Pull Request Labels

Labels sort issues and show the state of pull requests. They enforce nothing:
GitHub's branch rules decide whether a pull request can merge. The review bot,
`ian-review-bot`, maintains some pull request labels itself and suggests topics.

## Labels People Set

### Kind

Give each issue one `kind:` label.

| Label | Use |
| --- | --- |
| `kind:bug` | Something is wrong in the code today. |
| `kind:feature` | A new capability, backend or API. |
| `kind:design` | An open design question that needs a decision before work. |
| `kind:investigate` | Measure, benchmark, evaluate or audit; the result decides what follows. |
| `kind:docs` | Documentation only. |
| `kind:tracking` | An umbrella issue that groups other issues. |
| `kind:watch` | Something external to monitor; no action until it changes. |

### Area

Give each issue the `area:` labels it touches.

| Label | Topic |
| --- | --- |
| `area:ad` | Automatic differentiation |
| `area:async` | Async runtime, scheduling and completion |
| `area:build` | CMake, configuration, CI and packaging |
| `area:cuda` | CUDA backends, device memory and streams |
| `area:dispatch` | Kernel dispatch, provider selection, profiling and fallback |
| `area:examples` | Example programs such as HOTRG |
| `area:linalg` | Linear algebra operations and BLAS/LAPACK-style backends |
| `area:persistence` | Persistent storage, residency and transfers |
| `area:random` | Random number generation and randomized algorithms |
| `area:symmetry` | Symmetries, quantum numbers, fusion and block tensors |
| `area:tensor` | Tensor, mdspan, layouts and views |

On a pull request, the review bot suggests one area after a whole-PR review
when one fits. It can abstain when a pull request spans several areas. It does
not suggest an area when the pull request already has an `area:` label, and an
area that someone removed stays removed across later pushes and reviews.

### Status

| Label | Use |
| --- | --- |
| `status:ready` | An issue specified well enough to hand to an agent. |
| `status:blocked` | On an issue, it waits on another issue or a decision. On a pull request, it is a maintainer's merge hold; see below. |

### GitHub's Defaults

`duplicate`, `good first issue`, `help wanted`, `invalid`, `question` and
`wontfix` keep their usual GitHub meanings.

## Holding a Pull Request

A maintainer adds `status:blocked` to a pull request to hold it. While the
label is on:

- the review bot withdraws its merge recommendation and its approval;
- automatic reviews are parked. Pushes accumulate, and the newest head gets one
  review after the label comes off;
- a maintainer's direct question to the bot, or a review the maintainer requests
  explicitly, still runs, and a review already in progress finishes.

Remove the label to release the hold.

## Branch Updates by the Review Bot

A pull request can merge with `main` without a Git conflict and still fail to
build, because of code that landed on `main` after the branch was cut (#387).
So before the review bot starts a whole-PR review of a new head, it merges the
current `main` into the pull request branch if the branch is behind. It uses
GitHub's **Update branch** operation and reviews the resulting merge commit, so
that the review and CI see the tree that would land. When a stacked pull
request's base merges and GitHub retargets it to `main`, the bot updates it the
same way.

- The bot does not update drafts, held pull requests (`status:blocked`),
  branches it cannot edit, or stacked pull requests that still target another
  branch.
- If the branches conflict, the bot posts a notice, with the conflicting paths
  when it has them, and reviews the head as it is. Merge `main` into the branch
  yourself.
- Answers, focused follow-ups and CI investigations stay on the commit they
  concern.
- The merge commit is a new head, so CI runs again. The bot can carry a clean
  review forward across its own conflict-free merge, but it approves only after
  the new head passes CI.

After a bot update, fetch and fast-forward your local branch before pushing
again. If a push is rejected, pull the remote branch and merge it; do not
force-push over the bot's merge commit.

The bot does not update a pull request just because `main` advanced. A pull
request that is already able to merge keeps its head until its next review or
until a maintainer updates it. GitHub's "Require branches to be up to date
before merging" is off for `main`.

## Labels the Review Bot Maintains

The review bot reconciles these labels on every open pull request each time it
polls. Do not set or clear them by hand; the next poll corrects them. They can
lag a push by one poll.

| Label | Meaning |
| --- | --- |
| `review:queued` | Review work is waiting for a worker. |
| `review:in-progress` | A worker has claimed the pull request. |
| `review:needs-work` | Open review findings or other outstanding review items, a merge conflict, or a GitHub change request. |
| `review:needs-human` | A pre-merge question that needs a maintainer's decision. It also covers an infrastructure pause, exhausted retries, and a merge check that needs a person. |
| `ci:pending` | Required CI is running, has not reported, or awaits verification. |
| `ci:failed` | A required GitHub check or Project CI profile failed, errored or was cancelled. |
| `status:able-to-merge` | The bot has released a review of the current head against the current target, required CI is green, GitHub reports the pull request clean and mergeable, and the bot has approved that commit. |
| `status:stacked` | The pull request targets a branch other than `main`. |

Required CI means the checks that GitHub requires for `main`, including the
`local-ci` Project CI status. Review and CI labels can appear together. A known
CI failure takes precedence over pending checks. A pull request that waits only
for CI shows its CI label and no review label.

## Changing Labels

Label names and descriptions live in the repository's GitHub settings. When you
add, rename or remove a label, update this page. The review bot reads its area
descriptions from its own configuration, so a new `area:` label also needs an
entry there before the bot can suggest it.
