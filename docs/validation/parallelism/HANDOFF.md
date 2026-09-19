# HANDOFF: SkyRL + IsoExec full-distribution parallelism campaign

Last updated: 2026-09-19T18:28:00Z by Codex (GPT-6). Earlier dated sections preserve Claude's handoff history.
Read this file first, then `PLAN.md`, then `ledger.json` (the machine-readable source of truth), then
`/Users/future-outlier/code/NovaSky-AI/hpc-tools/AGENTS.md` (every operational pitfall hit so far).

## RESUME HERE (live queue checked 2026-09-19T18:26:50Z)

Published numerical receipts: IsoExec `ed406e0` (S1 summary), followed by `112f8b1` (S1 posted-cost reconciliation). SkyRL branch is now `7bf1dfa6`: only its regression test changed from production `945b3cff`. Both pushes/remote SHAs were checked. There are **24 tracked PASS summaries**, not a claim that all original PLAN rows passed. **Four 8-H100 jobs remain PENDING**. No GPU job was rerun during this takeover.

| Attempt | Slurm | run_id | GPUs | Effective TimeLimit | Live state | Staged source (IsoExec / SkyRL) |
|---|---|---|---:|---|---|---|
| C4-a02 | 46378822 | 8eca444b97374346 | 8 | 01:15:00 | PENDING (Priority) | 3c26ab6 / 945b3cff |
| C8-a01 | 46384246 | 34d61351ea804249 | 8 | 01:30:00 | PENDING (Priority) | 3c26ab6 / 945b3cff |
| C13-a01 | 46407562 | 8125562227aa4e89 | 8 | 01:15:00 | PENDING (Priority) | 3c26ab6 / 945b3cff |
| C14-a01 | 46408259 | 4cb6cd19a6744223 | 8 | 01:15:00 | PENDING (Priority) | 202e236 / 4c4c6a47 |

**S1-a01 is DONE**: job `46457801`, run `4f768f2cb1364308`, `COMPLETED 0:0`, `01:13:12`, node `w010`. Real MiMo-7B-RL, trainer TP4+SP and engine TP4, four optimizer iterations/five acknowledged weight versions. Gate 31/31 and independent offline verifier PASS. 4,096 rank-owned vocabulary-slice comparisons cover 1,024 unique full response distributions at V=151680; zero bit mismatches. Local and Ocean mirror SHA256 verification passed. Signed summary commit `ed406e0` was pushed and the remote SHA checked. No new topology graduation is needed: B-A already admitted that envelope.

Takeover findings that override the previous agent's contradictory final chat:
- `f47e334` REALLY contains T10/T06/I05 summaries; `a138fe5` REALLY changes both topology.py and its test. The worktree was clean. All three preserved-array offline verifiers passed again, and regenerated summaries matched committed bytes. Do not duplicate these commits or rerun the GPU jobs.
- All nine staged file hashes for EACH of C4/C8/C13 match their existing restage manifests. They really are at 3c26ab6/945b3cff. Later IsoExec commits only add validation documentation. No duplicate restage was necessary.
- Config preflight was rerun against each of the four staged source pairs inside the container: all four PASS. CPU-only login-node vLLM CUDA warnings are not GPU runtime failures.
- C4-a01 (`46365020`) was CANCELLED at 00:13:57; the active attempt is C4-a02. The ledger's missing a02 entry is now repaired.
- The default local `python3` has no numpy. For local processing use `env PATH=/Users/future-outlier/miniconda3/envs/skyrl/bin:/opt/homebrew/bin:/usr/bin:/bin bash tools/ops/process_attempt.sh ...`.
- GitHub keyring access fails in the sandbox but works through ordinary approved escalation. Use `env -u GITHUB_TOKEN git push` to the personal remote; do not change credentials.
- `process_attempt.sh` now stops on retrieval failure. macOS checksums require `LC_ALL=C LANG=C`; a locale failure had skipped Ocean mirroring while the old wrapper continued. S1's mirror was completed and verified separately before publication. Retrieval reservations now read submission metadata instead of hardcoding 4 SU. New summaries distinguish slice comparisons from unique rows and derive iteration count from the case.
- Config preflight now uses unique node-local `/tmp` clones; it no longer deletes its temporary clone directories on Ocean.

Budget at the live 18:26:50Z check: **342/505 SU**, with at least 100 SU reserved for the user. Four queued jobs reserve at most **84 SU**. S1 now has official `job_info SuCharged=9.76`; its 14-SU reservation was released and the tracked cost updated in `112f8b1`. Evidence: `attempts/S1/S1-a01/job_info-20260919T1828.txt`. The old cumulative `su_completed=11.96` is stale and is no longer presented as the campaign total. Ocean showed 233/300 GB available. Recheck before every new spend; 342-84-100=158 SU is only this snapshot's headroom, not a spending target.

Current user priorities (2026-09-19):
1. Finish these parallelism experiments and preserve per-case evidence/commit/push checkpoints.
2. Current PR scope is vLLM + Megatron. Future verl/slime support should be easy through the IsoExec package and small framework hooks; do not implement those integrations now.
3. Primary source-backed review and refactor/test-impact proposal are ready: `docs/validation/parallelism/{REVIEW_2026-09-19,REFACTOR_PLAN}.md`. One confirmed test gap was fixed/pushed as SkyRL `7bf1dfa6`: the old policy-only test never built a reference, so an actual method mutation sending full rows before reference forward still passed. The corrected test rejects it; normal data-flow tests pass. No numerical/model/parallelism production code changed. Validation is NOT all green: see the MCore inventory-version failure below.
4. Audit Fable's claim about what must remain in SkyRL. Most reusable implementation belongs in IsoExec, but control/data seams must preserve all functionality. Read-only analysis is authorized; **discuss and obtain approval before refactoring/rebasing**.
5. External Codex CLI independent review was rejected by automatic approval review for private-code disclosure. Explicit user authorization is pending; do not retry or bypass it. The primary agent's source review continues.
6. In-app heartbeat `psc-parallelism-review` follows this same task every five minutes, quiet on unchanged state. Recheck live state; do not rely on an old process watcher.
7. The user explicitly allows relevant tests on PSC Bridges-2. Login-node work remains CPU-only with no Ray or CUDA workload; GPU/Ray experiments go through H100 Slurm. After a refactor/bug fix, follow the proposal's change-to-experiment matrix, not a blanket rerun of all PASS cases.

Review validation receipts are durably copied to excluded `test_examples/parallelism/review-2026-09-19/` (README + logs + the in-memory mutation reproducer). Local suites: 86 focused PASS; 206 contract PASS/3 SKIP; 126 compat PASS/5 SKIP; SkyRL 204 PASS/4 environment FAIL/1 CUDA SKIP; corrected data-flow 4 PASS. These suites overlap: do not sum into a unique-test count. PSC container (same product bytes as current HEAD): **137 PASS / 1 FAIL** in IsoExec, then **28 PASS** in SkyRL CLI/per-GPU IPC tests. No additional H100 proof was claimed.

The container failure is `isoexec/runtimes/megatron/tests/test_host_cpu.py:673`: actual MCore `0.20.0` vs `compat.MCORE_VERSION_VERIFIED=0.19.0`. This constant predates the PR; all other selected tests passed. Keep the failure visible and perform an ABI/semantics inventory audit before updating qualified-version metadata. Do not simply change the string, suppress the test, or downgrade/mutate the shared environment. The first outer CPU command was interrupted during/after final reporting (exit 130); the completed pytest report is preserved, and the SkyRL suite was explicitly run separately to exit 0.

Operational caution: use `tools/ops/cpu_review_inside.sh` and its no-Ray guard, with unique node-local `/tmp` directories. Legacy `remote_pytest*.sh` remove Ocean clone paths and must not be run as-is under the no-Ocean-deletion rule. The existing `restage_pending.sh` checks PENDING before/after per-file swaps but does not prevent a scheduler start between them; do not use it to mutate a startable job without a separately verified scheduler hold/atomic staging plan. No restage was needed or performed in this takeover. Retrieval mirroring now preserves an existing `job.log` and checks identical bytes instead of force-replacing it.

GitHub was rechecked at head `7bf1dfa6`: PR #2223 remains draft/open/CONFLICTING. Vercel reports FAILURE with an authorization URL; Devin Review reports SUCCESS. This is not a full CI PASS. No PR body/comments/reviews were modified.

Coverage cautions: I06 was repurposed to engine EP, not original inference CP; engine PCP/DCP remain refused. T10-a01 explicitly has SP=false. C13 uses EP4 and therefore is not proof of the original T12 expert-DP=2 envelope. A-tiny composite results are fixture results, not real-MiMo PP/CP certification. Keep these distinctions in the eventual PR description.

Next actions: process only newly terminal jobs, classify/fix a failing case before its next attempt, and never rerun an unaffected passed GPU case. Each PASS requires gate + offline verifier + immutable artifacts + signed commit/push + verified remote SHA, then graduate only a newly proved exact topology. While queued, the remaining read-only work is the MCore inventory audit. Wait for the user's discussion/approval before the refactor/rebase. External CLI review authorization is separate and still pending.

USER DECISIONS still apply: graduate a passed QUALIFYING row after exact-envelope evidence; do not restore the user's removed action-mode equality check; no new allocation; spend frugally above the 100-SU floor. Sections below retain the earlier dated history and analysis. Their stale queue/decision sentences do not override this block, current source, or the live ledger.

## 0. 快速摘要（給使用者）

- 目標：在 PSC Bridges-2（H100）上驗證 SkyRL + IsoExec 各種 parallelism 組合下，trainer 與 engine 的
  full-vocabulary logprob rows **bit 對 bit 相等**。
- 2026-09-19 新增 PASS（全部一次就過）：**C17**（colocated engine EP）、**C10**（PP stage 內的 trainer EP）、**C11**（TP trainer → non-colocated EP engine）、
  **C12**（PP trainer → non-colocated TP engine）、**B-A**（真的 MiMo-7B-RL，TP4+SP + engine TP4，512 rows × V=151680）。
- 已 PASS：B-D、T04（DP2）、ULP、T01（TP2）、B-M（MoE 單卡）、**C1**（TP2+SP×PP2 + engine TP2）、**C2**（TP2+SP×DP2、EP4、2 engines）、
  **C7**（trainer PP2×CP2 + engine TP2×PP2，第一個 CP 與第一個 engine PP 的 PASS）、
  **C5**（trainer TP2+SP×PP2 + engine TP2×PP2，V2 runner 修正後 PASS）、
  **C9**（expert DP：TP2+SP×DP2、EP2，第一個 expert-DP PASS）、**I04**（non-colocated 2 replicas）、**C6**（TP2+SP×CP2 + 2 engines TP2）、
  **I01**（non-colocated engine TP2）、**I06**（engine EP：vLLM DP2 × IsoExec EP2，第一次完整執行就 PASS）。
- 排隊中（共 5 個）：8 卡的 C8-a01、C4-a02，以及新增的 4 卡未測組合 C10（trainer PP 內做 EP）、C11（TP trainer → EP engine）、
  C12（PP trainer → non-colocated TP engine）。叢集很忙（303 個 H100 請求在排），Slurm 預估 2026-09-19 10:00–14:25 EDT 開始；已把 time limit 調短以利 backfill。
- 資源：SU 408／505；Ocean 配額已變成 300 GB、剩 254 GB（不再是限制）。
- 已實作：trainer TP／DP／EP／PP／SP／CP(=2)／expert-DP；engine TP／dense DP／PP／EP-over-DP。
  未實作（刻意拒絕，理由見 `DESIGN-ENGINE-EP.md`）：engine PCP／DCP。
- 接手的人要做的事：見第 4 節「Next actions」。所有程式都已 commit 並 push，沒有未 push 的東西。

## 1. Where everything lives

| Thing | Location |
|---|---|
| IsoExec repo | `/Users/future-outlier/code/NovaSky-AI/IsoExec`, branch `codex/full-distribution-comparison`, push remote **`fork`** (Future-Outlier/IsoExec). `origin` is upstream (zanderjiang): never push there. |
| SkyRL repo | `/Users/future-outlier/code/NovaSky-AI/SkyRL`, branch `codex/full-distribution-mode`, push remote **`origin`** (Future-Outlier/SkyRL). |
| Campaign dir (git-EXCLUDED, local only) | `IsoExec/test_examples/parallelism/`: `PLAN.md`, `ledger.json`, `cases/<ID>/case.json`, `attempts/<case>/<attempt>/`, `tools/`, design notes, reviews. |
| Tracked PASS summaries | `IsoExec/docs/validation/parallelism/<case>.json` (B-D, T04, T01, B-M, C2, C7 ...). |
| HPC launcher (NOT a git repo) | `/Users/future-outlier/code/NovaSky-AI/hpc-tools`: `./hpc`, `./skyrl-isoexec login`, `bridges2/current/{run_job.sh,container_entrypoint.sh,case_inside.sh}`, `AGENTS.md`. |
| Ops scripts (copied out of the dead session scratchpad) | `IsoExec/test_examples/parallelism/tools/ops/` (see section 5). |
| Codex review prompts + outputs | `IsoExec/test_examples/parallelism/reviews-and-prompts/` and `reviews-astra-*.md`. |
| Worktrees (merged, can be removed) | `worktrees/skyrl-noncolocated-gpu` (fix cherry-picked as SkyRL 3c2d15e3), `worktrees/isoexec-ep-empty-owner` (cherry-picked as IsoExec ea4d242). |
| Ocean (cluster) | `HPC_ROOT=/ocean/projects/cis260291p/hchen61/hpc`; runs at `$HPC_ROOT/runs/<run_id>/{code,output,job.log}`; env `$HPC_ROOT/skyrl-isoexec` (bound at `/mnt/local_store`); evidence mirror `$HPC_ROOT/parallelism-evidence/2026-09-17-parallelism/<case>/<attempt>/` (hard links to the run dir). |

HEADs at handoff: IsoExec `419bf64`+, SkyRL `945b3cff`. Both fully pushed. NOTE: from these commits on the two repos must be upgraded TOGETHER (per-GPU IPC metadata + destination identity in the stream header).

## 2. Hard rules (the user's standing instructions)

1. Commits: `git commit -s`, trailer `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>` (use your own model
   name), one commit per case / per change, push with `env -u GITHUB_TOKEN git push ...`. NEVER amend, NEVER force-push.
2. Passed cases are not re-run. Largest combinations first; bisect only on failure (`bisect_on_failure` in case.json).
3. Implement support first, then test by combinations; print generous debug logs.
4. Significant plans / code get a gpt-6-astra review via Codex CLI at max effort; adopt what is correct, not everything:
   `codex exec --skip-git-repo-check -m gpt-6-astra -c model_reasoning_effort='"max"' -s read-only|workspace-write -C <dir> -o <out.md> - < prompt.md`
   Give it ONE file it may write and tell it to append findings incrementally (a run died on an API error at 260k tokens).
   Problems can be handed to Codex to fix in an isolated git worktree; review + container-test before merging.
5. Budget (user, 2026-09-19): may spend down to 100 SU remaining, BUT frugally -- only runs that add a new proof. Balance 360/505 at 14:20Z.
   GPU-shared = 2 SU per GPU-hour. Submit with walltime 02:00:00, then REDUCE it with scontrol while pending when the queue is slow (backfill).
6. Ocean: quota is now 300 GB with 254 GB free (2026-09-19); storage is no longer a constraint. One env, one code copy on Ocean.
   The agent deleted nothing on Ocean.
7. Shared venv on Ocean: never install into it while jobs run; test tools live in `env-current/tmp/pytest-site`.
8. Login node: light work only, inside the container, `--noconftest` for SkyRL tests, never start Ray, never
   `pkill -f` a pattern your own ssh command line contains.
9. If ssh fails, the USER must run `cd /Users/future-outlier/code/NovaSky-AI/hpc-tools && ./skyrl-isoexec login`
   (never enter credentials yourself). Jobs keep running on the cluster while the laptop is offline.
10. Do not revert the user's own commits (SkyRL `4b821285` "remove code" removed the action-mode
    `check_difference` call; Codex flagged it; it is the user's decision -- report, do not touch).
11. Progress questions must be answered from re-checked state (queue, gate.json, git), never from memory.
12. QUALIFYING topology rows are NOT graduated to ADMITTED yet: that widens production admission and is the
    user's / maintainers' call (pending decision, see section 6).

## 3. Status at handoff

### 3.1 Support implemented (all committed + pushed)

| Side | Axis | State | Key commits |
|---|---|---|---|
| Trainer | TP, DP | GPU PASS (T01, T04) | earlier |
| Trainer | EP = TP x DP (expert TP 1) | GPU PASS (C2-a04) | 097e466, f5c1e0e |
| Trainer | SP | GPU clean in C1/C2/C6 | 0078f6c |
| Trainer | PP | GPU clean (C1-a04), PASS inside C7 | c0319e3, 4a2ae68, 31a53fe |
| Trainer | CP = 2 (`gather_full_keep_owned`, zigzag) | GPU PASS (C7-a01), clean in C6-a01 | 6179750, 14576d0, 45a153c |
| Trainer | expert DP (EP groups that tile TP x DP) | GPU PASS (C9-a01) | 336dce9; SkyRL d128fd0a |
| Engine | TP, dense DP (replicas) | GPU clean / PASS (C1, C2) | 367f824, 7ed95b1 |
| Engine | PP (staged vLLM wrapper) | GPU PASS inside C7-a01 | c9555aa, 06fc242 |
| Engine | EP owned by IsoExec over engine DP | GPU PASS (I06-a02) | 015779c, cafbff6, 3ae5240; SkyRL 4c4c6a47 |
| Engine | EP colocated (CUDA IPC, `local` layout cut per TP and EP destination; checked GPU-UUID pairing) | GPU PASS (C17-a01 on 2 GPUs, C16-a02 at full width TP2 x DP2 x EP4) | 419bf64; SkyRL 945b3cff |
| Sync | pipeline gather re-cut per recipient (trainer TP x PP -> wider engine TP) | GPU PASS (C15-a02) | 988ee1a |
| Both | topology rows of PASSED cases graduated QUALIFYING -> ADMITTED / ADMITTED_SP (user decision) | done | 9e9bc5a |
| Engine | PCP / DCP | NOT implemented, refused by name | see DESIGN-ENGINE-EP.md |

### 3.2 Defects found and fixed this campaign (most recent first)

- **vLLM 0.28 sleep-mode defect (CUDA), found by C15-a01 / C16-a01**: `CuMemAllocator.sleep` unmaps the pool and only then runs
  `empty_cache()`; a cached pool block released by that late call is a double `unmap_and_release` (INVALID_VALUE) that the C
  extension keeps in a sticky global `error_code` and raises at the NEXT Python entry point, the first `wake_up` (verified in
  `csrc/cumem_allocator.cpp` at tag v0.28.0). Worked around in IsoExec `d777f44` (`patch_vllm_cumem_sleep`: empty the cache BEFORE
  the unmap, in every worker). CONFIRMED on GPU by C16-a02 (every worker: 'released 1 cached pool allocation(s) BEFORE the sleep unmap', all wake_ups fine). My first hypothesis (upstream GDN CPR sleep arena) was WRONG:
  C16 failed identically with every arena declined. Details: `attempts/C15/C15-a01/failures.json`.
- Container-only lints (cannot run on macOS): campaign debt fixed in 3b55b71 (4 env reads classified). What still fails in
  `isoexec/checks/tests` inside the container is UPSTREAM's own (zanderjiang 3075001, `ops/moe_sm90`): 7 implicit tensor
  allocations, 2 unclassified build env keys, 2 engagement decliners. Not campaign code; left untouched.
- Harness: the EP-route predicate expected `expert_dp` EP groups, but each pipeline stage has its own -> `expert_dp x PP`
  (72a8622, found by reading the judge BEFORE C10 ran; C10 restaged in place).
- Harness: negative control judged before slower ranks finished writing evidence; consistent_hash routing could
  send a whole step to one replica -> wait for quiescent evidence + `round_robin` (e6fc62a).
- IsoExec one-flag config pinned engine `expert_parallel_size=1` (caught by the login-node preflight) (cafbff6).
- Offline verifier counted engine workers as `engine_dp` only (now dp x tp row workers, dp x tp x pp workers).
- EP backward desync when an owner receives zero routes (pre-existing upstream) -- fixed by Codex (ea4d242).
- Harness predicates judged the wrong thing: PP stages per worker, EP routes indexed by requester, weight acks
  without coverage / destination identity (32cd67d); CP cases the harness cannot judge are refused up front (7b1ada1).
- PP weight gather silently mixed shards when pipeline peers cut for different engine TP ranks -> refused (4e02ae3).
- Non-last engine PP stages never ran the engagement check (06fc242).
- CP scoring used `inv_perm` where `perm` was required (caught on CPU before any GPU run) (45a153c).
- **vLLM 0.28 resolves Model Runner V2 for dense attention-only models**; all IsoExec hooks live on V1 ->
  +-1 ULP normalizer mismatch (C3-a02, C5-a01). Pinned `VLLM_USE_V2_MODEL_RUNNER=0` + install refusal (807b0e7).
- Non-colocated NCCL "invalid usage": sender thread opened the communicator on GPU 0 (CUDA device is per thread)
  -- fixed by Codex in SkyRL 3c2d15e3.
- Earlier ones (ports, CUDA toolkit pins, Ray CPU cap, PP packed length ...) are in `hpc-tools/AGENTS.md` and the ledger.

### 3.3 Cases

| Case | Topology | Result |
|---|---|---|
| B-D, T04, ULP, T01, B-M | serial dense / DP2 / ULP / TP2 / serial MoE | PASS (do not re-run) |
| C2-a04 | trainer TP2+SP x DP2, EP4 + 2 engines TP1 (model M) | **PASS** (gate 32/32, offline PASS, 256 rows V=248320) commit 8464b89 |
| C7-a01 | trainer PP2 x CP2 + engine TP2 x PP2 (A-tiny) | **PASS** (gate 41/41, offline PASS, 384 rows V=151680) commit c7592f8 |
| C9-a01 | trainer TP2+SP x DP2, EP2 (expert DP 2) + 2 engines (M) | **PASS** (gate 34/34, offline PASS, 256 rows) commit 7f4bf9a |
| C6-a02 | trainer TP2+SP x CP2 + 2 engines TP2 (A-tiny) | **PASS** (gate 33/33, offline PASS, 768 rank-row comparisons V=151680) commit 640b79f (a01 was clean but failed two harness judgements) |
| C1-a05 | trainer TP2+SP x PP2 + engine TP2 (M) | **PASS** (gate 35/35, offline PASS, 256 rows V=248320) commit 150c353 (a04 was clean but failed the per-worker stage predicate) |
| I04-a08 | serial trainer + 2 non-colocated replicas (D) | **PASS** (gate 29/29, offline PASS, 128 rows) commit 89adbce |
| I01-a04 | serial trainer + non-colocated engine TP2 (D) | **PASS** (gate 29/29, offline PASS on Ocean AND on the full local copy, 128 rows) commit 2033484 |
| T10-a01 / T06-a01 / I05-a01 | TP2 x EP2 without SP + engine TP1 ASYMMETRIC (M) / trainer CP2 alone (A-tiny) / engine PP2 alone (A-tiny); 2 GPUs each, at HEAD | **PASS** x3 (gates 32/32, 31/31, 35/35; offline PASS; 256 / 384 / 256 rows); rows graduated a138fe5; T10 is the first GPU run of HEAD's asymmetric GPU-UUID pairing |
| C16-a02 | trainer TP2+SP x DP2 EP4 + engine TP2 x DP2 x EP4 COLOCATED on the same 4 GPUs (M) | **PASS** (gate 38/38, offline PASS, 256 rows V=248320; four streams cut per (tp, ep) destination; PLAN I10's engine shape; GPU confirmation of the vLLM sleep fix d777f44); engine row graduated e94be72 |
| C15-a02 | trainer TP2+SP x PP2 -> engine TP4, colocated (A-tiny) | **PASS** (gate 35/35, offline PASS, 256 rows V=151680; four DISTINCT streams per version, rank r -> dst_tp=r/4, each applied by that engine TP rank): first GPU use of the pipeline re-cut 988ee1a |
| B-A-a01 | the RELEASED MiMo-7B-RL: trainer TP4+SP + engine TP4, colocated | **PASS** (gate 31/31, offline PASS, 512 rows V=151680; 15.7 GB weight stream per version, first TP degree 4); TP4+SP rows graduated |
| C12-a01 | trainer PP2 (TP1) -> engine TP2, non-colocated (M) | **PASS** (gate 33/33, offline PASS, 128 rows V=248320; sender = FIRST stage, scorer = LAST stage); PP2-at-TP1 row graduated |
| C11-a01 | trainer TP2+SP -> engine DP2 x EP2, non-colocated (M) | **PASS** (gate 35/35, offline PASS, 256 rows V=248320; first multi-rank trainer behind a non-colocated engine) |
| C10-a01 | trainer TP2+SP x PP2 x EP2 + engine TP2 (M) | **PASS** (gate 38/38, offline PASS, 256 rows V=248320; EP groups g0 / g2, one per stage) commit 51856e1; row graduated 976a990 |
| C17-a01 | trainer TP2+SP + engine DP2 x EP2 COLOCATED on the same 2 GPUs (M) | **PASS** (gate 35/35, offline PASS, 256 rows V=248320; each trainer rank's stream cut per EP destination and applied by exactly that owner) commit bc3e779; TP2+SP rows graduated dc77e27 |
| I06-a02 | serial trainer + engine DP2 x EP2 owned by IsoExec (M) | **PASS** (gate 33/33, offline PASS on Ocean AND on the full local copy, 128 rows; owners [0,8)/[8,16), 25832 / 20888 routes) commit e858b0b |
| I04-a07 / I01-a03 | non-colocated | GPU placement fix worked; then `receive_weights(load_weights=...)` TypeError vs vLLM 0.28 -> fixed d64e18d -> fixed, both passed |
| I06-a01 | engine DP2 x EP2 | port collision (DP RPC port +500) + my over-strict chunked-prefill refusal -> fixed (entrypoint offset 300, 3ae5240) -> fixed, I06-a02 passed |
| C5-a02 | trainer TP2+SP x PP2 + engine TP2 x PP2 (A-tiny) | **PASS** (gate 41/41, offline PASS, 256 rows V=151680) commit 4514e69; C3 is subsumed (C3-a02 / C5-a01 were the V2-runner defect) |

### 3.4 Queue

The ONE queue table is at the top of this file ("RESUME HERE"); it is rewritten at every state change. Always re-check
`squeue -u hchen61` before acting on it.

Defined but NOT submitted (bisect only): T06 (CP2 alone), T12 (expert DP without SP), I05 (engine PP2 alone), C3.
C10 needed one new QUALIFYING topology row `("megatron","sm90",2,2,1,2,1,True)` (IsoExec cc5c7ff); C11 / C12 use rows that already existed.

## 4. Next actions (in order)

1. For EVERY job that leaves the queue (see 3.4), from `IsoExec/test_examples/parallelism/`:
   ```bash
   bash tools/retrieve_attempt.sh <run_id> <slurm_job> <CASE> <ATTEMPT>     # sacct + download + checksums + hard-link mirror
   A=attempts/<CASE>/<ATTEMPT>
   python3 tools/verify_artifacts.py --attempt $A/remote/attempt --submission $A/submission.json --slurm $A/slurm.json --case $A/case.json --out $A/verification.json
   python3 tools/make_summary.py --attempt-dir $A --case $A/case.json --out ../../docs/validation/parallelism/<CASE>.json   # only on PASS
   ```
   PASS = `gate.json` status PASS_LOCAL **and** offline verifier PASS. Then: signed commit of the summary JSON + push,
   update `ledger.json` (attempt state, numbers, SU from `/opt/packages/allocations/bin/job_info <job>`).
   On FAIL: read `job.log`, classify (environment / harness / product), write `$A/failures.json`, fix, resubmit as the
   next attempt id. A gate that fails with clean numerics is usually a harness predicate: replay the fixed predicate on
   the saved `run.log` first (pure functions in `tools/validation/run_skyrl_case.py`).
2. Expected outcomes to watch: C1-a05 should PASS (C1-a04 was numerically clean; C5-a02 already passed).
   C6-a02 should PASS (a01 was clean). C8 / C4 wait on the slow 8-GPU partition. C9 already passed;
   I06 = first engine-EP GPU run (highest risk: vLLM DP lockstep + IsoExec dispatch; on failure bisect I04, B-M).
   I04-a07 / I01-a03 test the non-colocated GPU-placement fix.
3. When C8 passes, C6/C7 are subsumed; when it fails, bisect C6 -> C7 -> T06.
4. MERGED from Codex worktrees (both reviewed, CPU + container tested, NO GPU run yet -- their first GPU runs are queued):
   pipeline weight gather re-cut per recipient (IsoExec `988ee1a`; case C15) and colocated engine EP (IsoExec `419bf64` +
   SkyRL `945b3cff`; cases C16 / C17). Briefs + Codex notes: `reviews-and-prompts/codex-*-PROMPT.md` / `-NOTES.md`. The worktrees
   under `/Users/future-outlier/code/NovaSky-AI/worktrees/{pp-recut,colocated-ep}` are merged and can be removed. The open risk
   from Codex's notes (sleep / wake_up of several vLLM DP engine cores under colocation) did not materialise: C17-a01 PASSED.
   Other remaining engineering (none blocking): engine EP shape 2 (TP2 x DP2 x EP4, colocated local layout with
   destination `ep_rank`); re-cutting a PP-gathered logical tensor per recipient (would admit trainer TP2 x PP2 ->
   engine TP4); engine PCP/DCP (needs a certified V2 adapter / attention-backend work); Codex watch items in
   `reviews-astra-approach.md` (CP gradients, optimizer save/resume under CP, SP stamping by name suffix).
5. Open decisions for the user: graduate QUALIFYING rows to ADMITTED after passes? restore the action-mode
   equality gate (SkyRL 4b821285)? B-A on the real MiMo-7B (needs 2-4 GPUs)?

## 5. Ops cheat sheet (`tools/ops/`, all self-locating; run from anywhere)

```bash
cd /Users/future-outlier/code/NovaSky-AI/hpc-tools && ./skyrl-isoexec login       # USER does this when ssh sockets die
OPS=/Users/future-outlier/code/NovaSky-AI/IsoExec/test_examples/parallelism/tools/ops
bash $OPS/submit_case.sh <CASE> <ATTEMPT> <GPUS>          # stage HEADs of both repos (trees must be clean) + hpc run + record attempt
bash $OPS/restage_pending.sh <run_id> <job> <CASE> <ATTEMPT>   # swap code of a PENDING job in place, keeps queue position
bash $OPS/watch_case.sh <run_id> <job>                    # filtered log follower for ONE job (use as a Monitor; re-arm every 30 min)
python3 $OPS/watch_all.py RUN:JOB:LABEL ...              # ONE quiet monitor for many jobs (start, verdict lines, refusals, terminal state)
bash $OPS/process_attempt.sh <run_id> <job> <CASE> <ATTEMPT>   # retrieve + offline verify + summary on PASS; prints commit-message numbers
bash $OPS/remote_verify.sh <run_id> <job> <CASE> <ATTEMPT>     # same verification ON OCEAN when the DTN socket is down
python3 $OPS/watch_queue.py                               # queue state changes
bash $OPS/remote_pytest.sh <pytest args>                  # IsoExec tests inside the container on the login node (HEAD + dirty files)
SKY_SRC=<skyrl checkout> bash $OPS/remote_pytest_skyrl.sh <pytest args>    # SkyRL tests (--noconftest)
bash $OPS/run_cpu_suites.sh /Users/future-outlier/code/NovaSky-AI/IsoExec out.txt   # local suites; baseline = suite-slice-stage.txt (16 failed + 2 errors are macOS-only)
# config preflight of staged runs (SkyRL validate_cfg on the staged code, login node, inside the container):
#   upload preflight_inside.sh + preflight_case_config.py to $WORK_ROOT/env-current/tmp/ then
#   apptainer exec --bind $W:/mnt/local_store --bind $H/runs:/mnt/local_store/runs <sif> bash /mnt/local_store/env-current/tmp/preflight_inside.sh <run_id>...
```
ssh ControlPaths: login `/var/folders/3z/bsm4cddd4q18b_jc_2b2my4h0000gn/T/hpc-ssh-501/8bd7cec88d3b13cb`,
DTN `.../b8e7a69fa6c5bc22`. `scp` to the login node is refused: pipe with `ssh host 'cat > file'`.
Known-good evidence of a healthy run: `Initializing a V1 LLM engine`, `gpu_model_runner.py` (not `gpu/model_runner.py`),
engine-side `[ISOEXEC-ROWINV-LOGPROB] CENSUS` lines, `[ISOEXEC-WEIGHTS] sent/applied` with matching `source_sha256`,
negative control refusal with `mismatch_count=1`.

## 6. Documents to read for depth

`PLAN.md` (campaign contract), `ledger.json` (every attempt, root cause, SU, observations), `DESIGN-SP-CP.md`,
`DESIGN-CP-PLAN.md`, `DESIGN-ENGINE.md`, `DESIGN-ENGINE-EP.md`, `reviews-astra-approach.md` (whole-campaign review,
open findings), `reviews-astra-engine-ep-plan-v1.md`, `reviews-astra-cp-plan-v1.md`, `probes/*.json`,
`hpc-tools/AGENTS.md` (pitfalls), `attempts/*/*/failures.json`.

## 7. After the campaign: slimming SkyRL PR #2223 and refactoring the IsoExec <-> SkyRL seam (analysis 2026-09-19, NOT started)

The user wants the experiments finished FIRST, then this. Nothing below has been changed yet.

- SkyRL PR https://github.com/NovaSky-AI/SkyRL/pull/2223 IS our branch (`Future-Outlier:codex/full-distribution-mode`, head `945b3cff`, draft, empty
  description, +2627/-95, 46 files; production ~1200 lines, tests ~1400). It is CONFLICTING with upstream main (7 files) because upstream
  #2142 "vLLM Stateful Weight Sync Sender" (46afa94f, 73 files) REPLACED SkyRL's weight-sync layer: `broadcast_strategy.py`, `cuda_ipc_strategy.py`,
  `transfer_strategy.py`, `weight_extractor.py` are gone; senders/receivers are vLLM-native engines registered by name
  (`weight_sync/register.py`, `weight_senders.py`, `weight_receivers.py`), extractors are `WeightSource`s (`sources.py`,
  `megatron_worker._build_weight_source`). #2231 (RemoteInferenceGenerator) also touches `remote_inference_client.py`.
- IsoExec imports SkyRL internals that upstream removed (`weights.py`: `weight_sync.base.WeightChunk`, `weight_extractor.WeightExtractor`,
  `get_transfer_strategy`; `vllm.py`: `NewInferenceWorkerWrap`). A rebase must port IsoExec's integration to `WeightSource` + the engine registry.
  UNVERIFIED: whether vLLM's native trainer engines have the defects fixed in the old senders (sender-thread CUDA device, rank-0-only IPC
  metadata) and whether they allow a different stream per destination. All 23 PASSes used the OLD weight-sync layer: after a rebase re-qualify
  4-5 representative cases (colocated TP / PP / EP, non-colocated).
- OVER-IMPLEMENTED IN SKYRL (move / delete / split), in this order:
  1. Move to IsoExec: `validate_logprob_comparison` rule table (`skyrl/train/utils/utils.py`, 139 lines, ~35 rules, mostly IsoExec admission policy)
     + `tests/train/test_full_distribution_config.py` (358 lines); SkyRL keeps a 3-line hook. Every new parallel shape needed commits in BOTH
     repos because of this table (SkyRL bdce909f, d128fd0a, 4c4c6a47, part of 945b3cff). Also: IsoExec-specific RPC names in
     `remote_inference_client.py` (`uses_isoexec`, `isoexec_verify_after_wake`, `get_weight_sync_destinations`) -> one generic collective_rpc
     method; the `startswith("isoexec.")` branch in `broadcast_strategy.py`.
  2. Delete dead code (no callers in `skyrl/`): `skyrl/backends/skyrl_train/utils/full_distribution.py::check_full_logprobs` (+ test),
     `model_utils.py::from_parallel_logits_to_full_logprobs` (+ test).
  3. Split into separate upstream PRs (generic SkyRL fixes, not this feature): Modal example (~395 lines); non-colocated NCCL sender GPU binding +
     UUID placement check + `get_gpu_uuids` (~420 lines, mostly tests); per-GPU IPC metadata (~190); vLLM port slots / DP port offset /
     `router_init_kwargs` (~130); asymmetric-colocation GPU sizing (~70). (The two transport items patch files #2142 deleted: re-evaluate.)
  4. Duplicate hook pair `channel_config` + `init_model` in `megatron_worker.py` (lines ~1120/1140 and ~2040/2060) -> one helper.
- MUST STAY IN SKYRL (minimal set, ~300-350 production lines): config fields; the full-row DATA PATH (engine returns full logprobs,
  `generate_wire` pack/unpack, generator -> training batch `rollout_full_logprobs` -> worker); ~9 hooks (call sites); engine-args hook and
  `ISOEXEC*` env forwarding to Ray actors; process launch / placement / ports; sleep / wake initiation. Everything numeric or
  parallelism-specific already lives in `isoexec/integrations/skyrl/` (1558 lines).
- Process picture: IsoExec is a LIBRARY inside three kinds of process, it owns none: (1) driver (Ray task `run`): config resolve only;
  (2) `MegatronPolicyWorkerBase` Ray actors, one per trainer GPU: trainer host, full-row verification before the optimizer, weight extractor,
  colocated pairing; (3) `VLLMServerActor` -> `EngineCore` -> `Worker_TPx` processes: engine host, sampler full-row hook, weight receiver,
  vLLM patches (entered through SkyRL-applied engine args + IsoExec's `vllm.general_plugins` entry point). The SkyRL driver owns ALL control flow.
