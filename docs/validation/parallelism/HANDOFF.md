# HANDOFF: SkyRL + IsoExec full-distribution parallelism campaign

Last updated: 2026-09-18 22:28Z (offline) by Claude (Fable 5.1). Written so ANY coding agent can take over cold.
Read this file first, then `PLAN.md`, then `ledger.json` (the machine-readable source of truth), then
`/Users/future-outlier/code/NovaSky-AI/hpc-tools/AGENTS.md` (every operational pitfall hit so far).

## RESUME HERE (rewritten 2026-09-18T23:14:59Z; the laptop was offline 22:28Z-22:45Z, nothing was lost)

Everything is committed and pushed (IsoExec `150c353`+, SkyRL `4c4c6a47`). Re-check `squeue -u hchen61` first.

| Attempt | Slurm | run_id | GPUs | State at 23:14Z | What it proves |
|---|---|---|---|---|---|
| C9-a01 | 46386856 | efb7a5c1d86c4401 | 4 | RUNNING (since ~22:20Z) | first expert-DP GPU run (TP2+SP x DP2, EP2) |
| C6-a02 | 46390008 | c40563cce0e2491a | 4 | PENDING | TP2+SP x CP2 + 2 engines (a01 was numerically clean) |
| C8-a01 | 46384246 | 34d61351ea804249 | 8 | PENDING | LARGEST: TP2+SP x PP2 x CP2 + 2 engines TP2 x PP2 |
| C4-a02 | 46378822 | 8eca444b97374346 | 8 | PENDING | TP2+SP x PP2 x DP2 + 2 engines TP2 |
| I04-a08 | 46396035 | bcdf6c0e96c94d80 | 3 | PENDING | non-colocated, 2 replicas: NCCL receive fix (d64e18d) |
| I01-a04 | 46396392 | 5307ef50571942e7 | 3 | PENDING | non-colocated engine TP2: same fix |
| I06-a02 | 46396292 | e5f41efe8f5647bd | 3 | PENDING | first engine-EP run (DP2 x EP2); a01 showed vLLM's lockstep DP core starts |

NOTE: C8-a01, C4-a02, C9-a01 and C6-a02 were staged BEFORE the NCCL-receive fix; they are COLOCATED (CUDA IPC), which
never used that path, so they do not need a restage. Ocean is at 46 GB used (54 GB free): close to the 50 GB floor --
see "Open decisions" about deleting failed attempts' run outputs.

## 0. 快速摘要（給使用者）

- 目標：在 PSC Bridges-2（H100）上驗證 SkyRL + IsoExec 各種 parallelism 組合下，trainer 與 engine 的
  full-vocabulary logprob rows **bit 對 bit 相等**。
- 已 PASS：B-D、T04（DP2）、ULP、T01（TP2）、B-M（MoE 單卡）、**C1**（TP2+SP×PP2 + engine TP2）、**C2**（TP2+SP×DP2、EP4、2 engines）、
  **C7**（trainer PP2×CP2 + engine TP2×PP2，第一個 CP 與第一個 engine PP 的 PASS）、
  **C5**（trainer TP2+SP×PP2 + engine TP2×PP2，V2 runner 修正後 PASS）。
- 正在跑／排隊：C9-a01（running）；C6-a02、C8-a01、C4-a02、I04-a08、I01-a04、I06-a02（pending）。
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

HEADs at handoff: IsoExec `4514e69`+, SkyRL `4c4c6a47`. Both fully pushed.

## 2. Hard rules (the user's standing instructions)

1. Commits: `git commit -s`, trailer `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>` (use your own model
   name), one commit per case / per change, push with `env -u GITHUB_TOKEN git push ...`. NEVER amend, NEVER force-push.
2. Passed cases are not re-run. Largest combinations first; bisect only on failure (`bisect_on_failure` in case.json).
3. Implement support first, then test by combinations; print generous debug logs.
4. Significant plans / code get a gpt-6-astra review via Codex CLI at max effort; adopt what is correct, not everything:
   `codex exec --skip-git-repo-check -m gpt-6-astra -c model_reasoning_effort='"max"' -s read-only|workspace-write -C <dir> -o <out.md> - < prompt.md`
   Give it ONE file it may write and tell it to append findings incrementally (a run died on an API error at 260k tokens).
   Problems can be handed to Codex to fix in an isolated git worktree; review + container-test before merging.
5. Budget: allocation 463/505 SU left at 20:49Z; campaign cap 400. GPU-shared = 2 SU per GPU-hour. Walltime 02:00:00.
6. Ocean: keep >= 50 GB free of the 100 GB quota (42.9 GB used at handoff). One env, one code copy on Ocean.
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
| Trainer | expert DP (EP groups that tile TP x DP) | code + CPU tests; GPU pending (C9) | 336dce9; SkyRL d128fd0a |
| Engine | TP, dense DP (replicas) | GPU clean / PASS (C1, C2) | 367f824, 7ed95b1 |
| Engine | PP (staged vLLM wrapper) | GPU PASS inside C7-a01 | c9555aa, 06fc242 |
| Engine | EP owned by IsoExec over engine DP | code + CPU tests; GPU pending (I06) | 015779c, cafbff6; SkyRL 4c4c6a47 |
| Engine | PCP / DCP | NOT implemented, refused by name | see DESIGN-ENGINE-EP.md |

### 3.2 Defects found and fixed this campaign (most recent first)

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
| C6-a01 | trainer TP2+SP x CP2 + 2 engines TP2 | numerics clean; FAILED on two harness defects (fixed) -> **C6-a02 queued** |
| C1-a05 | trainer TP2+SP x PP2 + engine TP2 (M) | **PASS** (gate 35/35, offline PASS, 256 rows V=248320) commit 150c353 (a04 was clean but failed the per-worker stage predicate) |
| I04-a07 / I01-a03 | non-colocated | GPU placement fix worked; then `receive_weights(load_weights=...)` TypeError vs vLLM 0.28 -> fixed d64e18d -> **I04-a08 / I01-a04 queued** |
| I06-a01 | engine DP2 x EP2 | port collision (DP RPC port +500) + my over-strict chunked-prefill refusal -> fixed (entrypoint offset 300, 3ae5240) -> **I06-a02 queued** |
| C5-a02 | trainer TP2+SP x PP2 + engine TP2 x PP2 (A-tiny) | **PASS** (gate 41/41, offline PASS, 256 rows V=151680) commit 4514e69; C3 is subsumed (C3-a02 / C5-a01 were the V2-runner defect) |

### 3.4 Queue at handoff (2026-09-18 ~22:20Z). Re-check with `squeue -u hchen61` before acting.

| Attempt | Slurm | run_id | GPUs | State | Staged IsoExec / SkyRL |
|---|---|---|---|---|---|
| C1-a05 | 46384291 | 7d7620ac71224505 | 4 | RUNNING (negative control refused correctly at 22:22Z, main phase started) | 06fc242 / 3c2d15e3 |
| I04-a07 | 46386186 | 9b160dfb9bb9459b | 3 | RUNNING | e6fc62a / 4c4c6a47 (restaged) |
| C6-a02 | 46390008 | c40563cce0e2491a | 4 | PENDING | e6fc62a / 4c4c6a47 |
| C8-a01 (LARGEST: TP2+SP x PP2 x CP2 + 2 engines TP2 x PP2) | 46384246 | 34d61351ea804249 | 8 | PENDING | e6fc62a (restaged) |
| C4-a02 (TP2+SP x PP2 x DP2 + 2 engines TP2) | 46378822 | 8eca444b97374346 | 8 | PENDING (Resources) | e6fc62a (restaged) |
| C9-a01 (expert DP: TP2+SP x DP2, EP2) | 46386856 | efb7a5c1d86c4401 | 4 | PENDING | e6fc62a (restaged) |
| I01-a03 (engine TP2 non-colocated) | 46386190 | ed9cc8639ae747d5 | 3 | PENDING | 7b1ada1 / 3c2d15e3 |
| I06-a01 (engine DP2 x EP2, first engine-EP run) | 46388963 | 2b4261528c0847cb | 3 | PENDING | e6fc62a / 4c4c6a47 (restaged) |

Defined but NOT submitted (bisect only): T06 (CP2 alone), T12 (expert DP without SP), I05 (engine PP2 alone), C3.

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
   C6-a02 should PASS (a01 was clean). C8 / C4 wait on the slow 8-GPU partition. C9 = first expert-DP GPU run;
   I06 = first engine-EP GPU run (highest risk: vLLM DP lockstep + IsoExec dispatch; on failure bisect I04, B-M).
   I04-a07 / I01-a03 test the non-colocated GPU-placement fix.
3. When C8 passes, C6/C7 are subsumed; when it fails, bisect C6 -> C7 -> T06.
4. Remaining engineering (none blocking): engine EP shape 2 (TP2 x DP2 x EP4, colocated local layout with
   destination `ep_rank`); re-cutting a PP-gathered logical tensor per recipient (would admit trainer TP2 x PP2 ->
   engine TP4); engine PCP/DCP (needs a certified V2 adapter / attention-backend work); Codex watch items in
   `reviews-astra-approach.md` (CP gradients, optimizer save/resume under CP, SP stamping by name suffix).
5. Open decisions for the user: delete failed/void attempts' `runs/<run>/output` on Ocean after local retrieval (needed to stay >= 50 GB free; I did NOT delete anything)? graduate QUALIFYING rows to ADMITTED after passes? restore the action-mode
   equality gate (SkyRL 4b821285)? B-A on the real MiMo-7B (needs 2-4 GPUs)?

## 5. Ops cheat sheet (`tools/ops/`, all self-locating; run from anywhere)

```bash
cd /Users/future-outlier/code/NovaSky-AI/hpc-tools && ./skyrl-isoexec login       # USER does this when ssh sockets die
OPS=/Users/future-outlier/code/NovaSky-AI/IsoExec/test_examples/parallelism/tools/ops
bash $OPS/submit_case.sh <CASE> <ATTEMPT> <GPUS>          # stage HEADs of both repos (trees must be clean) + hpc run + record attempt
bash $OPS/restage_pending.sh <run_id> <job> <CASE> <ATTEMPT>   # swap code of a PENDING job in place, keeps queue position
bash $OPS/watch_case.sh <run_id> <job>                    # filtered log follower (use as a Monitor; re-arm every 30 min)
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
