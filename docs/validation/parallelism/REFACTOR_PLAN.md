# SkyRL / IsoExec refactor 與改動後驗證計畫

狀態：**DRAFT — WAITING FOR USER APPROVAL**。本文件不是執行 refactor、rebase、新增 backend 或重跑全部 GPU cases 的授權。

目前實驗先收尾；本 PR 只處理 vLLM + Megatron。verl / slime 是 integration 邊界的設計約束，不在本次實作。

## 1. 名詞與判定範圍

- **refactor**：改 implementation 的位置或結構，保留外部行為、數值、預設值、拒絕條件與生命週期。例如把 admission policy 搬進 IsoExec，不等於新增支援。
- **bug fix**：以可重現的失敗證明 contract 被違反，再修到同一 reproducer 通過。例如 reference 收到 policy-only evidence；不能只加一個永遠走不到的 guard。
- **qualification**：對確切 source pair、checkpoint/fixture、resolved topology、runtime 與硬體建立證據，不是「同一個 case 名稱曾 PASS」就永久有效。
- **full-distribution compare**：對每個被選中的 response occurrence，比較 trainer / engine 的全部 vocabulary fp32 bits。TP 下每 rank 比較一段 vocabulary，必須另外證明 slices 合起來完整覆蓋 `[0,V)`。
- **control/data seam**：framework 原本掌握的呼叫時機或資料欄位；保留這個接口，不代表其 implementation 必須寫在 SkyRL。
- **historical PASS**：舊 SHA 的實驗成立；**source-derived non-impact**：讀過差異，未碰到該 case 的路徑；兩者都不是新 SHA 的 GPU measured PASS。

本路徑的 trainer SP 使用 TP ranks；CP=2 保持 residual stream 的 token partition，但 attention 暫時 gather 完整 Q/K/V、計算後只保留自己負責的 rows。這證明的是已實作的 correctness 路徑，不是 CP attention memory/throughput scalability。engine EP 使用 IsoExec 在 vLLM DP×TP group 上的 expert dispatch，不是 vLLM-native all-to-all。PCP/DCP 仍拒絕。

## 2. 已確認的基線與限制

以 IsoExec `ed406e0`、SkyRL production `945b3cff` 為 review 基線；SkyRL `7bf1dfa6` 只補強 test，沒有更動 production。24 份 tracked PASS summaries 不等於原始 PLAN 所有 rows 都完成。C4 / C8 / C13 / C14 仍待 Slurm 執行；live state 以 HANDOFF/ledger 的最新查詢為準。

- S1 是 released MiMo-7B-RL：4 iterations、5 個 acknowledged weight versions、1,024 unique full response distributions，零 bit mismatch。
- C5/C6/C7/C15/T06/I05 的 A-tiny 是 generated fixture；不能寫成 released MiMo 在那些 PP/CP topology 已驗證。
- T10-a01 的 SP=false；I06-a02 是 engine DP+EP，不是原始 I06 的 PCP/DCP。
- C13 是 EP4 / expert-DP1；原始 T12 要 EP2 / expert-DP2，不能互相替代。
- 現有 receipts 使用舊 weight-sync。上游 #2142 已 merged；新 `WeightSource` / trainer-engine 路徑沒有這批 GPU certification。
- reference/KL、graphs、resume、async RL、nonzero dropout、cross-node、LoRA、FP8 不因這批 full-row PASS 自動成立。
- PSC container 的補驗為 137 PASS / 1 FAIL：`test_host_cpu.py:673` 要求 `compat.MCORE_VERSION_VERIFIED=0.19.0`，但 actual MCore 是 0.20.0。此 constant 在本 PR 基線已存在；不能因此推論本 PR 的 runtime 出錯，也不能略過此 FAIL 宣稱 compatibility suite 全綠。F1 需 source-audit inventory 的 ABI/semantics 後才更新 qualified-version 記錄，不降級正在使用的 shared environment 或直接放寬 assertion。

## 3. 哪些留在 SkyRL，哪些搬到 IsoExec

| 功能 | SkyRL 必須保留的責任 | 可移至 IsoExec 的 implementation | source 依據 / 限制 |
| --- | --- | --- | --- |
| Config | opt-in schema、CLI parsing、呼叫 validator；預設不 import IsoExec | topology、precision、model、comparison admission policy | `SkyRL/skyrl/train/utils/utils.py:563`；`isoexec/integrations/skyrl/config.py:17` 已有另一份規則。合併時保持相同接受/拒絕集合 |
| Full-row transport | endpoint 回傳欄位、generator/training batch 保存欄位、mask/packing 對齊 | fp32 codec、payload validation、row identities、comparison | `generate_wire.py:59,82` 是純 codec；`trainer.py:941,1394` 是 native data-flow seam，不能移除欄位後宣稱功能相同 |
| Trainer | Megatron actor/schedule、policy/ref 生命週期、optimizer 邊界 | host construction、scoring hooks、gradient finalizer、logical weights | `megatron_worker.py:1070,2001`；`megatron_model_wrapper.py:203,384`；IsoExec 已擁有 scoring/model implementation |
| RPC / wake verification | broadcast/await RPC 的 generic 能力、native sleep/wake 時機 | `isoexec_*` RPC 名稱、destination parsing、wake 後 model checks | `remote_inference_client.py:1001,1109,1141,1420`；現有 `_call_all_servers` 是 private helper，public façade 是待討論的小 extension，不是假裝現成 public API |
| Process / env / placement | Ray actor 與 placement-group 建立、resource scheduling、何時 offload/wake | IsoExec env/engine arguments、model-specific sleep policy、UUID pairing validation | `main_base.py:119,270`；`server_group.py:151`；`isoexec/integrations/skyrl/placement.py`。不讓 IsoExec 另外建立 cluster |
| Weight sync | native update bracket、所有 rank 參與、成功後切換 version、failure/cleanup | logical source、PP gather/re-cut、destination-owned metadata、sender/receiver adapter、hash/handshake | current `weights.py:11,13` 依賴將被上游移除的 `WeightChunk/WeightExtractor`；新 adapter 必須另外 port，不是改 import 名稱就好 |

對 Fable 結論的修正：**codec、RPC 名稱、byte transport implementation 並非天生必須在 SkyRL**。真正不可省的是可達的呼叫時機、資料契約與錯誤傳播。SkyRL 目前 `_setup_trainer` 直接選 `PolicyWorker/RefWorker`，沒有在此找到可直接替換全部 hooks 的 public worker plugin；不為省行數加 global monkeypatch 或大型 plugin framework。

上游 `eb4a93f7` 的 `weight_sync/register.py` 支援向 vLLM receive/trainer factories 以 class path 註冊；但 `weight_senders.py::_build_sender_init_info` 仍需辨識 backend，單純 register 不會自動接上所有路徑。可提出小型 selection/adapter hook，implementation 放 IsoExec。另，該版 `workers/worker.py::_weight_sync_thread` 已明確在 thread 內設 CUDA device；不能繼續聲稱這個舊 bug 必須原樣重加。per-destination IPC 與版本/ownership contract 仍須 source 和實驗重新確認。

另已讀取 PSC 實際安裝的 vLLM `ipc_engine.py:328,411,435`：`_all_gather_and_merge_handles` 只 merge handles，`_send_packed`/`_do_send` 發送 sender 本地的 names/shapes/sizes。因此新 backend 不能只換成 `WeightSource` 就假設支援每個 GPU 不同 metadata；IsoExec adapter 必須維持 destination-owned metadata，C16 是必要的 GPU 驗收。這是 migration 的具體限制，不是目前已 qualified 舊 sender 的新 bug。

目前兩個 helper 在兩個 repo 的 production 中無 call site：`utils/full_distribution.py::check_full_logprobs`、`distributed/megatron/model_utils.py::from_parallel_logits_to_full_logprobs`。只在確認沒有 public compatibility 承諾後移除；真正的比較仍在 IsoExec scoring/rowinv，不能用這兩個 helper 的 tests 冒充 production coverage。

不預先承諾「剩 300–350 行」：沒有實際 patch 前，這不是可驗證的驗收標準。驗收是功能不減、package 可安裝、非 opt-in 路徑不受影響、framework-specific coupling 留在 integration adapter。

## 4. 執行順序與停止點

1. **F0 — campaign 收尾，現在可做。** 完成四個既有 jobs；terminal attempt 依序 retrieval → hashes → gate → offline verification → summary → signed commit/push → exact topology graduation。失敗先保存/classify，再針對原因修正；不複製排隊 jobs。
2. **F1 — 凍結基線與 review，現在可做。** 保存 source pair、每個 PASS 的 frozen case/argv/model hashes、env/import paths；確認未完成/替代案例與原始要求的差異。完成 MCore 0.19 inventory 對 actual 0.20 的 ABI/semantics audit，再更新 qualified-version 記錄並重跑 container compatibility suite，不能直接改字串消除 FAIL。已做的 reference-dispatch test fix 獨立成 `7bf1dfa6`，不混入 refactor。
3. **Approval A。** 使用者看過本文件，選定 F2–F4 的範圍。未核准不改 architecture。
4. **F2 — policy consolidation。** 把 IsoExec-specific admission table/測試移入 IsoExec；SkyRL 保留 schema、必要 generic consistency checks、lazy opt-in call。CPU differential test 比較舊/新 accept/refuse/config resolution；先不換 numerical 或 weight-sync backend。
5. **F3 — codec/helper relocation。** 移 codec 與 IsoExec-specific helper，保留 endpoint/transport/mask schema。由 adapter 轉換成 framework-owned batch，禁止 core import SkyRL。移除兩個確認無 production caller 的 helpers。按第 5 節選擇最小 end-to-end 驗證。
6. **F4 — RPC/lifecycle seam。** 移硬編碼 IsoExec RPC、wake/placement checks 的 implementation，保留 native await/order/error propagation。必要 generic hook 先列明 API，再實作；不擴大 unsupported config。
7. **Approval B — upstream migration。** 重新讀當時 upstream HEAD、diff/CI，再確認是否 rebase。禁止現在對兩個 active campaign checkout rebase。generic port/device/IPC fixes 先判斷上游是否已有；分 PR 是另外的發布決定，不能自行開 PR。
8. **F5 — 新 weight-sync adapter。** IsoExec 實作適合新 API 的 `WeightSource` 與註冊 sender/receiver。`metadata()` 與 iterator 的 names/dtypes/shapes/order 必須完全一致；保留 collective 參與、PP re-cut、EP ownership、GPU UUID 綁定、bounded-memory streaming、版本 ack 與拒絕。不把舊策略刪掉再靠 trial-and-error 填回功能。
9. **F6 — 依 impact matrix qualification。** 一次執行一個新 attempt，失败先修；每個 case PASS 保存、signed commit、push，才進下一個。未受影響的旧 PASS 不重跑。較新的完整 source pair 必須記在新 receipt。
10. **F7 — PR description 材料。** 整理 scope、exact results、原始需求缺口、實際模型/版本、known limits、reproduce paths。先提供可貼上的文字，不把未核准的 PR 修改當成自動步驟。

每個可 review 的 change 都獨立 `git commit -s` 並 push；兩個 repos 有依賴時先推 IsoExec，再推指向它的 SkyRL，記錄 pair。push 成功不等於 GPU-qualified；等待 GPU 的 change 明確標為 `AWAITING_QUALIFICATION`。不 amend、不 force-push。

## 5. 改了什麼，就跑什麼

下表是 **選擇規則，不是現在全部開跑的清單**。case ID 指 preserved attempt 的 exact manifest；新實驗用新 ID，不能覆蓋 historical attempt。

| 改動範圍 | 先跑的 CPU / container checks | 最少 relevant H100 proof | 不能用什麼代替 |
| --- | --- | --- | --- |
| Docs / receipt / retrieval / test-only fix | 原始 artifact 離線重驗；失敗 exit code injection；test mutation 必須被抓到 | **0 GPU**，除非發現 artifact 不能證明原本 claim | 因 metadata 修正重跑原本 PASS |
| Config / import / policy 搬移 | old/new accepted/rejected configs 一致；IsoExec absent + opt-in off；各 actor 環境與 staged config preflight | 純等價搬移且 resolved launch config 完全相同：0；launch wiring 有變：B-D；placement sizing 也變：加 T10-a01 envelope | 只測 validator helper，不經 launch resolution |
| Codec / generator / batch / mask / scorer hook | dtype/bits round-trip、truncation、unequal response length、left padding、reorder、missing/mixed payload、reference 排除、one-bit refusal | B-D；若動 microbatch/TP/CP mapping，加受影響的 C6/C7 | mocked comparator 回傳成功、只有 sampled token 一樣 |
| RPC/wake/IPC adapter | every-worker dispatch、partial failure、missing/duplicate UUID、wrong destination、stale version、finish cleanup；真正 native callback | T10（asymmetric）；C15（PP re-cut）；C16（每個 TP/EP destination 不同 stream）。sleep core 有變另加 B-D 的 GDN path | IPC generic buffer 單元測試或一張卡證明多 destination |
| NCCL / 新 WeightSource / upstream transport | new registry/import contract、metadata/iteration equality、device-thread guard、rank collectives、failure propagation | B-D → T10 → C15 → C16 → C11 → C12 → C14；若 common source/group/control-plane 也重寫，依下列段落加 C9 / I04 / C6 / C7 | 「舊的 transport 已 PASS」；C16 的 IPC PASS 代替 C14 的 NCCL |
| TP/SP collective、norm stamping、backward | 真正多 process Gloo + CPU oracle；grad sum 次數與 scale；SP flag 真正觸及 activation layout | TP-only T01、SP-bearing C6 或 C15；以改動影響決定，不能只用 SP=false 的 T10 | 只有 finite grad / weights changed |
| CP layout/attention/scoring | packed zigzag + owner/permutation、unequal lengths、zero selected rows rank、gather adjoint；CPU float64 reference | T06 最小 CP2 reproducer；修好後只補受影響 composite：C6（SP+CP）、C7（PP+CP），兩者都改到再加 C8 | 把完整未 partitioned transformer 複製在兩 rank；把 kernel fallback 當成功 |
| EP dispatch / expert-DP / expert export | zero-route owner autograd、跨 rank routing、ownership、replica gradient reducer 與 dtype/shape | C17/C16 的最小適用者；expert-DP logic 改到必跑 C9。PP+expert-DP 改到需 exact EP2/DP2/PP2 新 case | C13 的 EP4 / expert-DP1 代替 EP2 / expert-DP2 |
| PP slicing/schedule/export | stage tiling、non-first packed input、per-stage topology vote、re-cut/reject | C12（first-stage sender / last-stage scorer）與 C15（wider destination TP）；engine PP receiver 改到加 I05 或 C7 | 只有 final stage 的 forward receipt |
| Policy/ref common hooks、KL integration | reference 不收 policy rows、不走 policy comparator；policy compare 在 optimizer 前；reference weights 不被更新 | **R-REF**，D、1 H100 起、2 iterations、KL 開啟且 coef>0，單獨 reference actor，colocated offload | 現有全關 KL 的 cases；本次 mocked dispatch test |
| Default/action path或model init/wake共用邏輯 | opt-in off 行為不變；action 不強加 full payload；維持使用者移除 action equality enforcement 的決定 | **R-ACTION** D 1 H100；只有實際改到時才跑 | 重新加回使用者刻意移除的 assertion |
| Importer / large model stream / repeated lifecycle | exact checkpoint hash、chunk ordering/peak retention、version transitions | B-A released MiMo TP4+SP；只在 repeated sleep/version/cache state 改到時以 S1 四 iterations 取代 B-A | A-tiny fixture 當 7B learned checkpoint；每次 refactor 都跑 soak |

完整替換 weight-sync 時，至少前述七個基本案例；必須逐項審核額外 branches：

- **C9**：新 source 若處理 expert replica groups，必跑 expert-DP=2；EP4 沒有這個分支。
- **I04**：control-plane fan-out 改動時，必跑兩個獨立 dense servers，不是 vLLM native DP。
- **C6**：two-server×TP2 routing 或 TP/CP scorer mapping 改動時必跑。
- **I05 / C7**：若所有 engine PP 接收路徑都換掉，必須跑一個真正 engine PP case；C7 同時覆蓋 CP+PP 但不證明所有 TP=1 形狀。
- **C4/C8/C13**：只有 diff 碰到其額外組合不變量才重測，或小 case 無法證明等價時升級。不能以 primitive 分別 PASS 自動宣稱新 composite PASS。

實作前對每個受影響 call path 填入 `required / not affected / unverified` 及 source 理由；`unverified` 不能自行當 `not affected`。若需要的集合超過額度，減小 patch 範圍或請使用者決定，不能削弱 gate。

## 6. 建議 GPU reservations 與固定順序

先做 0-SU checks，再跑被選中的案例，以下順序過濾後執行。這些是 walltime **maximum reservations**，不是預估實際扣款。舊 duration 只協助 sizing，換 backend 後不得視為保證。

| 順序 / envelope | H100 billed | 建議 TimeLimit | Max SU | 已量過的相近 elapsed |
| --- | ---: | --- | ---: | --- |
| B-D serial D / full compare | 1 | 01:15 | 2.5 | 45:46 |
| T10-a01 asymmetric TP2/EP2, SP=false | 2 | 01:15 | 5 | 50:51 |
| C15-a02 TP2+SP×PP2 → TP4 IPC, A-tiny | 4 | 01:15 | 10 | 33:36 |
| C16-a02 TP2+SP×DP2/EP4 → TP2×DP2/EP4 IPC, M | 4 | 01:15 | 10 | 35:44 |
| C11-a01 TP2+SP → DP2/EP2 NCCL, M | 4 | 01:15 | 10 | 31:48 |
| C12-a01 PP2 → TP2 NCCL, M | 4 | 01:15 | 10 | 33:18 |
| C14 wide TP2×DP2/EP4 NCCL, M | 8 | 01:30 | 24 | 原 baseline 尚在排隊 |
| C9 expert-DP=2, M（conditional） | 4 | 01:15 | 10 | 32:31 |
| I04 two independent dense servers（conditional） | 3 | 01:15 | 7.5 | 取其 frozen a08 receipt |
| C6 TP2+SP×CP2（conditional） | 4 | 01:15 | 10 | 35:00 |
| C7 trainer PP2×CP2 + engine TP2×PP2（conditional） | 4 | 01:30 | 12 | 54:43 |
| T01 / T06 / I05 / C17 最小 axis reproducer（conditional，每個分開） | 2 | 01:15 | 5 / case | 取對應 frozen receipt，不互相替代 |
| C4 / C8 / C13 affected composite（conditional，每個分開） | 8 | 01:30 | 24 / case | baseline 仍待執行，完成後重新 sizing |
| R-GRAD native backward probe（僅 numerical backward 改動） | 2 起 | 01:00 | 4 起 | 新 probe，須先寫 oracle 與 exact topology；EP4 等缺陷可能需要 4 卡 |
| R-REF（conditional、新 case） | 1 起 | 01:30 | 3 起 | 尚未量測，先做 memory/config preflight |
| R-ACTION（conditional） | 1 | 01:15 | 2.5 | 不以 full-mode duration 當測量值 |
| B-A 或 S1，二擇一依 trigger | 4 | 01:30 / 01:45 | 12 / 14 | 41:43 / 73:12 |

新 transport 前七項最大合計 **71.5 SU**；若加 C9/I04/C6/C7 為 **111 SU**。這不是要把餘額用完，也不是目前 refactor approval。只搬 config/codec 不該付這套 transport matrix 的成本。

PSC 的 H100 是每 allocated GPU-hour 2 SU；1–4 卡可用 GPU-shared，5–8 卡按 full node 8 卡預留。設 `B` 為剛查到的 balance，`R` 為未完成/未入帳最大 reservations，`N` 為新 job maximum；提交條件為 **B − R − N ≥ 100**。例如本次查到 B=352、R=98，只代表當下最多另有 154 SU 空間，不是下一次提交仍可沿用的數字。[PSC guide](https://www.psc.edu/resources/bridges-2/user-guide/)

18:26 UTC 的更新：balance=342/505 SU；S1 的官方 `SuCharged=9.76` 已可取得，釋放它的 14-SU reservation，剩四個 pending jobs 的 maximum=84 SU。新的當下 headroom 為 342−84−100=158 SU，仍須每次提交重新查。

不要因為 job_info 尚未入帳就把成本當零。保留足夠 walltime；真失敗才停，不以很短 timeout 假裝省 SU。失敗後先 CPU reproducer/preflight，才批准同 case 的下一 attempt；不盲目 retry。

## 7. 所有新 full-mode H100 attempts 的 PASS 標準

全部都要满足：

1. **Identity**：兩個 exact Git SHA / tree、已知 clean source、frozen case/argv/prompts/seed、checkpoint tensor+tokenizer hashes、actual imported module paths。A-tiny 保留 generator revision/config/seed 和生成 tensor hash，不標成 released weights。
2. **Runtime**：H100 UUID、Slurm allocation、node、container/hash、Python、torch/CUDA/driver、vLLM、MCore/Bridge、Ray、kernel packages，及實際載入 NCCL ABI=23007。保留 `VLLM_USE_V2_MODEL_RUNNER=0`，不讓 framework/environment update 靜默改 producer。
3. **Lifecycle**：positive job `COMPLETED 0:0`；至少 2 次真正 optimizer calls、每次 finite nonzero grad norm、finite 且真正變動的 weights；每個 engine worker 都 acknowledge 初始及兩次更新（至少 3 versions）。S1 是 4 calls / 5 versions。
4. **Numerics**：所有選中的 response rows 為 contiguous finite fp32，raw bits 全等；0 mismatches、0 missing/duplicate logical keys、0 sampled-entry disagreement。TP slices 完整、CP token-owner union 完整、DP samples 分工正確。ULP 僅 diagnostic，不設 tolerance 把差異變 PASS。
5. **Real parallel work**：SP chunk 實际存在、PP layers 不重複不遺漏、EP owner 真收跨 rank routes、每個 DP replica 在各 weight version 真正服務 requests；不是只印 config。
6. **Negative control**：經真正 rollout → trainer prescore 路徑翻一個 non-sampled entry bit；指定 owner 拒絕，所有必要 ranks 結束，**optimizer calls=0**；不能 hang 後被 walltime 殺掉才算拒絕。新 sync adapter 另需 wrong UUID/destination/version 與 partial-receiver failure 的適用測試，不得吞掉失敗後切換版本。
7. **Independence**：`gate.json=PASS_LOCAL` 且 independent verifier 直接從保存的 arrays/identities 重算 PASS；完整 local/Ocean mirror SHA256 驗證。只看 log「PASS」不算。
8. **Publication**：failure/summary、exact reproduce command、source pair、env、cost reservations/posted distinction、scope limits 存檔；每個成功 case signed commit/push 並驗證 remote SHA。下一 case 不可先把失敗改名為成功。

**Gradient changes 的額外標準**：full-row forward PASS 不足。copy/partition/adjoint 用 integer-valued tensors 做 exact oracle；CP attention wrapper 沿用 `test_cp_gather_cpu.py:115` 的 CPU float64 serial reference（rtol=0、atol=1e-12，且重複執行相同 bits），並檢查 loss-scale、grad sum 次數、每個 owner 的梯度。若修改 H100 numerical backward kernel，另寫其 native-entrypoint failing probe 並預先記錄 justified dtype tolerance；沒有 oracle/tolerance 依據就標 `unverified`，不以「能 backward」代替正確性。這不宣稱不同 TP/CP degree 的全部 model gradients 都 bitwise 相同。

**R-REF 額外標準**：step 0 reference 與 policy 同 checkpoint；step 1 後 policy weights 改變、reference 不變，reference 真 forward 且 KL 有有限結果；full comparator 僅檢查 policy vs rollout，不能拿不同 reference weights 去要求相等。**R-ACTION** 不要求 full rows；它驗證既有 action/default 行為與 opt-in isolation，不替代 full qualification。

R-REF 從 frozen B-D manifest 衍生：同 D revision、相同 prompts/seed、TP=PP=CP=DP=EP=1、SP=false、2 iterations；覆寫 `trainer.algorithm.use_kl_loss=true`、`trainer.algorithm.use_kl_in_reward=false`、`trainer.algorithm.kl_loss_coef=0.001`，`trainer.ref.model.path` 指向同一 pinned checkpoint，reference placement 為 1 GPU、`colocate_all=true`。先為 ref/policy 各自加 weight identity 與 comparator-entry evidence，否則單靠 KL scalar 不能證明 reference 真的參與；若 memory preflight 不成立再回報，不靜默加卡。

## 8. 原始要求還缺什麼，不能混成 refactor regression

以下是 coverage 缺口，不是本次同意自動新增開發。先向使用者確認要收斂成「本 PR 已支援範圍」還是補齊原始 exact matrix；不要默默改定義。

- trainer SP-only、engine SP-only、engine independent EP-only：在本 stack 的 requested standalone 定義下無對應 rank axis；保持 `SPEC_BLOCKED`，不是 PASS。
- inference CP-only / TP+CP：PCP/DCP 被 source 拒絕；需新增設計/implementation/獨立 qualification，不可拿 trainer CP 或改名 I06 的 EP 結果代替。
- T02 的 TP1 / DP2 / EP2、T07 的 D/TP2+SP/serial engine、T10 的 SP=true exact target：現有 composites 提供相關路徑證據，但不是這些隔離 target 的測量。若要宣稱 exact matrix，要有對應新 attempt。
- T05、T08、T09、I05、I07 等要明確分開 checkpoint/fixture 與對側 topology；例如 C12 證明 M 的 trainer PP2，但對側是 TP2 engine，不是 serial；C6/C7 的 A-tiny 不能變成 released A。
- T11 等 C4 結果；T12 仍需 **TP2+SP×PP2×dense-DP2、EP2、expert-DP2** 的 exact case。即使 C13 EP4 PASS 也不補上此缺口。
- I04/I08 的 dense DP 若採 independent servers，要把 `num_engines=2, data_parallel_size=1` 寫進 claim；不要叫它 native vLLM DP。I09/I10 相關證據來自 I06/C16 等明確 resolved tuples，不能只對 case label。
- 已為節省 SU 取消的 C18/C19/C20 不自動恢復。尤其 real-MiMo PP 仍是未測，不因本次 refactor 計畫而擴大 claim。

## 9. 檔案與交接

- 計畫/可公開結果：本目錄；review findings 另見 `REVIEW_2026-09-19.md`。
- examples、完整 commands/env、mutation probes、raw results：`test_examples/parallelism/`（`.git/info/exclude`），新 case 使用 `attempts/<case>/<new-attempt>/`，舊 immutable evidence 不改。
- ledger/HANDOFF 一律標記 `planned / running / failed / historical-pass / current-qualified / blocked / unverified` 的實際意義；refactor checklist 不得靠記憶打勾。
- 外部 Codex CLI independent review 因 private-code disclosure 的 automatic approval rejection 尚未完成，須使用者對該目的地明確授權；不能把本次主 agent review 說成 independent review 或換工具繞過。

一手依據：上列 current checkout call sites；本目錄的 exact-case JSON receipts；[SkyRL PR #2223](https://github.com/NovaSky-AI/SkyRL/pull/2223)、[merged #2142](https://github.com/NovaSky-AI/SkyRL/pull/2142)；[PSC accounting](https://www.psc.edu/resources/bridges-2/user-guide/)。
