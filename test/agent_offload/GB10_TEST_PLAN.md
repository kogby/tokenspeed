# GB10 測試計畫：Qwen3.8-27B 把記憶體真的用滿，逼 cache offload 到 SSD

分支：`kogby/tokenspeed` 的 `agent-offload`。所有實驗都在 GB10 上跑。

這整段開發統稱 **tool_offload_verify**：引擎修正（第 3 節）、harness（第 6 節）、E0–E4，以及 E4 pilot 之後的 scheduler 修正（E4 的 pilot 結果）。它要驗證的是：記憶體真的不夠時，依 tool 等待決定誰先離開（`disk:tool`）是否比 LRU（`disk:lru`）和丟掉重算（`none:lru`）好。之後的工作是下一段，列在第 8 節最後的待辦和第 10 節。

## 1. 目標

在 GB10 上用 Qwen3.8-27B 建立一個 workload，讓多個長 context 的 coding agent 的 cache 總量**超過整台機器 128 GB 的實體記憶體**。不加任何人為的容量上限，記憶體是真的不夠，只能寫進 SSD 或丟掉重算。要回答四個問題：

| # | 問題 |
| --- | --- |
| Q1 | demote 有沒有作用？client 端（`tool`）和引擎端（`engine-tool`）都要看 |
| Q2 | 在真實大小（96K–128K context）下，從 SSD 讀回比重算快多少？ |
| Q3 | 記憶體不夠時，有 SSD 和沒有 SSD（丟掉重算）、各種 demote 策略、不搬（排隊等位置）比起來，throughput 和 latency 差多少？ |
| Q4 | 要不要做主動 offload？（第 9 節決策表） |

## 2. 模型：Qwen3.8-27B

| 項目 | 值 | 對實驗的影響 |
| --- | --- | --- |
| 架構 | 64 層：48 層 linear attention（Gated DeltaNet）+ 16 層 full attention。類別是 `Qwen3_5ForConditionalGeneration`，TokenSpeed 的 `qwen3_5.py` 直接支援 | 每個 request 的 cache 有兩種：KV 和 State |
| 權重 | BF16 約 54 GB（`--language-model-only` 不載 vision encoder，MTP 預設不載） | 吃掉四成記憶體，剩給 cache 的不多 |
| KV | 每個 token 65,536 B（16 層 × 4 KV heads × 256 × K、V 兩份 × 2 B）。128K context ≈ 8.6 GB | 只有 Qwen3-8B 的 45% |
| State | 每個 checkpoint 約 154 MB（48 層的 float32 狀態） | 大小固定，跟 context 長度無關 |
| context | 原生 262K | 不用 YaRN |

**接回 prefix 的規則**（`docs/design/scheduler.md` 1.2 節）：

- 要從位置 T 接著算，需要 [0, T) 的 KV，加上**剛好在 T** 的 State checkpoint。State 不見的話，從更早的 checkpoint 開始重算；一個都沒有就從頭算。
- scheduler 預設在 prompt 結尾和每個 request 結束時存 checkpoint。harness 的下一步是把上一步的 prompt 和回覆原封不動接上新 token，所以會從上一步結束的位置接回。
- **不要開 `--enable-state-checkpoint-in-forward`**。開了之後 request 結束時不存 State，每一步都要重算上一步的回覆。
- KV 和 State 一起搬。底下沒有任何 checkpoint 的 KV 接不回去，淘汰時不寫回（`cache_evictor.cpp:236-242`）。Disk 也存 State，讀回時一起讀（Disk → Host → Device）。

## 3. 先修引擎：demote 從丟棄改成 lazy offload

查 code 發現，upstream 的 session / cache group demote 把資料當成可以丟的，`ended=false` 也一樣：

1. demote 把 block 的 epoch 設成 0，跟「已經被取代的輸入」同一個值。新 request 進場、把這些 block 擠出 Device 時，**不寫回 Host**，直接丟掉（`cache_evictor.cpp:214-228`）。`test_checkpoint_demotion.cpp:641` 的測試就是斷言這件事。
2. Host 往 Disk 的 cleaner **跳過**被 demote 的 session 的資料（`disk_manager.cpp:70-72`）。

結果是 `disk:tool` 和 `disk:engine-tool` 會把閒置 agent 的 cache 丟掉、之後重算，跟「先把閒置 agent 送進 SSD」相反。這跟模型無關，Qwen3-8B 也一樣。`cache-concepts.md` 裡我之前寫的「demote 之後照常 write-back」是錯的。

**修法（C++ scheduler，在 fork 內）**：把 demote 分成兩種意思。

| | `ended=false`（閒置，之後會回來） | `ended=true`（結束，不會回來） |
| --- | --- | --- |
| 現在 | 丟棄 | 丟棄 |
| 修正後 | **優先下放**：最先被擠出 Device，但照常寫回 Host；Host 的 cleaner 照常寫進 Disk，而且因為排在最前面，最先寫 | 維持丟棄 |

改了什麼：

- 每個 cache entry 多一個標記 `session_demoted`。因為 owner 被 demote 而停在 epoch 0 的 entry 會帶這個標記；owner 回來以後再被用到就清掉。「閒置 session 的 block」和「已經被取代的輸入」的 epoch 都是 0，要靠這個標記分開，後者照舊丟掉。
- `CacheStore::IsSupersededEntry`：epoch 0、而且不是閒置 session 的 entry，才算可以丟的。
- `cache_evictor.cpp`：閒置 session 的 block 被擠出 Device 時，照常寫回 Host。
- `disk_manager.cpp`：`MetadataIsCleanable` 只排除已結束的 session；5 處排除 epoch 0 State 的判斷改用 `IsSupersededEntry`，閒置 session 的 State 也會被寫進 Disk。
- `SessionRegistry` 不用改：tag 本來就記著 `ended`。
- 測試：改寫 `test_checkpoint_demotion.cpp` 原本斷言「丟棄」的那個測試（閒置寫回、結束丟棄）；新增閒置 session 的 superseded 輸入仍然丟棄（`test_cache_coordinator.cpp`）、閒置 session 的 checkpoint 會被 clean 進 Disk 而結束的不會（`test_disk_tier.cpp`）。
- 文件：`cache-concepts.md`（改掉寫錯的那句）、harness 的 `README.md`。
- 範圍：只改 LRU。`--prefix-cache-evict-policy gds` 有自己的規則，仍然丟棄，所以實驗一律用預設的 `lru`。
- Rust engine 透過 symlink 編的是 repo 裡的 scheduler，所以從這個 branch build engine 就會帶到修正，不需要另外裝 scheduler wheel。
- 驗證：fork 的 `scheduler-cpp-test.yml`（gcc、ASan/UBSan、TSan）。

這仍然是被動下放：資料要等記憶體不夠時才搬。主動 offload（閒置時就先寫進 SSD）照原定計畫，GB10 量完再決定（第 9 節）。

## 4. 記憶體預算

| 項目 | 估計 | 說明 |
| --- | ---: | --- |
| OS、docker、k0s、cloudflared | 8 GB | E0 實測 |
| Qwen3.8-27B BF16 weights | 約 54 GB | 不含 vision、MTP |
| activations、CUDA graphs、workspace | 6 GB | E0 實測 |
| Host L2（從 Disk 讀回時的暫存區） | 12 GB | 要放得下一個讀回中的 context（128K ≈ 8.6 GB 加上 State），E3 驗證 |
| 安全餘量（watchdog 的下限） | 8 GB | unified memory 用光整台機器會卡死 |
| **Device arena（KV 和 State 共用）** | **約 35 GB ≈ 530K tokens** | E0 校準後固定成 `--kv-tokens`（E0 定 580K，pilot 撞到記憶體下限後改成 530K） |

Device 上沒有分開的 State pool，KV 和 State 共用同一塊空間。每個正在跑的 request 在每個 State group（共 2 個）各佔幾個 State block，4 個 seat 合計約 1–2 GB。

## 5. Workload：cache 總量超過整台機器

- **引擎參數**：`--language-model-only --attention-backend triton --max-model-len 131072 --max-num-seqs <seats>`，KV 用 BF16，不開 speculative decoding，關掉 prefill CUDA graph（`--disable-prefill-graph`，見 E0 結果）。kernel 都用預設，不需要 override。
- **每個 agent 的起點**：先帶 96K tokens 的初始 context，模擬已經讀進大量程式碼的 coding agent。之後照 TraceLab 的步驟累加：每步新 input 最多 2048、output 最多 256，tool 和等人上限都是 120 s。context 上限 128K，超過就 compaction。
- **agent 數 N = 2、4、8、12、16**，**seats = min(4, N)**：同時最多 4 個 agent 在做 model step。4 × 128K = 524K tokens，Device arena 放得下，正在跑的 request 不會被 abort。

我在 Mac 上用 harness 的 request builder 算出各 agent 的 KV 峰值總和（seed 0，每個 agent 1 個 request）。State 另外每個 agent 約 0.15–0.3 GB。

| agents | KV 峰值總和 | 相對 Device + Host（≈ 52 GB） | 加上權重，相對實體記憶體 128 GB |
| ---: | ---: | ---: | --- |
| 2 | 13.9 GB | 0.27 倍 | 放得下：基準點 |
| 4 | 28.0 GB | 0.54 倍 | 放得下：對照組，offload 不應該有影響 |
| 8 | 54.4 GB | 1.05 倍 | 剛好開始溢出到 SSD |
| 12 | 82.2 GB | 1.6 倍 | 加上權重 136 GB，超過實體記憶體 |
| 16 | 110.6 GB | 2.1 倍 | 加上權重 165 GB，必須靠 SSD |

峰值總和是上限，因為各 agent 的 context 不會同時到頂。實際有沒有溢出到 SSD，以實驗中的 Disk 寫入量為準。

**Q2 的預期**：27B 重算很貴、KV 又小，所以 SSD 讀回的優勢比 Qwen3-8B 大很多。128K context 從 SSD 讀回是 8.6 GB，約幾秒；重算 128K tokens 估計要 1–2 分鐘，E0 實測。

## 6. 實驗前要先改的 harness

這些是程式碼，在 Mac 上寫，用 fork 的 Linux CI 驗證：

1. `run_offload` 改用 `--kv-tokens`（`kv_move` 本來就是）：pool 大小直接給 E0 校準出來的值，取代原本的 `--kv-agents` × context。另外檢查 seats × context 是否放得進 pool。
2. `--initial-context`：每個 agent 的初始 context 長度。
3. 新增 `configs/gb10_qwen38_27b.json`：第 5 節的引擎參數，加上 E0 決定的 kernel override。
4. 記憶體時間線（`monitor.py`）：每秒記錄 `MemAvailable`、引擎的 load、Device KV 頁的占用比例（含可回收的 prefix）、Disk 讀寫量，寫到每個 run 目錄的 `memory.csv`。這份資料用來證明「記憶體真的滿了」。
5. watchdog：`MemAvailable` 低於 8 GB 就停掉該次 run，標記為失敗。
6. GB10 用的 build 檔 `test/agent_offload/Dockerfile.gb10`：照先前在 GB10 上建 image 時找出的需求（sm_121a、`TRITON_PTXAS_PATH`、和 flashinfer 版本對上的 runner image），加上用 `test/ci_system/install_tokenspeed_engine.sh` 編 Rust engine 的步驟，以及 harness 自己要的套件。
7. 一個 run 一個 process：`run_offload` 目前每個 tier 只起一次引擎，run 之間只 flush cache。改成 `run_offload` 一次只跑一個設定、一個 N，由 sweep driver 為每個 run 開一個新的 container。
8. `--tool-costs <json>`：讀入事先量好的 tool 成本。現在每次啟動都會重量一次，每次量到的值不同，tool 的工作量就跟著變，3 次重複就不是同一個 workload。
9. `reset_env.py`：E4 每個 run 之前的環境重置和基準檢查（第 7 節 E4）。清 page cache 和 TRIM 要 root；sweep 要無人值守跑好幾天，不能中途等 sudo 密碼，所以整個 sweep 用 sudo 跑，直接呼叫重置。
10. `sweep.py`：產生 90 個 run 的清單，每輪打亂順序，每個 run 前重置環境並開一個新的 container，跳過已經有結果的 run（中斷後可以接著跑），每輪最後把失敗的 run 重跑一次。JIT 編譯快取掛在 host 的目錄上，跨 run 保留。
11. `aggregate.py`：把所有 run 的 `summary.csv` 整理成第 7 節 E4 的表。
12. summary 加上 `prefix_unresumable_kv_tokens`：KV 還在、但沒有 State 所以接不回去的 token 數。重算量變大時，用它分辨是不是 State 掉了。
13. 擠出時的寫回等待 `evict_writeback_wait_s`：lazy offload 的搬運，發生在別的 request 進場、需要空間的那一步。被擠出的 block 要先複製到 Host，而這些頁已經分給新 request，所以那一步的清頁面和 forward 要排在複製後面（`python/tokenspeed/runtime/cache/l2/executor.py` 的 `submit_write_backs`）。**已實作（引擎端）**：開 `--enable-metrics` 時，L2 executor 用一條只負責等待和打時間戳的探針 stream 量每次 fence。gate 是「前一個 forward 結束」和「清頁面那條 stream 就緒」兩者較晚的時間點，done 是複製完成。兩者之差就是 fence 真正多擋的時間：含排在前面的其他複製，不含本來就要等的 forward。這個量完全在 GPU 上計時，不同步、不改變任何順序（`cache/transfer/fence_wait.py`）。每次 forward commit 回報累計值，引擎匯出成 `tokenspeed:cache_write_back_fence_seconds_total`，harness 取 run 前後的差。retraction image 的 L2 複製也會算進去，所以 summary 一併記 `preemptions`，應該是 0。每一步寫回的 block 數在引擎 log 的 `[L2] writeback started` 行。第 9 節決定要不要做 eager offload 時看這個數字。
14. client 送出的 demote 和下一個 request 的順序（`tool`、`oracle` 模式）：`residency.acquire` 送出 agent 的下一個 request 之前，先等這個 agent 已送出、還沒回覆的 demote 完成。原因：demote 是獨立的控制訊息，tool 很快結束時，它可能比下一個 request 晚被引擎處理。C++ 收到 demote 時，不管 agent 有沒有 request 在跑都會設上標記（`session_registry.cpp` 的 `SessionRegistry::demote`），要到再下一個 request 排進來才清掉；這段期間 agent 剛跑完的 context 會被當成閒置。收到回覆代表引擎已經套用 demote，之後的 request 一定會清掉標記。記錄因此等待的次數和秒數（`demote_order_wait_s`），看這個 race 在 GB10 上多常發生。只改 harness，並在 `test_agent_offload.py` 用回覆較慢的假引擎補測試。`engine-tool` 不受影響：計時和新 request 都在引擎同一個 event loop 裡處理。

## 7. 實驗（全部在 GB10）

### E1：SSD 基準（服務照跑也可以做）

```bash
df -hT; lsblk -o NAME,SIZE,MODEL,MOUNTPOINT      # NVMe 上的 ext4/XFS 目錄，空間 > 300 GB
dd if=/dev/zero of=<NVME>/ts-disk/w bs=16M count=1024 oflag=direct    # 16 GB 循序寫入
cargo run --release -p tokenspeed-disk --example disk_bench -- <NVME>/ts-disk/b 32 1024 32 uring 30   # O_DIRECT 隨機讀
```

產出：寫入和讀取的 GB/s。用這個數字估「128K context（8.6 GB）從 SSD 讀回要幾秒」，再和 E3 實測比對。

**E1 結果**：PCIe Gen5 x4 的 NVMe，ext4，空間 2.8 TB。

| 量法 | 結果 |
| --- | --- |
| dd，16 GiB，O_DIRECT | 循序寫 7.7 GB/s，循序讀 13.3 GB/s |
| `disk_bench` 填檔（1 MiB，32 個同時進行） | 循序寫 11.7 GB/s |
| `disk_bench` 隨機讀（1 MiB，32 個同時進行，io_uring，30 s） | 10.5 GB/s，p50 3.2 ms，p99 4.4 ms |

一個 128K context（8.6 GB 加上 State）從 SSD 讀回約 0.8 s，重算要 224.5 s。寫入只量到 32 GiB，更久的持續寫入可能比較慢。`--disk-write-mbps` 用 7000，低於單一串流的循序寫入。

### E0：建置、kernel 檢查與記憶體校準（停服務後的第一步）

1. 你停掉機器上常駐的推論服務（`docker stop <容器>`）。確認沒有其他 GPU 工作在跑，`free -g` 有 115 GB 以上可用。
2. 在 GB10 上 build image（約 1 小時），下載 `Qwen/Qwen3.8-27B`（56 GB）。
3. **kernel 檢查**。sm_121 上目前只確認 Triton attention 能跑，有幾個 kernel 預設會選沒在 sm_121 驗證過的實作：

   | kernel | 預設 | 失敗時的備案 |
   | --- | --- | --- |
   | full attention（head_dim 256） | `--attention-backend triton` | 沒有備案，跑不動就要先修 kernel。head_dim 256 的 tile 可能超過每個 block 的 shared memory（推測，未驗證） |
   | GDN decode | FlashInfer（float32 State） | `TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_GDN_DECODE_STEP=triton` |
   | causal conv1d prefill | CuTe DSL | `TOKENSPEED_KERNEL_OVERRIDE_CONV_CAUSAL_CONV1D_PREFILL=triton`、`TOKENSPEED_KERNEL_OVERRIDE_CONV_CAUSAL_CONV1D_PREFILL_QKV=triton` |
   | GDN prefill、gated RMSNorm、mRoPE | Triton | 不用改 |

   用 `TOKENSPEED_KERNEL_VERBOSE=1` 起引擎，跑一個短 request，從 log 確認每個 kernel 選到哪個實作。哪個失敗就改用備案。最後選定的寫進 config，之後所有實驗都固定不變。
4. 用長 context 設定起引擎，先不給 `--max-total-tokens`，讓引擎自己依記憶體算 pool。記錄 `kv_cache_size_tokens`、起機後的 `MemAvailable`、Host L2 實際占用。
5. 送一個 128K tokens 的 request，做完 prefill 再 decode 16 個 token。量 prefill 時間（也就是一次重算的代價）和 prefill 速度（tok/s），用來更新 E4 的時間估計。
6. 依第 4 節的預算定出 `--kv-tokens`，之後所有實驗都固定用這個值。
7. 記錄 E4 重置要用的基準：vLLM 停掉、什麼都沒跑時的 `MemAvailable` 和 GPU 閒置溫度（`sudo python3 -m test.agent_offload.reset_env baseline --output /work/results/baseline.json`）。同時在 NVMe 上建好 disk root，放一個標記檔 `.agent-offload-disk-root`，重置只會清這個目錄底下的 `ts-disk`。
8. 量一次 tool 成本，存成 `/work/results/tool_costs.json`（`python -m test.agent_offload.tools --toolbox-dir /tmp/agent-tools --repeats 3 --output /work/results/tool_costs.json`）。E4 的 90 個 run 都用這一份。

**Gate G0：** 128K 的 request 跑得完，而且 `MemAvailable` 還在 8 GB 以上。失敗的話，退到初始 64K、上限 96K。這樣壓力會變小：N=12 只超出 1.1 倍，N=16 超出 1.5 倍。

**E0 結果**

- kernel：head_dim 256 的 Triton prefill tile 需要 114,688 B shared memory，超過 sm_121 每個 block 可用的 101,376 B，引擎 warmup 就失敗。已修：tile 改依每個 block 可用的 shared memory（含 opt-in）來選。其他 kernel 用預設都能跑，config 的 `env` 維持空的。
- 讓引擎自己算 pool：arena 830,720 個 slot，但 pool 定好之後才擷取 prefill CUDA graph，`MemAvailable` 掉到 2.7 GiB。prefill graph 約占 5 GiB，128K prefill 卻沒有變快（225 s 和 224.5 s），所以 config 關掉 prefill graph，起機也從約 12 分鐘縮到約 5.5 分鐘。
- 固定 `--kv-tokens 580000`（pool 579,840 tokens），disk tier、Host L2 12 GB：起機後 `MemAvailable` 11.5 GiB，128K request 期間最低 9.2 GiB，G0 通過。這還沒算 tool：每個同時在跑的 pandas tool 最多約 0.8 GiB，N 大時要看 pilot 的記憶體時間線。pool 每 10K tokens 約 0.61 GiB。
- 引擎最多收 131,071 tokens 的 prompt，所以 128K 測試送 131,056 tokens 再 decode 16 個。128K prefill 224.5 s（約 583 tok/s，也就是一次重算的代價）；decode 短 context 4.46 tok/s，128K 時 3.79 tok/s。

### E2：正確性 gates（引擎修正之後）

1. client 端 `demote` 一個閒置的 group，回傳 > 0。
2. 用 `TS_HOST_LOG=info,ts_control=debug` 起引擎，送一個 `cache_demote_after_s=0` 的 request。log 要出現 `deferred cache demotion`，而且 `demoted > 0`。再送一個 `cache_demote_after_s=5` 的 request，3 秒內送同 group 的下一個 request，這次不應該 demote。
3. **demote 之後資料要下放，不能丟**：agent A 跑一步之後 demote（`ended=false`），用 filler 把 Device 和 Host 擠滿，再讓 A 送下一步。A 的 cached tokens 要約等於上一步的 context，而且 Disk 讀取 > 0。同樣的流程改用 `ended=true`，cached tokens 應該接近 0。
4. **hybrid 的接回點**：同一個 agent 連續兩步，第二步的 cached tokens 要等於第一步的 prompt 加上回覆，代表 State checkpoint 存在 request 結束的位置。
5. τ=0 時如果 demoted 是 0，代表 request 結束後 scheduler 還沒放掉 block，demote 就先到了。修正後這些 block 不會丟（保留原本的 epoch，照常寫回），但也不會被優先擠出，`tool` 和 `lru` 的差別會消失。要先查清楚再往下做。

**E2 結果**：用小設定跑，pool 65,536 tokens、Host L2 4 GB、`--max-model-len 32768`、agent context 16K。這些 gate 驗的是排程和下放的行為，跟 pool 大小無關，塞滿 Device 和 Host 也快很多。

1. 通過：client 的 demote 回傳 140。
2. 通過：τ=0 的 request 結束後，log 出現 `deferred cache demotion`；τ=5 的 group 在 1 s 後送出下一個 request，沒有被 demote。
3. 引擎預設值下失敗，調整後通過。Device 這段一開始就是對的：`ended=false` 時，閒置 agent 的 133 個 block 最先被擠出，而且寫回 Host；`ended=true` 時直接丟掉。但 Disk 從來沒有讀回過，不管有沒有 demote 都一樣，下一步只能整段重算。
   - 原因：Disk 讀回時，一次最多只能佔用 Host L2 的 `host_blocks_fraction`（預設 0.25）。hybrid 模型只能從 State checkpoint 接回，讀取必須一次帶回 checkpoint 以下的所有 KV page，所以 context 超過這個比例就完全讀不回來。4 GB 的 25% 約 16,384 tokens，而 agent 的 context 是 16,400 tokens。E4 的 Host L2 是 12 GB，25% 約 45K tokens，96K 到 128K 的 context 都會讀不回來。
   - 調成 0.9 之後：`ended=false` 時下一步 cached 16,399，Disk 讀取 1.24 GB（KV 1.07 GB 加上 State），TTFT 0.92 s（重算 13.98 s）；`ended=true` 時 cached 0、沒有讀取。只擠出 Device 時，從 Host 接回不論有沒有 demote 都是 cached 16,399、TTFT 0.82 s。
   - harness 因此新增 `--disk-host-blocks-fraction`，disk tier 必填。12 GB 的 Host L2 要放得下 128K context 的 KV 和 State，至少要 0.73，E3、E4 用 0.9（E4 後來改成 11 GB，至少要 0.75）。
4. 通過：第二步 cached 16,399，等於第一步的 prompt 加上回覆再減 1，因為回覆的最後一個 token 還沒經過 forward。
5. 通過。τ=0 的 deferred demotion 在 log 裡只回報 `demoted=2`：計時器在引擎放掉 request 時啟動，下一輪就觸發，那時大部分 block 還沒被釋放，所以當下只改到 2 個。但其餘 block 在 owner 還處於 demote 狀態時才被碰到，一樣會被放到最前面擠出（`prefix_index.h` 的 `session_demoted`）。驗證方式：先跑 B（較舊、不 demote），再跑 A（τ=0），然後一次塞 2,048 tokens 的 filler，Host 一收到資料就停。結果 B 還在 Device（Host 命中 0），A 從 Host 讀回；不 demote 的對照組則照 LRU 先擠出 B。所以 `engine-tool` 的 τ=0 對整段 context 都有效，`demoted` 只能當下限看。

### E3：真實大小的搬移 vs 重算（`kv_move`）

```bash
python -m test.agent_offload.kv_move --model Qwen/Qwen3.8-27B \
  --engine-config test/agent_offload/configs/gb10_qwen38_27b.json \
  --tier disk --host-l2-gb 12 --disk-dir /ts-disk --disk-gb 256 --disk-io io_uring \
  --disk-write-mbps 7000 --disk-host-blocks-fraction 0.9 \
  --disk-write-host-blocks-fraction 0.5 --disk-ready-timeout-ms 5000 \
  --metrics-port 18090 --kv-tokens 580000 \
  --host-filler-tokens 220000 \
  --contexts 32768 98304 131040 --repeats 2 \
  --output-dir /work/results/kv-move
```

`--host-filler-tokens` 要大於 Host L2 換算的 token 數：12 GiB ÷ 65,536 B = 196,608。`--disk-write-host-blocks-fraction` 和 `--disk-ready-timeout-ms` 是 pilot 之後才加的必填參數，這裡填的是 E3 實際跑的引擎預設值。E3 一次只搬一個 context，這兩個值不影響結果。最長的 context 用 131,040 而不是 131,072，因為 restore 和 hot 會再加 16 個 token 和 1 個輸出 token，總長要放得進 `--max-model-len 131072`。

每次 repeat 都要把整個 Device arena 和 Host L2 塞滿，讓這個 context 真的被擠到 SSD，然後量三件事：

- cold：重算的 TTFT
- restore：從 SSD 讀回的 TTFT，以及 Disk 讀取量
- hot：還在 Device 上時的 TTFT

原本還要用 `--host-l2-gb 4` 跑一次 131,072 的 context，看 Host L2 放不下整個 context 時讀回會不會不完整。E2 已經回答了：hybrid 模型的讀回只能整段一次完成，放不下就完全不讀（見 E2 結果的 gate 3），所以拿掉這組。

**Gate G2：** `restore_cached_tokens` ≈ context，`restore_disk_read_bytes` ≈ context × 65,536 B 再加上約 154 MB 的 State。iostat 看到的裝置讀取量要和 metrics 一致，證明讀的是 SSD，不是 page cache。

**E3 結果**：Gate G2 通過。兩次 repeat 的 restore 和 hot 差不到 1%，表中列第二次；cold 的第一筆（32K 第一次）是 71.5 s，含引擎啟動後第一個長 prompt 的一次性開銷，所以 32K 列第二次的 29.9 s。

| context | cold（重算） | restore（從 SSD 讀回） | hot（在 Device 上） | cold ÷ restore | Disk 讀取 |
| --- | --- | --- | --- | --- | --- |
| 32,768 | 29.9 s | 0.95 s | 0.69 s | 31× | 2,301,427,712 B |
| 98,304 | 127.3 s | 1.56 s | 0.81 s | 81× | 6,596,395,008 B |
| 131,040 | 195.3 s | 1.65 s | 0.87 s | 118× | 8,743,878,656 B |

- 每次讀回 `restore_cached_tokens` 都等於 context。讀取量是 context × 65,536 B 再加上 153,944,064 B 的 State；131,040 讀的是 131,072 tokens 的 KV，最後一頁整頁讀回。
- 腳本每秒記錄一次磁碟本身的讀取計數：模型載入完之後，整個實驗只有六次大量讀取，每次的量都和當次的 `restore_disk_read_bytes` 一樣。所以讀的是 SSD，不是 page cache。
- 讀回本身（restore 減 hot）是 0.26 s、0.75 s、0.78 s，換算約 8.8 到 11 GB/s，跟 E1 的 1 MiB 隨機讀 10.5 GB/s 一致。
- 把 context 擠到 SSD 每次要 1,090 s，灌約 138 萬 tokens 的 filler，SSD 寫入 80 到 83 GB。
- E0 量到 128K 重算是 225 s，那是引擎啟動後第一個長 prompt，很可能也含同樣的一次性開銷（32K 第一次多了 41.6 s）；暖機後是 195 s。
- **重算會讓其他 agent 的 decode 整段停住**：旁邊那個 request 平常每 228 ms 吐一個 token，cold 時最長停頓 29.8 s、127.2 s、195.1 s，等於整個 prefill 的時間；restore 時只停 0.59 s、0.73 s、0.82 s。引擎預設 `--prefill-decode-interval 0`、沒開 `--enable-mixed-batch`，prefill 會一輪接一輪跑完，有 prefill 的回合不排 decode（`docs/design/scheduler.md` 3.3 節）。E4 裡每次重算 96K 到 128K 都會讓所有 agent 停 2 到 3 分鐘，pilot 之前要決定是否所有組都開啟交錯（見第 11 節）。
- 第一次 repeat 的 `neighbour_base_gap_ms` 是空的：旁邊那個 request 在量測開始前的 1 秒內還沒吐出兩個 token。其餘 repeat 都有值。

### E4：主實驗（多 agent，記憶體真的不夠）

共同參數：`--initial-context 98304 --context 131072 --max-out 256 --kv-tokens 530000 --host-l2-gb 11 --disk-gb 256 --disk-write-mbps 7000 --disk-host-blocks-fraction 0.9 --disk-write-host-blocks-fraction 1.0 --disk-ready-timeout-ms 300000 --requests-per-agent 2 --seed 0 --tool-costs /work/results/tool_costs.json`，seats = min(4, N)。`--kv-tokens`、`--host-l2-gb` 和後兩個 Disk 參數是 pilot 之後改的，原因見下面的 pilot 結果。

**每個 agent 2 個 request**，和原本 study 的 scaling 實驗一樣，兩個 request 之間是人在看結果、回覆的空檔（上限 120 s）。tool-aware 要分辨的是「會閒很久」和「馬上回來」：在 seed 0 的 16 個 agent 裡，30 s 以上的等待有 13 次是 tool（多半是跑測試、build 的 shell），11 次是 request 之間的空檔，兩種一樣重要。只跑 1 個 request 時，16 個 agent 的等待總共只有 584 s，`tool` 只會 demote 11 次，各策略幾乎沒有差別可看。

只跑 N=4、8、12 時，sweep 抽 12 個 agent（`--sampled-agents` 是 N 的最大值）。抽樣的前 12 個和抽 16 個時相同，requests 也逐一相同，所以之後補跑 N=16 的結果可以和這些合併。

**tool_offload_verify 跑的範圍（E4 縮小版）**：`none:lru`（不 offload，被擠掉就重算）、`disk:lru`、`disk:tool` 三組 × N=4、8、12，最多 3 輪，N=12 的 `disk:lru` 先單獨跑當 pilot，也算第 1 輪的結果。第 1 輪實測 makespan 加總約 18 小時（不含每個 run 的起機和重置），結果見下面。`none:lru` 每次撲空都要重算約 108K tokens（約 140 s，期間其他 agent 的 decode 全停），它的時間取決於撲空比例。同一個 request 順序下，cache 的命中幾乎是固定的（下面兩次 pilot 的命中完全相同），所以第 2、3 輪主要只量到時間上的雜訊。

**pilot 結果（`disk:lru`、N=12）**

- 第一次用 `--kv-tokens 580000`、Host L2 12 GB：第一個 98K prefill 時 `MemAvailable` 就掉到 7.87 GiB，watchdog 觸發，那時 tool 都還沒開始跑。改成 `--kv-tokens 530000`（仍大於 4 × 131,072 = 524,288，seats 不變）和 Host L2 11 GB（0.9 × 11 GB 仍放得下 128K context 和 State）之後，`MemAvailable` 起始 15.1 GiB，整個 run 最低 11.3 GiB。
- 第二次跑完，沒有 abort，但 makespan 9,864 s，是估計的兩倍。106 個 model step 有 48 個整段重算（新算超過 5 萬 tokens），照理只有每個 agent 的第一步要重算（12 個）。Disk 只寫了 109 GB（約 16 個 context），讀了 307 GB。
- 當時以為原因是兩個 Disk 參數。一是 Host L2 的乾淨保留量：cleaning 只在 Host L2「空的加上已經在 Disk 上的」容量低於水位時才寫 SSD，水位是 `host_blocks_fraction` × `write_host_blocks_fraction`（預設 0.5）× Host 的 block 數，約 64 個 LCM block（每個 1,280 tokens），小於一個 100K context 的 79 個。二是讀完的資料等不到 request：有 6 次 Disk 讀取完成後過期（`disk_read_expirations_total{phase="ready"}`），因為 request 排在別人的整段重算後面，超過 `ready_timeout_ms` 預設的 5 s。harness 因此新增 `--disk-write-host-blocks-fraction` 和 `--disk-ready-timeout-ms`（disk tier 必填），E4 用 1.0 和 300000 ms。
- 改完重跑 pilot：makespan 9,111 s，讀取過期 6 → 0，但 48 個整段重算的步驟和改之前完全相同，哪幾步、cached tokens 都一樣。所以這兩個參數不是原因。兩個值仍留在 E4 的設定裡，所有 disk run 都一樣。
- 真正的原因，是在 Mac 上用真的 C++ scheduler 重播 pilot 的 106 步找到的（GPU 用假的，重播出同樣的 48 步）。Device 擠出的 context 要整段放進 Host L2，放不下就整段丟掉；一個 context 約 79 個 block，Host L2 只有 142 個。丟掉的 block 有 3/4 發生在同一個 plan 也要從 Disk 讀回另一個 context 的時候：讀回的資料在搬上 GPU 之前佔著 Host L2，擠出的 context 放不下，整段丟掉，它的下一步就要重算。另外，擠出時連 Disk 已經有的 block 也會再抄一份到 Host（重播中寫回的 27,329 個 block 有 11,148 個是這種重複），讓 Host L2 更擠。重播中把 Host L2 加到 280 個 block，重算就只剩每個 agent 的第一步，但 GB10 的記憶體給不起。
- 修正：Device 擠出時，Disk 有、Host 沒有的 block 不再抄到 Host（scheduler 的 commit「fix(scheduler): leave a Disk-held block on the Disk at Device eviction」）。重播中整段重算從 48 步降到 39 步。剩下的是「讀回」和「擠出」搶 Host L2，要讓擠出的 context 先寫進 Disk 再讀回，留到下一段。第 1 輪用的是修正之前的 image；修正之後重跑的結果在第 1 輪結果的下面。
- 只需新算幾百 tokens 的步驟，排在別人的整段重算後面時，TTFT 也會到 160–190 s。這是 E3 看到的 decode 停頓在多 agent 時的樣子，所有組都一樣。
- 第一次跑完的 pilot（改參數之前）和被中斷的 `disk:tool` N=4 不算進結果；改參數之後重跑的 pilot 算第 1 輪的 `disk:lru` N=12。`none:lru` 不用 Host L2 和 Disk，這兩個參數對它沒有影響，所以改參數之前先用舊的 image 跑了 `none:lru` 第 1 輪（N=4、8、12）。因此第 1 輪的順序沒有完全打亂：`none:lru` 在前，disk 兩組在後。
- 第 9 節決策表第二列（有寫入 SSD，但重算量接近 `none:lru`）不成立：disk 兩組的重算量（`prefill_tokens`）是 `none:lru` 的 35–50%（第 1 輪結果）。剩下的重算來自上面 Host L2 的爭搶，不是 cleaning 跟不上。

**第 1 輪結果**（修正之前的 image，每格 1 次）

| N | 設定 | makespan | req/min | 輸出 tok/s | TTFT p50 | 整段重算的步驟 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | `none:lru` | 0.50 h | 0.266 | 4.38 | 5 s | 4 / 37 |
| 4 | `disk:lru` | 0.51 h | 0.264 | 4.34 | 5 s | 4 / 37 |
| 4 | `disk:tool` | 0.50 h | 0.265 | 4.37 | 5 s | 4 / 37 |
| 8 | `none:lru` | 3.71 h | 0.072 | 1.34 | 161 s | 74 / 83 |
| 8 | `disk:lru` | 1.79 h | 0.149 | 2.77 | 12 s | 29 / 83 |
| 8 | `disk:tool` | 1.65 h | 0.161 | 3.00 | 16 s | 25 / 83 |
| 12 | `none:lru` | 4.74 h | 0.084 | 1.33 | 152 s | 96 / 106 |
| 12 | `disk:lru` | 2.53 h | 0.158 | 2.50 | 128 s | 48 / 106 |
| 12 | `disk:tool` | 2.20 h | 0.182 | 2.88 | 12 s | 36 / 106 |

「整段重算」是 cached tokens 不到 prompt 的一半；每個 agent 的第一步一定是。N=4 時 4 個 agent 坐滿 4 個 seat，沒有 Disk 讀寫，三組一樣。N=8、12 時兩個 disk 組的 throughput 都是 `none:lru` 的兩倍左右；`disk:tool` 又比 `disk:lru` 好，N=8 的 makespan 少 8%，N=12 少 13%（req/min 多 15%）。

**修正之後重跑**（scheduler 修正之後的 image，每格 1 次；左邊是第 1 輪，右邊是重跑）

只重跑 N=8、12 的兩個 disk 組：`none:lru` 沒有 Host L2 和 Disk，N=4 沒有 Disk 讀寫，修正都影響不到。

| N | 設定 | makespan | req/min | 輸出 tok/s | TTFT p50 | 整段重算的步驟 | SSD 搬移的 block（寫 + 讀） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | `disk:lru` | 1.79 → 1.81 h | 0.149 → 0.147 | 2.77 → 2.74 | 12 → 9 s | 29 → 30 / 83 | 28,356 → 34,154 |
| 8 | `disk:tool` | 1.65 → 1.62 h | 0.161 → 0.164 | 3.00 → 3.06 | 16 → 7 s | 25 → 26 / 83 | 37,141 → 39,409 |
| 12 | `disk:lru` | 2.53 → 2.40 h | 0.158 → 0.167 | 2.50 → 2.63 | 128 → 7 s | 48 → 42 / 106 | 48,416 → 55,731 |
| 12 | `disk:tool` | 2.20 → 1.82 h | 0.182 → 0.220 | 2.88 → 3.47 | 12 → 6 s | 36 → 32 / 106 | 57,939 → 63,164 |

- N=12 變好：`disk:tool` 的 req/min 多 21%，整段重算少 4 步，重算的 tokens（`prefill_tokens`）少 14%。`disk:tool` 比 `disk:lru` 的 req/min 多 32%（第 1 輪是 15%），是 `none:lru` 的 2.6 倍。
- N=8 沒有差別：整段重算差 1 步，throughput 差 1–2%，每格只跑 1 次，在雜訊範圍內。重播只做過 N=12 的 pilot，N=8 剩下的整段重算是什麼造成的還沒查。
- SSD 搬移的 block（`tokenspeed:disk_blocks_total` 的寫加讀）多了 6–20%：Disk 已經有的 block 不再抄回 Host，要用時從 Disk 讀，而從 Disk 讀回比重算便宜。

**矩陣：6 種設定 × 5 種 N × 3 次 = 90 個 run。**

| 組別 | 設定 | N | 要看什麼 |
| --- | --- | --- | --- |
| A：擴展曲線 | `none:lru`、`disk:lru`、`none:resident` | 2、4、8、12、16 | 記憶體不夠之後，有 SSD、沒 SSD、不搬三條線怎麼分開 |
| B：策略比較 | `disk:tool`、`disk:engine-tool` | 2、4、8、12、16 | demote 有沒有幫助；計時放引擎或 client 有沒有差別。N=2、4 是對照，應該和 `disk:lru` 一樣 |
| C：上限參考 | `disk:oracle` | 2、4、8、12、16 | 預先知道等待時間時，最多能好到哪裡 |

預期：N=2、4 時六條線重疊；N=8 開始分開；N=12、16 時 `none:lru` 大量重算，`none:resident` 大量排隊。

**3 次重複**

- 3 次都用 seed 0、同一組 request、同一份 `tool_costs.json`。3 次之間的差異只來自系統本身的雜訊。
- 一輪是把 30 個設定各跑一次，共跑 3 輪。每輪內的順序用輪次編號當種子打亂，存在 `order_round<k>.json`。溫度、SSD 越用越慢這類隨時間的漂移，就不會固定偏向某個設定。
- 每跑完一輪就有一張完整的表（n=1）。機器中途要還回去的話，已經跑完的輪也能用。

**每個 run 之前的環境重置**（`reset_env.py`，sweep 在 host 上用 sudo 跑）

| 步驟 | 做法 | 為什麼 |
| --- | --- | --- |
| 1. 新的 process | 每個 run 開一個新的 container（`docker run --rm`），只跑這一個設定，跑完 container 就結束 | Device arena、Host L2、scheduler 都從零開始，上一個 run 的 cache 不會留下 |
| 2. 沒有殘留 | `pgrep` 找不到 tokenspeed 和 tool 程式；`nvidia-smi --query-compute-apps` 是空的 | 殘留的 process 會占記憶體和頻寬 |
| 3. 清 Disk tier | 刪掉重建 `<disk root>/ts-disk`（disk root 要有標記檔） | 上一個 run 寫進 SSD 的 cache 不能被讀到 |
| 4. 清 OS page cache | `sync; echo 3 > /proc/sys/vm/drop_caches` | 每個 run 讀檔都從 SSD 開始，起點相同 |
| 5. TRIM SSD | `fstrim -v <NVME 的 mount point>` | 告訴 SSD 哪些區塊已經不用了。SSD 堆滿舊資料後寫入會變慢，不 TRIM 的話後面的 run 會比前面慢 |
| 6. 回到基準 | `MemAvailable` 回到 E0 基準的 2 GiB 以內；GPU 溫度回到 E0 閒置溫度 +5°C 以內 | 確認記憶體沒有漏，機器也沒有還在發熱 |
| 7. 記錄環境 | 寫進 run 目錄的 `env.json`：起始的 `MemAvailable`、GPU 溫度和時脈、SSD 剩餘空間和溫度；git commit 和 image id 記在 `sweeps.jsonl` | 結果異常時可以回頭查 |

第 6 步：記憶體 5 分鐘內回不到基準，就停掉整個 sweep。這代表有東西漏了，後面的 run 都不可信。溫度 15 分鐘內回不到基準就照跑，但在 summary 裡標記 `env_warm`。

刻意保留、不重置的東西：模型權重檔、Triton 編譯快取（pilot 時暖好）、`tool_costs.json`、request 組合。清掉 Triton 快取的話，每個 run 都要花幾分鐘重新編譯，編譯時間也會混進量測。

**失敗處理**：watchdog 觸發、有 request 被 abort 或 process 崩潰，都記成失敗，接著跑下一個 run。每輪最後把失敗的 run 重跑一次，同樣先重置。表上每格會標出 n。

**產出：完整的表**

`aggregate.py` 讀所有 run 的 `summary.csv`，每個指標產生一張表。列是 6 種設定，欄是 5 種 N，每格是 3 次的「平均 ± 標準差」。

| 設定 | N=2 | N=4 | N=8 | N=12 | N=16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `none:resident` | | | | | |
| `none:lru` | | | | | |
| `disk:lru` | | | | | |
| `disk:tool` | | | | | |
| `disk:engine-tool` | | | | | |
| `disk:oracle` | | | | | |

指標：throughput（tok/s）、request p50、request p95、TTFT p95、`prefill_tokens`（重算量）、`prefix_unresumable_kv_tokens`、`seat_wait_s`、`evict_writeback_wait_s`、Disk 寫入 GB、Disk 讀取 GB、Device arena 峰值占用。另外輸出 `table.csv`，每個「設定 × N × 指標」一列，欄位有 mean、sd、min、max、n，畫圖用。

**先做 pilot**：`disk:lru` 在 N=16 跑一次，前面一樣先重置。確認：

- 記憶體時間線上 Device arena 滿了；
- Disk 寫入和讀取都 > 0；
- 沒有 abort，watchdog 沒有觸發；
- 重置加起機花多久、N=16 實際跑多久。用這兩個數字更新下面的時間估計。

**時間估計**：27B 每個 token 的 prefill 計算量約是 Qwen3-8B 的 3 倍，每個 agent 又要先 prefill 96K。每個 run 預估 N=2 約 25 分鐘、4 約 40、8 約 70、12 約 95、16 約 120 分鐘。每個 run 再加約 8 分鐘的重置和起機（54 GB 權重要從 SSD 讀進來）。

- 一輪：6 × 350 分鐘 + 30 × 8 分鐘 ≈ 39 小時
- 3 輪：約 117 小時，大約 5 天

這些是推估。E0 量到 prefill 速度、pilot 量到實際時間後再更新。

## 8. 時程

| 時段 | 內容 | 時間 |
| --- | --- | --- |
| 在 Mac 上 + fork CI | 引擎修正（第 3 節）、harness（第 6 節） | 機器不用停 |
| 任何時候（服務照跑） | E1 | 1 小時 |
| Window A（要有人在旁邊） | E0（含 kernel 檢查、量 tool 成本）→ E2 → E3 → pilot | 6–8 小時 |
| Window B1 | E4 第 1 輪 | 約 39 小時 |
| Window B2 | E4 第 2 輪 | 約 39 小時 |
| Window B3 | E4 第 3 輪 | 約 39 小時 |
| tool_offload_verify | E4 縮小版：3 組 × N=4、8、12，最多 3 輪 | 一輪約 18 小時（第 1 輪實測） |
| tool_offload_verify | scheduler 修正之後重跑：2 個 disk 組 × N=8、12 | 約 8 小時（含重建 image） |

三輪可以連著跑（約 5 天），也可以分三次借機器。`sweep.py` 會跳過已經有結果的 run，中斷後重下同一個指令就從斷點接著跑。

每個 window 結束時：停掉 container、刪掉 `<NVME>/ts-disk`、由你重新啟動常駐服務（`docker start <容器>`），然後把 `/work/results`、`/work/logs` rsync 回來。

下一段（tool_offload_verify 之後）的待辦：

- 「讀回」和「擠出」搶 Host L2（E4 的 pilot 結果）：讓擠出的 context 先寫進 Disk，再把 Disk 讀回的資料放進 Host L2。
- GB10 的 Host 和 GPU 共用同一塊記憶體，Host L2 只是從同一塊記憶體再切出來的一區，擠出時等於在同一塊記憶體裡多抄一份。研究讓 Disk 直接讀寫 Device pool、Host L2 只當小的中轉區或拿掉；要先確認 io_uring 能不能直接讀寫 CUDA 配置的記憶體。這要改 Disk tier 的設計（`docs/rfcs/0006-disk-tier.md`：Disk 只和 Host 讀寫）。

- E4 其餘的組（`none:resident`、`disk:engine-tool`、`disk:oracle`，以及只看 tool-aware 本身的 `none:tool`）和 N=2、16，補滿 3 輪。估計（每個 agent 2 個 request）：6 組 × N=4、8、12 一輪約 24 小時，× N=2、4、8、12、16 一輪約 47 小時。
- 256K context 加 FP8 KV（`--kv-cache-dtype fp8_e4m3`，Qwen3.8-27B 部署設定用的就是這個組合）：KV 每個 token 32 KB，256K 的 context 和現在 128K 一樣大，Device pool、Host L2、seats 都不變，只有 prefill 變貴（初始 192K 約 369 s，重算約 390 s）。要先確認 FP8 KV 在 sm_121 的 Triton attention 上能跑、重新校準 `--kv-tokens`（約 116 萬 tokens），再在 256K 重跑 E3。tool_offload_verify 的設定一輪約 25 小時，6 組 × N=4、8、12 × 3 輪約 130 小時。這組結果不能和 128K BF16 合併。
- 重算時其他 agent 的 decode 全停（E3）：決定所有組是否加 `--enable-mixed-batch`，先用 kv_move 確認它在 hybrid 模型和 Triton attention 上能跑、停頓縮到多少。
- `kv_move` 的 `neighbour_base_gap_ms` 在第一次 repeat 沒有值：旁邊的 request 在量測開始前 1 s 內還沒吐出兩個 token，要把開始前的等待拉長。
- 第 10 節：引擎端策略與 eager offload。
- 拿掉 client 端的 seat：同時跑幾個 request 由引擎排程決定，不由 harness 決定。`--seats`、`resident` 模式的 seat、`seat_wait` 指標、sweep 的 `max_seats`，以及「`--kv-tokens` 要放得下 seats 個 context」的檢查都要拿掉或改寫。要先解決一件事：引擎的 `--max-num-seqs` 調高後，放不下的 request 會在 prefill 途中觸發 retraction，而 snapshot pool 沒開時引擎只能 abort 一個 request（`docs/design/scheduler.md` 第 2 節）。TokenSpeed 的預設是 snapshot pool 開著：`--max-num-seqs` 給大（Qwen3.8-27B 的 recipe 用 128），放不下時引擎把 request 暫停、把 KV 存到 Host，之後原樣接著跑，不用重算。harness 用 `--retraction-snapshot-ratio 0` 關掉了它，因為 GB10 的 Host 和 GPU 共用記憶體，而且有 Host L2 時，被暫停 request 的 KV 會一直佔著 Host L2（一個 128K context 約 8 GB，Host L2 只有 11 GB），直到它恢復。拿掉 seat 時要照預設開回 snapshot pool，重新分配 GB10 的記憶體；或者用 `--max-num-seqs` 讓多出來的 request 在引擎裡排隊（Muse Spark 的 agentic recipe 為了 TPOT 這樣設）。拿掉 seat 之後的結果不能和 tool_offload_verify 的結果合併。

## 9. 判讀與主動 offload（eager offload）的決策表

每個 run 看這些數字：throughput、request p50/p95、TTFT p95、`prefill_tokens`（重算量）、`prefix_unresumable_kv_tokens`、`seat_wait_s`、`evict_writeback_wait_s`、Disk 讀寫量、記憶體時間線。兩個設定在同一個 N 的平均差距，小於兩者標準差相加時，當作沒有差別。

| 觀察（agents 12、16） | 解讀 | 決定 |
| --- | --- | --- |
| `disk:*` 的 `prefill_tokens` 遠少於 `none:lru`，throughput 較高 | SSD 讀回取代了重算，被動版有效 | 先不做主動 offload，結果可以直接寫報告 |
| `disk:*` 有寫入 SSD，但 `prefill_tokens` 接近 `none:lru` | cleaning 跟不上，資料還沒寫進 SSD 就被丟掉 | 做主動 offload：在工具等待期間就清到 Disk |
| `disk:*` 有 Disk 讀取，但 `prefix_unresumable_kv_tokens` 很高 | KV 讀回來了，State 沒跟上，接不回去 | 先查 State 的寫回和 clean 順序，修好再判斷 |
| `disk:*` 的 TTFT p95 或 `seat_wait_s` 明顯變差，且 `evict_writeback_wait_s` 佔得多 | 搬移卡在別人進場的關鍵路徑上 | 做主動 offload：把 I/O 提前到等待期間 |
| E3 中 restore 不比 cold 快 | 這顆 SSD 讀回不比重算快 | 不做，結論是重算比較划算 |
| `disk:tool` ≈ `disk:lru` | demote 的順序在這個壓力下影響不大 | 看上面幾列決定，和 demote 無關 |
| `disk:engine-tool` ≈ `disk:tool` | 計時放哪裡沒差 | 保留引擎端，client 不必自己計時 |

要做主動 offload 的話，照第 10 節和引擎端策略一起做。

## 10. 下一段：引擎端策略與 eager offload

現在的分工：harness 依 tool 類別決定幾秒後 demote（`residency.py` 的 `tool_delay`）；計時在 harness（`tool`）或引擎的 Rust 控制層（`engine-tool`）；C++ scheduler 只執行 demote。下一段改成 **client 只回報事實，引擎決策**。

只把 `tool_delay` 搬進引擎，決策不會變，數字也一樣。下一段要做的是引擎才做得到的事：

| 引擎端策略 | 需要的資訊（只有引擎有） |
| --- | --- |
| 依記憶體壓力：還有空間就不動；快滿了就趁等待期間 eager offload，把 block 寫到 Host 和 Disk | Device、Host 的占用，寫出頻寬 |
| 閒置 agent 之間依「預計多久回來」排淘汰順序，取代 demote 的「有／沒有」 | 類別、已經等了多久、這個類別的等待時間分布，以及所有 client 的 agent |
| 線上統計每個類別的等待時間，自動調 τ | 每個 owner 的 request 結束和下一個 request 到達的時間 |
| 預計快回來時，先從 Disk 載回 | 同上 |

閒置 agent 之間的排序是在近似「最久以後才會再用到的先擠掉」（Belady）；tool 類別是預測「多久以後再用到」的線索。

**設計**

- **client 回報什麼**：tool 開始時送「owner 開始等 <類別>」，有的話附上預估秒數；下一個 request 到達就代表等待結束。真實部署也可以由 server 從模型回覆解析 tool call，client 不用改；本實驗的 token 是隨機的，只能由 harness 回報。
- **策略放在 Rust 控制層（ts-control）**：它讀時鐘和記憶體占用，再對 C++ scheduler 下確定的操作（demote、寫出、載回）。C++ scheduler 不讀時鐘：有多份同步的 scheduler 複本時，各自讀時鐘會做出不同的決定（`cache_demotion.rs`）。
- **類別名稱**：各 agent 框架的 tool 名稱不同（`Bash`、`exec_command`、`shell`）。引擎用一份「名稱 → 類別」的設定，或由 client 先轉成統一的類別。
- **順序**：回報和新 request 都在引擎同一個 event loop 依序處理，第 6 節第 14 項的 race 不再存在。

**什麼時候做**：看第 9 節的結果。

| GB10 結果 | 下一段 |
| --- | --- |
| `disk:oracle` 明顯好於 `disk:tool` | 做：預測等待時間、排淘汰順序、預先載回 |
| `evict_writeback_wait_s` 佔 TTFT 很多 | 做：eager offload 由引擎依記憶體壓力決定 |
| 兩者都不成立 | 不做，現在的分工夠用 |

任一項成立，就把引擎端策略和 eager offload 一起做。驗證沿用 E4 的矩陣和重置流程，新增 `disk:engine-policy` 設定，和 `disk:tool`、`disk:oracle` 比。

**代價**：要改引擎介面（request 欄位或新的控制訊息）和 Rust 控制層；ts-control 在 Mac 上編不過，每次修改要靠 fork 的 Linux CI（約 18 分鐘）；fork 和 upstream 的差異變大。

## 11. 風險與對策

| 風險 | 對策 |
| --- | --- |
| unified memory 用光，整台機器卡死 | pool 用 `--kv-tokens` 固定；watchdog 設 8 GB 下限；window 期間不跑其他東西 |
| kernel 在 sm_121 上跑不動（FlashInfer GDN decode、CuTe DSL conv1d、head_dim 256 的 Triton attention） | E0 的 kernel 檢查；前兩個改用 Triton override；attention 跑不動就要先修 kernel |
| 引擎修正改到淘汰規則，可能弄壞其他情況 | C++ 測試含 sanitizers；E2 gate 3 驗證；`ended=true` 的行為不變 |
| 128K context 跑不動或太慢 | G0 先驗證；失敗就退到初始 64K、上限 96K |
| 新版 upstream 在 sm_121 上起不來 | 對照先前在 sm_121 上修過的問題逐項檢查 |
| Host L2 太小導致讀回不完整 | E2 已確認：hybrid 模型讀回要整段放進 Host L2 的 `host_blocks_fraction`，放不下就完全不讀；E3 用 12 GB、E4 用 11 GB，都配 0.9，128K 放得下 |
| Host L2 的乾淨保留量小於一個 context，擠出的 context 還沒寫進 SSD 就被丟掉 | pilot 時以為是這個原因；`write_host_blocks_fraction` 改成 1.0 之後，整段重算的步驟完全沒變（見 pilot 結果）。真正的原因是下一列 |
| Device 擠出的 context 和 Disk 讀回的 context 搶 Host L2，放不下就整段丟掉 | scheduler 修正：Disk 已經有的 block 不再抄到 Host（重播中 48 → 39 步；GB10 重跑 N=12 的 `disk:tool` 36 → 32 步、`disk:lru` 48 → 42 步，N=8 沒有變）；剩下的要讓擠出的 context 先寫進 Disk，留到下一段 |
| 重算時其他 agent 的 decode 整段停住（E3：128K 停 195 s） | 預設設定會放大 offload 的好處；pilot 前決定所有組是否加 `--enable-mixed-batch`（decode 先排，prefill 用剩下的預算），先用 kv_move 確認它在 hybrid 模型和 Triton attention 上能跑、停頓縮到多少 |
| SSD 空間或寫入量不夠 | E1 確認有 300 GB 以上空間；`--disk-write-mbps` 用 E1 的實測值 |
| 和 CI runner 或其他人搶機器 | window 前和團隊協調，`docker ps` 確認沒有 job 在跑 |
| 總時數約 117 小時 | 每一輪都是一張完整的表；可以分三個 window；`sweep.py` 中斷後從斷點繼續 |
| 3 次重複之間有系統性漂移（溫度、SSD 越寫越慢） | 每個 run 前 TRIM、等降溫；每輪打亂順序；每個 run 的 `env.json` 記錄起始狀態 |
| 重置需要 root | sweep 在 host 上用 sudo 跑，直接呼叫 `reset_env.py`；container 不是 privileged，但要關掉 seccomp 讓 io_uring 能用 |
| 重置用 root 刪錯目錄 | 只清 `<disk root>/ts-disk`，而且 disk root 要有標記檔 `.agent-offload-disk-root` 才會動手 |
