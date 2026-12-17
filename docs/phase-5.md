# Phase 5: Scaling and benchmarks
**Time:** 6+ weeks. **Runs on:** rented Linux GPU, switched on only when needed.
**Goal:** prove how far the system scales, with real numbers.
**Learn:** profiling, batching, TensorRT, Kafka, TimescaleDB, cost per stream.

## Steps
- **5.1 Profile.** Time each stage: decode, inference, tracking, events, storage. *Check:* bottleneck identified with evidence.
- **5.2 GPU inference.** TensorRT FP16 with cross-stream batching. Set a spending cap before renting. *Check:* throughput and accuracy vs phase 3 model.
- **5.3 Kafka and TimescaleDB.** New implementations behind the existing interfaces. *Check:* existing tests pass on the new backends.
- **5.4 Load test.** 10, 25, 50, 100 simulated feeds, adding workers as needed. Evaluate Triton or DeepStream only if the profile justifies it. *Check:* p95 latency, dropped frames and GPU use for each level.
- **5.5 Write-up.** README, benchmark charts, cost per 100 feeds, 2-minute demo video with faces and plates blurred. *Check:* a stranger can reproduce the small demo from the README.

## Exit criteria
- [ ] Benchmark table with hardware, settings and measured numbers
- [ ] Known limitations documented
- [ ] All rented resources shut down
