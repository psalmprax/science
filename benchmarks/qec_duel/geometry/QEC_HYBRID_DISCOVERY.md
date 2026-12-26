# Hybrid learned QEC proposal loop: 64 data / 16 logical

Research-only. APEDP source `51a149daa9cf8b88ccb086d6f3f0439462f8347a`, GTC source `164393113f130fb025f8f2312e7a29b3500d630f`. We reuse the actual trained 59-feature proof-action ranker checkpoints from GTC (not the whole text Transformer), including the trained native differentiable eight-qubit RY/CNOT readout, and fine-tune the 2,224-parameter hybrid rankers on QEC examples. Matched 2,225-parameter classical rankers also transfer their actual proof checkpoint. Training is 25 epochs per arm, two seeds; held-out strictly disjoint exact masks, no test label access before proposal ranking. This is a bounded domain-specific proposer, not a general LLM or quantum hardware.

## QEC architecture and fair evaluation

Fixed 64/16 CSS base/selector107112 from published T4, initial attachment [3,8,20,32]. Candidate masks are 5- or 6-site attachments; random masks and perturbations of known incumbent. The code generator independently enforces stabilizer rank, commutation and logical pairing. T4 and the 64/12 baseline are untouched.

1. Exact compressed Z4 score: 69,673 weighted span groups, fixed contribution 143,335. Common cheap input samples 4,096 of these groups, eight partition sums, geometric cyclic-distance/Fourier features and four geometry scalars. Train on 3,072 exact labeled candidates and validate on 768. Test 4,096 disjoint masks. Each proposer submits a top-64 set before full oracle scoring; the full held-out Z reference is evaluated **after** ranking.
2. Joint proxy: complete 301,770 active weight12/14 nontrivial logical words gives exact physical logical word counts through distance10 for T5/T6. Add the exact nonnegative X pair-union contributions through d10 to Z4 loss in a common unit. This is a *partial contribution to the conservative certificate*, not a complete upper bound or actual X ML probability. Both hybrid and classical models continue from first-stage QEC checkpoints for 25 epochs, same training/validation masks plus exact low-X features. Another fresh 4,096-mask panel is disjoint from all first-stage masks. The same 64 full-Z evaluations per arm, common partial features, exact proxy reference scored afterwards.
3. For each proposer, independently certify its two best exact proxy/Z candidates (deduplicate across arms); include the full reference top two/four as separately labeled reference-only candidates. Each finalist gets exact dual weight enumeration (`2^28` active dual words), invertible MacWilliams transform, physical X stabilizer subtraction and independent full Z4 dictionary oracle. Real GTC arbitrary logical state recovery and amplitude checks for selected finalists. All noise is iid data X=.001/Z=.0001 with ideal syndrome; no real extraction/gate/hardware noise.

### Results and limitations

| Model | First panel best Z units (oracle rank) | Second panel best proxy rank |
|---|---:|---:|
| Hybrid seed 261264 |214046 (58)|39|
| Hybrid seed 261265 |213521 (2)|4|
| Classical seed 261264 |213741 (9)|21|
| Classical seed 261265 |213470 (1)|4|
| Random |214164 (110)|1|
| Geometry near incumbent |213613 (3)|20|
| Sampled exact geometry / joint |213470 (1)|1|
| Ridge |213470 (1)|44|
| ExtraTrees |213470 (1)|6|

Hybrid seed 261265 found jointly with ridge, ExtraTrees and classical seed 261265 the first panel's best fully certified candidate (not the best Z-only candidate). Second panel's best full certificate was found by random and sampled joint geometry, while hybrid 261265 and classical 261265 shared their best candidate.

| Candidate | Exact interval / lower & upper |
|---|---:|
| Frozen 64/12 T12 |3.271640164×10⁻¹¹ – 3.285520965×10⁻¹¹|
| Prior 64/16 T4 |3.256107791×10⁻¹¹ – 3.577676620×10⁻¹¹|
| First shared hybrid candidate [3,8,17,18,20,32] |3.118307122×10⁻¹¹ – 3.553442536×10⁻¹¹|
| Joint best hybrid/classical shared candidate [8,17,18,20,32,41] |3.132243250×10⁻¹¹ – 3.516974379×10⁻¹¹|
| Joint best random/sampled geometry [1,3,15,17,20,32] |3.133426131×10⁻¹¹ – 3.494679257×10⁻¹¹|

We further enumerated all active logical words through weight16 (2,988,846), converted to actual physical logical differences through weight12 for the two T6 finalists, generated *every* ambiguous physical X error through weight6, grouped by syndrome, and used deterministic minimum-weight/smallest-mask tie rule with explicit logical classes. Exact weight5/6 failure counts respectively **2268/11,089,192** for best hybrid/shared candidate, **2016/11,092,163** for best geometric. (Weight7 retains conservative union count, ≥8 retains omitted mass.) New upper bounds **3.512955207×10⁻¹¹** and **3.490694717×10⁻¹¹**. These improve prior T4 upper by 1.81% and 2.43%, respectively. Prior unavoidable ML lower stays unchanged; overlapping intervals forbid claiming a strict reliability improvement. No default promoted. Both new joint candidates dX9, guaranteed X radius4, Z distance lower7. Three 320-case ideal MultiCSSSector recovery panels, 1,536 affine physical amplitude queries, maximum infidelity ~4e-15, negative logical controls. This validates compact virtual simulation, not the stronger decoder as a production native runtime.

### Cost and model interpretation

Full exact Z reference over 4,096 test masks took 0.53 s / 0.47 s locally; 3,840 training/validation labels 0.41 s; common low-X feature screen 0.91 s (does not include active-word enumeration), full finalist X/Z certificates 29.33 s / 39.58 s. Hybrid training about 4–5.5 s per seed vs classical 0.87–1.09 s; hybrid inference 0.04–0.08 s vs classical 0.004–0.008 s. These measured times do not establish end-to-end search savings: labeled training overhead and feature preprocessing are real costs. Exact compressed search is already inexpensive on this panel. The hybrid learned module can help propose plausible codes, but classical and analytic baselines are at least as strong here, and all certification remains conventional exact computation. No strict superiority or quantum advantage.

## Reproduce

From this directory, CPU PyTorch 2.10, NumPy, sklearn, g++/OpenMP, GTC exact source on PYTHONPATH. Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; per-screen C++ uses eight threads. Use a separate durable work folder:
```sh
python qec_hybrid_discovery.py --gtc /path/to/axiom-gtc --work /path/to/work --out qec-hybrid-discovery.json
python qec_hybrid_joint.py --gtc /path/to/axiom-gtc --prior /path/to/work --work /path/to/work/joint --out qec-hybrid-joint.json
python qec_hybrid_x6_refine.py --work /path/to/work --out qec-hybrid-x6-refine.json
python -m unittest -v test_qec_hybrid_discovery
```
Artifacts include eight checkpoints, compact panels (all masks, labels, raw model predictions, fixed sample indices, normalization; deterministic features reproduced by scripts), and five local research executables with source/byte fingerprints. Native builds are specific to local x86_64 architecture; rebuild with same source path/flags for byte identity. Exact scoring and correction scripts use actual source, not a prebuilt unsupported hardware path. Receipts include complete certificate histograms, masks, and rational bounds. First/second panel timings indicative, not a general performance claim.
