# OpenSARShip definitive five-seed INT8 predictive results

C2-DYN-LIN and L0-DYN-LIN passed all eight predictive qualification checks and remain the selected candidates after matched CPU timing against their Strategy A FP32 checkpoints. The other five registered INT8 candidates failed definitive predictive qualification. L0-DYN-LSTM retains its diagnostic role. [Frozen compression protocol](opensarship_compression_protocol.md) · [Definitive CPU benchmark results](opensarship_int8_benchmark_results.md)

The Windows run completed on December 8, 2026 in 447.3433063 seconds with exit code 0. It covered all 45 candidate-seed evaluations and five mixed admissions. The run used Python 3.13.5, PyTorch 2.15.0+cpu, oneDNN 3.13.3 and Windows build 26300. The campaign used deterministic CPU execution with four intra-op threads, one inter-op thread and uncapped ISA selection. GitHub Actions run 15 passed all three jobs. [Campaign design](opensarship_int8_predictive_campaign.md)

## Primary validation

The same ordered 135 development images were used for each seed and model, with the schedule 32, 32, 32, 32, 7. Class supports were 25 Cargo, 84 Bulk Carrier and 26 Container Ship. Each cell below shows the primary macro-F1 and balanced accuracy as proportions. The last column gives the arithmetic mean across seeds.

| Model | 57 | 58 | 59 | 60 | 61 | Mean |
| --- | --- | --- | --- | --- | --- | --- |
| C2-FP32 | 0.5177822424306511 / 0.5442612942612942 | 0.5679490242931103 / 0.5758119658119658 | 0.5214776632302406 / 0.5442612942612942 | 0.6622870000593972 / 0.6453357753357754 | 0.6403856881026376 / 0.6196947496947497 | 0.5819763236232074 / 0.5858730158730159 |
| C2-DYN-LIN | 0.546060794044665 / 0.5673626373626374 | 0.5862052647145815 / 0.5761294261294261 | 0.5653732628992006 / 0.5579120879120879 | 0.6443045144094619 / 0.6334310134310134 | 0.6169637864082744 / 0.5984249084249085 | 0.5917815244952367 / 0.5866520146520147 |
| C2-STATIC | 0.2788518495612317 / 0.4357142857142857 | 0.26225345973629727 / 0.42777777777777776 | 0.277119016249451 / 0.4558730158730159 | 0.4160238391884646 / 0.5445177045177045 | 0.29494173389678574 / 0.44904761904761903 | 0.30583797972644605 / 0.4625860805860806 |
| L0-FP32 | 0.6820462691430433 / 0.642991452991453 | 0.5396825396825397 / 0.5713308913308913 | 0.6616541353383458 / 0.6282295482295482 | 0.6521871318359747 / 0.6325152625152625 | 0.7080918608578183 / 0.6887912087912088 | 0.6487323873715444 / 0.6327716727716728 |
| L0-DYN-LIN | 0.6802860510177584 / 0.642991452991453 | 0.5679012345679012 / 0.5886324786324786 | 0.6439379940457859 / 0.6148962148962149 | 0.6521871318359747 / 0.6325152625152625 | 0.7080918608578183 / 0.6887912087912088 | 0.6504808544650477 / 0.6335653235653236 |
| L0-DYN-LSTM | 0.6590726542533771 / 0.6407692307692308 | 0.6034492801536512 / 0.6042246642246643 | 0.6457902001380262 / 0.6314041514041514 | 0.6115125992166649 / 0.6075946275946276 | 0.6531279178338002 / 0.6613308913308914 | 0.634590530319104 / 0.6290647130647131 |
| L0-DYN-BOTH | 0.6590726542533771 / 0.6407692307692308 | 0.6034492801536512 / 0.6042246642246643 | 0.6457902001380262 / 0.6314041514041514 | 0.6115125992166649 / 0.6075946275946276 | 0.6531279178338002 / 0.6613308913308914 | 0.634590530319104 / 0.6290647130647131 |
| L0-STATIC | 0.653831917164887 / 0.6502197802197802 | 0.5765809905937295 / 0.6074847374847375 | 0.607171877760113 / 0.6244688644688645 | 0.631846377502606 / 0.6471672771672772 | 0.6302933898904206 / 0.6485958485958486 | 0.6199449105823512 / 0.6355873015873016 |
| L0-MIXED | 0.6358929354980254 / 0.6334310134310134 | 0.5712820512820513 / 0.6035164835164836 | 0.6261389908880729 / 0.632918192918193 | 0.5934333958724203 / 0.6179609279609279 | 0.6197377501725327 / 0.6446275946275947 | 0.6092970247426205 / 0.6264908424908425 |

### Paired primary deltas

Each statistics cell reports the mean, sample SD and median over five matched candidate-minus-FP32 deltas. Rates are in percentage points and cross-entropy uses its original units. The paired statistics use the full recorded precision.

| Candidate | Macro-F1 | Balanced accuracy | Accuracy | Cross-entropy |
| --- | --- | --- | --- | --- |
| C2-DYN-LIN | 0.9805200872029318 / 2.937275912489723 / 1.8256240421471115 | 0.07789987789987851 / 1.8105332844224313 / 0.03174603174602719 | -2.9629629629629592 / 1.814436846506063 / -2.2222222222222143 | 0.02371162043677435 / 0.008703666583584433 / 0.028024365725340727 |
| C2-STATIC | -27.613834389676132 / 4.733868457723919 / -24.626316087093265 | -12.328693528693528 / 3.4624580095797075 / -10.85470085470085 | -41.18518518518518 / 4.144177994281293 / -42.222222222222214 | 0.6061416897508833 / 0.07010045399731415 / 0.6276595735991444 |
| L0-DYN-LIN | 0.17484670935033364 / 1.656780828364406 / 0.0 | 0.07936507936507908 / 1.0885463851174535 / 0.0 | 0.14814814814814667 / 0.8114408259335811 / 0.0 | 0.00012525889608594465 / 0.0004381318491780592 / 0.0003076005865025877 |
| L0-DYN-LSTM | -1.414185705244042 / 4.615501230510406 / -2.2973614889666205 | -0.37069597069596893 / 2.4512323434510024 / -0.22222222222222365 | -7.703703703703704 / 2.134053376427842 / -8.148148148148152 | 0.05862882887875591 / 0.007199581215361383 / 0.05379948858861561 |
| L0-DYN-BOTH | -1.414185705244042 / 4.615501230510406 / -2.2973614889666205 | -0.37069597069596893 / 2.4512323434510024 / -0.22222222222222365 | -7.703703703703704 / 2.134053376427842 / -8.148148148148152 | 0.05876688868911175 / 0.007008499777411942 / 0.05484199678456336 |
| L0-STATIC | -2.8787476789193134 / 4.3152682420353345 / -2.821435197815636 | 0.28156288156288456 / 2.8125618815611104 / 0.7228327228327225 | -5.925925925925924 / 2.82065670587552 / -7.407407407407405 | 0.13515118660750208 / 0.06984585827501484 / 0.12690065944636308 |
| L0-MIXED | -3.943536262892382 / 4.436410728699754 / -4.615333364501795 | -0.6280830280830263 / 2.79029884742277 / -0.9560439560439615 | -6.9629629629629575 / 1.8592445034090568 / -5.925925925925924 | 0.16143603157114098 / 0.09055383112036539 / 0.11983370560186879 |

### Minority classes and qualification

Each class cell shows the five-seed mean precision, recall and F1 as proportions. The precision count indicates how many seeds had defined precision.

| Model | Cargo | Bulk Carrier | Container Ship |
| --- | --- | --- | --- |
| C2-FP32 | 0.2514035087719298 (5/5) / 0.16 / 0.18762463343108504 | 0.7390091605736421 (5/5) / 0.8976190476190476 / 0.8095826700481765 | 0.8056135893092415 (5/5) / 0.7 / 0.7487216673903604 |
| C2-DYN-LIN | 0.28515406162464985 (5/5) / 0.216 / 0.24189958592132504 | 0.7390729365622005 (5/5) / 0.8285714285714286 / 0.7808771663278707 | 0.7958233795190317 (5/5) / 0.7153846153846154 / 0.7525678212365142 |
| C2-STATIC | 0.44510796221322535 (5/5) / 0.296 / 0.34869324944512914 | 0.8706937799043062 (5/5) / 0.10714285714285714 / 0.18654199680482145 | 0.23749193783518727 (5/5) / 0.9846153846153847 / 0.38227869292938765 |
| L0-FP32 | 0.5325490196078432 (5/5) / 0.27999999999999997 / 0.34271755037712487 | 0.7544011355974671 (5/5) / 0.8952380952380952 / 0.8180896577761257 | 0.8706707480162857 (5/5) / 0.7230769230769231 / 0.7853899539613826 |
| L0-DYN-LIN | 0.6169934640522876 (5/5) / 0.28 / 0.3458332465200807 | 0.7563900669240775 (5/5) / 0.8976190476190475 / 0.8202193629136798 | 0.8706707480162857 (5/5) / 0.7230769230769231 / 0.7853899539613826 |
| L0-DYN-LSTM | 0.3420886046568938 (5/5) / 0.448 / 0.38358574731731854 | 0.7588549984494757 (5/5) / 0.7238095238095238 / 0.7399648477914338 | 0.8661952861952862 (5/5) / 0.7153846153846154 / 0.7802209958485594 |
| L0-DYN-BOTH | 0.3420886046568938 (5/5) / 0.448 / 0.38358574731731854 | 0.7588549984494757 (5/5) / 0.7238095238095238 / 0.7399648477914338 | 0.8661952861952862 (5/5) / 0.7153846153846154 / 0.7802209958485594 |
| L0-STATIC | 0.5410953855226301 (5/5) / 0.352 / 0.42247235725496596 | 0.7708559893992498 (5/5) / 0.7547619047619047 / 0.7618672133860389 | 0.5926910734263675 (5/5) / 0.8 / 0.6754951611060488 |
| L0-MIXED | 0.5368864468864469 (5/5) / 0.352 / 0.4215235208504171 | 0.7700324675324676 (5/5) / 0.7428571428571429 / 0.7550738910649143 | 0.5653079064843771 (5/5) / 0.7846153846153846 / 0.6512936623125303 |

F1 statistics are in percentage points in the same mean, sample SD and median order. The true-positive deltas are in images and follow seed order 57 through 61. The pinned aggregate also preserves each per-seed confusion matrix, precision, recall and F1, with defined-seed counts and undefined precision retained where appropriate.

| Candidate | Cargo F1 | Cargo true positives | Container Ship F1 | Container Ship true positives |
| --- | --- | --- | --- | --- |
| C2-DYN-LIN | 5.427495249024 / 9.526853733424373 / 6.25 | 1, 3, 4, 0, -1 | 0.38461538461538547 / 2.141402948762928 / 0.0 | 2, 0, 0, 0, 0 |
| C2-STATIC | 16.10686160140441 / 16.98605772675885 / 13.412563667232597 | 5, 3, 8, 4, -3 | -36.644297446097276 / 1.6766650030863732 / -36.87305430646835 | 8, 7, 8, 5, 9 |
| L0-DYN-LIN | 0.3115696142955825 / 4.4466702508587606 / 0.0 | 0, 1, -1, 0, 0 | 0.0 / 0.0 / 0.0 | 0, 0, 0, 0, 0 |
| L0-DYN-LSTM | 4.086819694019371 / 13.35715381278237 / 0.0 | 4, 7, 5, 2, 3 | -0.5168958112823119 / 1.5553642783991144 / 0.0 | 0, -1, 0, 0, 0 |
| L0-DYN-BOTH | 4.086819694019371 / 13.35715381278237 / 0.0 | 4, 7, 5, 2, 3 | -0.5168958112823119 / 1.5553642783991144 / 0.0 | 0, -1, 0, 0, 0 |
| L0-STATIC | 7.975480687784111 / 17.37656213163388 / 0.9090909090909094 | 1, 8, 1, 0, -1 | -10.989479285533374 / 5.31967212768315 / -13.333333333333341 | 2, 1, 3, 3, 1 |
| L0-MIXED | 7.880597047329225 / 17.872418464637928 / 0.0 | 1, 8, 2, -1, -1 | -13.409629164885233 / 3.998315200620384 / -13.333333333333341 | 1, 1, 2, 3, 1 |

The four mean-rate requirements allow a loss of up to 1 pp in macro-F1 and balanced accuracy and 2 pp in Cargo and Container Ship F1. Each seed must lose at most one true positive per minority class, have a strictly smaller serialized archive and pass restricted reload. The selection rule minimizes mean archive bytes among passing selectable candidates. Ties use higher mean macro-F1, lower mean cross-entropy, then registered candidate order. When there is no passing selectable candidate, the architecture retains FP32.

| Candidate | Macro-F1 | Balanced accuracy | Cargo F1 | Cargo TP | Container F1 | Container TP | Smaller archive | Restricted reload | Overall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C2-DYN-LIN | Pass | Pass | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| C2-STATIC | Fail | Fail | Pass | Fail | Fail | Pass | Pass | Pass | Fail |
| L0-DYN-LIN | Pass | Pass | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| L0-DYN-LSTM | Fail | Pass | Pass | Pass | Pass | Pass | Pass | Pass | Fail (diagnostic) |
| L0-DYN-BOTH | Fail | Pass | Pass | Pass | Pass | Pass | Pass | Pass | Fail |
| L0-STATIC | Fail | Pass | Pass | Pass | Fail | Pass | Pass | Pass | Fail |
| L0-MIXED | Fail | Pass | Pass | Pass | Fail | Pass | Pass | Pass | Fail |

L0-DYN-LSTM and L0-DYN-BOTH had identical primary confusion matrices at each of the five seeds. The observation establishes equality of the class counts. It leaves individual predictions and logits unverified for equivalence.

### Singleton sensitivity

The singleton schedule processed all 135 validation images individually. The first two columns compare singleton scores to primary scores within each model and seed, in percentage points. The last column shows the mean candidate-minus-FP32 macro-F1 delta under matched singleton scoring.

| Model | Macro-F1 shift (mean / SD / median) | Balanced accuracy shift (mean / SD / median) | Matched singleton macro-F1 delta (pp) |
| --- | --- | --- | --- |
| C2-FP32 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | FP32 reference |
| C2-DYN-LIN | -0.9102608069832674 / 2.9161328209487194 / -1.4743276410487893 | 0.0014652014652005718 / 1.8217251061211495 / 0.3650793650793682 | 0.07025928021966443 |
| C2-STATIC | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | -27.613834389676132 |
| L0-FP32 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | FP32 reference |
| L0-DYN-LIN | -0.5291695352015324 / 1.2839226129220258 / 0.0 | -0.34603174603174525 / 0.7737505064999255 / 0.0 | -0.3543228258511988 |
| L0-DYN-LSTM | 1.2275696192568872 / 5.011160425513969 / 2.2973614889666205 | 0.11428571428571335 / 2.9467731346816337 / 0.22222222222222365 | -0.18661608598715462 |
| L0-DYN-BOTH | 0.8732467934056884 / 5.041984072621542 / 2.2973614889666205 | -0.1523809523809528 / 3.0539905289092926 / 0.22222222222222365 | -0.5409389118383534 |
| L0-STATIC | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | -2.8787476789193134 |
| L0-MIXED | 1.0647885839730686 / 2.079500255335894 / 1.0555639717887866 | 0.9096459096459109 / 1.4352969328163478 / 0.3968253968253954 | -2.8787476789193134 |

## Serialized footprint and traced operator coverage

Archive bytes include metadata. Each model had the same archive size at all five seeds. The reduction and compression ratio apply to each matched FP32 pair and equal their respective five-seed means.

| Model | Archive bytes at each seed | Archive reduction (%) | FP32 / archive bytes |
| --- | --- | --- | --- |
| C2-FP32 | 14856530 | 0 | 1 |
| C2-DYN-LIN | 14364533 | 3.3116548749943626 | 1.0342508176214291 |
| C2-STATIC | 3739847 | 74.82691449483829 | 3.9724967358290324 |
| L0-FP32 | 24679064 | 0 | 1 |
| L0-DYN-LIN | 18387061 | 25.495306467052398 | 1.3421973201698738 |
| L0-DYN-LSTM | 24476937 | 0.8190221476795068 | 1.0082578551393093 |
| L0-DYN-BOTH | 18184393 | 26.316520756216686 | 1.35715632630685 |
| L0-STATIC | 12682451 | 48.61048619996285 | 1.9459222826881017 |
| L0-MIXED | 6187377 | 74.92863991924492 | 3.988614884788821 |

Weight coverage counts INT8 weight elements against original trainable parameters and eligible weights. The payload estimate counts one byte per INT8 weight and four per remaining FP32 weight, saving three bytes per quantized element before qparams and archive overhead. Operator counts give quantized calls over reference calls and map fused Conv–ReLU to their original convolution. Static trunks used three quantized pools. The source records retain the native operator traces.

| Candidate | INT8 / parameters | INT8 / eligible weights | Estimated payload bytes | Payload bytes saved | Conv2d | Linear | LSTM | Boundary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C2-DYN-LIN | 164224 / 3713091 | 164224 / 3712384 | 14356864 | 492672 | 0/3 | 3/3 | 0/0 | Dynamic Linear with FP32 interfaces |
| C2-STATIC | 3712384 / 3713091 | 3712384 / 3712384 | 3712384 | 11137152 | 3/3 | 3/3 | 0/0 | Static trunk and head, with FP32 flatten boundary |
| L0-DYN-LIN | 2097536 / 6168579 | 2097536 / 6167168 | 18376064 | 6292608 | 0/3 | 2/2 | 0/1 | FP32 recurrence and state |
| L0-DYN-LSTM | 67584 / 6168579 | 67584 / 6167168 | 24465920 | 202752 | 0/3 | 0/2 | 1/1 | Dynamic LSTM with fresh FP32 state |
| L0-DYN-BOTH | 2165120 / 6168579 | 2165120 / 6167168 | 18173312 | 6495360 | 0/3 | 2/2 | 1/1 | Dynamic LSTM and head with FP32 interfaces |
| L0-STATIC | 4002048 / 6168579 | 4002048 / 6167168 | 12662528 | 12006144 | 3/3 | 0/2 | 0/1 | Static trunk dequantizes for FP32 recurrence and head |
| L0-MIXED | 6167168 / 6168579 | 6167168 / 6167168 | 6167168 | 18501504 | 3/3 | 2/2 | 1/1 | Static trunk dequantizes before dynamic recurrence and head |

### Mixed admission

The protocol requires the seed-57 mixed archive to be at least 10% smaller than the smaller file from the standalone dynamic Linear and static references. The predictive campaign also applied the same inclusive integer ceiling at seeds 58–61. The combined dynamic candidate supplied a separate recurrent smoke prerequisite. All five admissions passed that size gate and their prerequisite smoke checks. Mixed failed predictive qualification.

| Seed | Mixed bytes | Inclusive ceiling (bytes) | Margin (bytes) | Outcome |
| --- | --- | --- | --- | --- |
| 57 | 6187377 | 11414205 | 5226828 | Admitted |
| 58 | 6187377 | 11414205 | 5226828 | Admitted |
| 59 | 6187377 | 11414205 | 5226828 | Admitted |
| 60 | 6187377 | 11414205 | 5226828 | Admitted |
| 61 | 6187377 | 11414205 | 5226828 | Admitted |

## Evidence and limits

The experimental revision was `a7621a66b0612ad1fee16cc8f12ab418942c2ab3`. The fitting registry seal was `b8a652f50ae399fccac91c8e0837def4c36009f770c88ca61a87a7f45dc7d58b`. The canonical predictive plan SHA-256 was `069add54c5987d9be26768f212e8a07d51c79a6208be1ed2cc670b1847d841a6`. The plan records the full LF-normalized source inventory and exact checkpoint identities.

| Evidence | SHA-256 |
| --- | --- |
| plan.json | `923d0589854d1cb29c68021186c560bc582cb2a8993c049f67d93e098260ee35` |
| seed-0057.json | `71490b7e97a76aef3a9f417d3d25991eba4b35eadaabde7cb33354638534ff1c` |
| aggregate.json | `df42fa9dcfc0cbbda46d5368e8ff9466d2b035e7733ad133083b3692f0d79982` |
| summary.md | `e0bf86cfcc8de5b2e4e625be23accea2aeb867a6db36b7d5bd9760c05890eb4f` |

All 72 original files matched their backup inventory by byte length and SHA-256, including 40 completion records and 28 archives, totaling 394,589,365 bytes. The inventory SHA-256 was `338e735119d2003656e31e2941ca2bc168020b30d54f630739aba6b6e8756912`. Verification rebuilt qualification from stored evidence and replayed the stored logits where available. Seed-57 dynamic evidence retained confusion counts and cross-entropy totals. Its archived pilot timings remain historical. [Seed-57 summary](opensarship_int8_seed57_summary.md) · [Benchmark procedure](opensarship_int8_benchmark_campaign.md)

The five trained seeds reuse the same development split. Positive mean validation deltas describe this paired sample. Dynamic activation ranges can depend on batch composition, as the singleton analysis shows. The original acquisition scenes overlap across partitions and the historical test partition has already been reused. Improved generalization and scene- or vessel-disjoint performance remain unverified. Archive savings describe storage. Mean paired CPU speedups ranged from 0.943× to 1.039× across the measured configurations. The post-training quantization milestone is complete, and structured pruning is the next development direction. [CPU latency, throughput and sampled RSS](opensarship_int8_benchmark_results.md)
