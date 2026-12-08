# OpenSARShip L0-MIXED seed-57 results

L0-MIXED passed Windows admission and six of the eight preliminary predictive checks. On the 135 development validation ships, primary macro-F1 fell from 68.2046% to 63.5893%. Container Ship F1 fell by 10.1201 percentage points despite one additional true positive. The predictive losses occurred on a numerically qualified backend with verified restricted reload. [Frozen protocol](opensarship_compression_protocol.md)

| Windows validation measure | L0-FP32 | L0-MIXED | Paired change |
| --- | ---: | ---: | ---: |
| Macro-F1 | 68.2046% | 63.5893% | −4.615333364501795 pp |
| Balanced accuracy | 64.2991% | 63.3431% | −0.9560439560439615 pp |
| Accuracy | 76.2963% | 71.1111% | −5.1852 pp |
| Unweighted cross-entropy | 0.574496 | 0.648294 | +0.073798 |
| Cargo F1 | 40.0000% | 40.0000% | 0 pp |
| Container Ship F1 | 81.8182% | 71.6981% | −10.120068610634657 pp |

True rows and predicted columns follow Cargo, Bulk Carrier, Container Ship order.

| Primary schedule | Confusion counts |
| --- | --- |
| L0-FP32 | `[[8,17,0],[7,77,0],[0,8,18]]` |
| L0-MIXED | `[[9,14,2],[10,68,6],[1,6,19]]` |

FP32 correctly identified 18 of 26 Container Ships and made 18 Container Ship predictions. Mixed identified 19 of 26 and made 27 such predictions, including two Cargo and six Bulk Carrier false positives. Recall rose from 69.23% to 73.08%. Precision fell from 100% to 70.37%. The two failed criteria were primary macro-F1 and Container Ship F1.

At batch size one, seven mixed predictions changed relative to the primary schedule of 32, 32, 32, 32 and 7. Mixed singleton macro-F1 was 65.3831917164887%. The freshly evaluated FP32 archive reproduced the historical Windows static pilot's FP32 logits bit for bit **within each schedule**, including the seven-row tail. [Predictive procedure](opensarship_mixed_int8_predictive.md)

The mixed archive used **6,187,377 bytes**. The seed-57 Linear-only and static reference archives set an inclusive admission ceiling of **11,414,205 bytes**. Compared with the 24,679,064-byte FP32 checkpoint, mixed saved 18,491,687 bytes, a 74.92863991924492% reduction and a 3.988614884788821× compression ratio. The admission record verified both arithmetic gates, all four standalone fitting smoke paths, native mixed operators, and bit-exact converted versus restricted-reloaded logits at batch sizes 1, 7, 8, 26 and 32. The predictive record refers to those exact archive bytes. [Admission procedure](opensarship_mixed_int8_admission.md)

| Reviewed Windows evidence | SHA-256 |
| --- | --- |
| Admission JSON | `fe40030752c08b4d203e3a3fe38aa8fedb0e7e5744c63d936648804c54d146dc` |
| Admission seal | `c7ff3e5803d89f6fdf97e3a2c8f425ff63521c2a1fd3f2562619abd5dec59d63` |
| L0-MIXED archive | `64a20f344580524c86e611163b80614746e3515ce598fbbd3fda85655aefff54` |
| Predictive JSON | `c13b1774cd95c9d73bae256b37507a0c62ee931b58ad1ff20c0e8304994920cd` |
| Predictive seal | `05f01bb162d27fca97f8db351788a03947a49ab182d5c0b6beaa2f1189a0cd61` |

The evidence covers one matched seed on a reused development split. Five-seed predictive qualification, performance on other scenes, and deployment latency remain open. [All seed-57 candidates](opensarship_int8_seed57_summary.md)
