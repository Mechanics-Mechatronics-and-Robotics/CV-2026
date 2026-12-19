# When should a neural classifier stop looking? — experiment report

**Run status:** 10 of 10 requested student seeds completed. Canonical CIFAR-10 test split.

Completed seeds 200, 201, 202, 203, 204, 205, 206, 207, 208, 209. 10,000 evaluation images per seed.

## Protocol

A two-checkpoint CNN sees an area-pooled preview and a binary mask. Each reveal supplies one full-resolution quadrant. The controller can switch to the later checkpoint once and take at most two paid actions. It must ultimately accept the student's class. All observers share the same CNN and cached views within each seed. The primary comparison is the two readouts of the joint observer. Depth-one policies were cross-fitted over image-level folds to create root targets, using only observable inputs to choose actions. The three explicit alternative selectors are trained on detached out-of-fold predictions. The matched spatial test forces exactly one legal reveal. An initial implementation clamped scaling of dormant ReLU features to 1e−5. On seed 201 validation one unit with zero training variance produced an activation 16,494 standard units high. The implementation was corrected to use unit scale for training standard deviations below 0.001, and all observer fits were restarted on the same cached students. The correction was motivated by validation behavior and applied uniformly.

See [specification](sequential_cifar_spec.md).

Student split sizes [30000, 15000, 5000, 10000]. Checkpoints [8, 20]. Student device mps, observer device cpu. Observer epochs 25, 100 perturbation draws. Student times total 42.6 minutes. Observer times total 34.7 minutes.

Image-split SHA-256 hashes (student, observer, validation)

- `a16d6813029e7ed73c85fee644580b6d87f173b8416add33b4a4bf074f12645d`
- `1d9889a9454ffa6ce2491d31b90ad5a5b3562ab96d00d8506b4f1ab6e446ce74`
- `deb322ce4619d4978e670dab85b4e6cdaceeee82750b0f975f401fafe1ca1d55`

Package versions python 3.9.6, torch 2.8.0, numpy 1.26.4, scipy 1.11.4, matplotlib 3.9.4.

Reproduction from the root of the repository

```sh
python3 -B research/answer_uncertainty/sequential_cifar_student.py --device mps
python3 -B research/answer_uncertainty/sequential_cifar_observer.py
python3 -B research/answer_uncertainty/summarize_sequential_cifar.py
```

Student caches store float32 embeddings and logits in NumPy archives, shape (image,16,138). The student training groups are balanced-sized batches of 127 or 128 from each shuffled 30,000-image epoch. The direct runner-up comparator uses both top-two offers per training image, giving equal weight to either offered class. For the terminal-only baselines, the saved representative legal action order is determined by the enumeration of equivalent plans, which share identical terminal outcomes and total costs. Per-seed result archives hold trajectory utility, costs, answer correctness, actions, alternative vectors and patch scores per image. Current cache storage 2.47 GiB, result storage 0.13 GiB. The caches are reproducible from canonical data.

## 1. Student checkpoints

| Epoch | Revealed quadrants | Accuracy | Mean classwise Brier |
|---:|---:|---:|---:|
| 8 | 0 | 0.6501 | 0.0471 |
| 8 | 1 | 0.6738 | 0.0442 |
| 8 | 2 | 0.6936 | 0.0417 |
| 20 | 0 | 0.6848 | 0.0442 |
| 20 | 1 | 0.7093 | 0.0409 |

## 2. Sequential policy utility

| Policy | Utility [95% t interval] | Accuracy | Mean cost | Stop / one / two acquisitions | Wait | Reveal |
|---|---:|---:|---:|---|---:|---:|
| D | 0.7012 [0.6983, 0.7041] | 0.7149 | 0.0136 | 0.275 / 0.275 / 0.450 | 0.3779 | 0.6782 |
| G | 0.7007 [0.6971, 0.7042] | 0.7121 | 0.0114 | 0.354 / 0.292 / 0.354 | 0.2863 | 0.5857 |
| F | 0.6973 [0.6949, 0.6997] | 0.7115 | 0.0142 | 0.268 / 0.246 / 0.486 | 0.4033 | 0.6731 |
| V | 0.7009 [0.6971, 0.7047] | 0.7125 | 0.0116 | 0.352 / 0.283 / 0.365 | 0.2944 | 0.5900 |
| J-direct | 0.6978 [0.6945, 0.7011] | 0.7126 | 0.0149 | 0.213 / 0.290 / 0.496 | 0.4093 | 0.7224 |
| J-gather | 0.7029 [0.6996, 0.7062] | 0.7152 | 0.0123 | 0.320 / 0.283 / 0.397 | 0.3059 | 0.6270 |
| J-direct/J-gather | 0.6999 [0.6967, 0.7031] | 0.7136 | 0.0137 | 0.210 / 0.374 / 0.416 | 0.3359 | 0.7226 |
| J-gather/J-direct | 0.7009 [0.6974, 0.7043] | 0.7138 | 0.0130 | 0.321 / 0.241 / 0.437 | 0.3615 | 0.6246 |
| no_wait | 0.6887 [0.6851, 0.6922] | 0.6987 | 0.0100 | 0.352 / 0.297 / 0.351 | 0.0000 | 0.6477 |
| no_reveal | 0.6873 [0.6842, 0.6904] | 0.6943 | 0.0070 | 0.530 / 0.470 / 0.000 | 0.4696 | 0.0000 |
| myopic | 0.7023 [0.6994, 0.7053] | 0.7138 | 0.0115 | 0.362 / 0.286 / 0.352 | 0.3140 | 0.5575 |
| open_loop | 0.6993 [0.6954, 0.7032] | 0.7150 | 0.0157 | 0.283 / 0.083 / 0.634 | 0.4360 | 0.7067 |
| matched_open | 0.7007 [0.6971, 0.7043] | 0.7144 | 0.0137 | 0.320 / 0.166 / 0.513 | 0.3592 | 0.6577 |
| stop | 0.6501 [0.6433, 0.6569] | 0.6501 | 0.0000 | — | — | — |
| wait | 0.6698 [0.6634, 0.6762] | 0.6848 | 0.0150 | — | — | — |
| random_one | 0.6638 [0.6582, 0.6695] | 0.6738 | 0.0100 | — | — | — |
| random_two | 0.6736 [0.6685, 0.6787] | 0.6936 | 0.0200 | — | — | — |
| wait_random | 0.6843 [0.6788, 0.6897] | 0.7093 | 0.0250 | — | — | — |
| best_fixed | 0.6859 [0.6785, 0.6932] | 0.7099 | 0.0240 | 0.000 / 0.000 / 1.000 | 0.8000 | 1.0000 |
| hindsight | 0.8811 [0.8778, 0.8844] | 0.8844 | 0.0033 | 0.766 / 0.179 / 0.055 | 0.0813 | 0.1807 |
| max_softmax | 0.6986 [0.6931, 0.7041] | 0.7125 | 0.0139 | 0.334 / 0.199 / 0.467 | 0.5171 | 0.6163 |

The hindsight policy selects from all realized terminal outcomes. Its utility is a per-image upper bound. The other policies use visible evidence and frozen predictions. Random baselines average uniformly over legal choices. The t interval uses independent student/observer seed means on a shared test set. The crossed bootstrap resamples seeds and image IDs independently.

| Paired contrast | Mean [95% t interval] | Crossed bootstrap 95% | Gain per 1,000 images |
|---|---:|---:|---:|
| J-gather − J-direct | 0.0052 [0.0022, 0.0081] | [0.0013, 0.0087] | 5.15 |
| F − G | -0.0034 [-0.0061, -0.0006] | [-0.0069, 0.0003] | -3.36 |
| F − D | -0.0039 [-0.0059, -0.0019] | [-0.0071, -0.0009] | -3.92 |
| G − V | -0.0002 [-0.0027, 0.0023] | [-0.0033, 0.0030] | -0.23 |
| D − G | 0.0006 [-0.0019, 0.0030] | [-0.0030, 0.0040] | 0.56 |
| J-gather − open_loop | 0.0036 [0.0013, 0.0059] | [0.0000, 0.0072] | 3.63 |
| J-gather − matched_open | 0.0022 [0.0002, 0.0043] | [-0.0005, 0.0049] | 2.23 |
| J-gather − myopic | 0.0006 [-0.0007, 0.0019] | [-0.0019, 0.0031] | 0.58 |
| J-gather − no_wait | 0.0143 [0.0090, 0.0195] | [0.0090, 0.0195] | 14.26 |
| J-gather − no_reveal | 0.0157 [0.0125, 0.0189] | [0.0118, 0.0198] | 15.65 |
| J-gather − max_softmax | 0.0043 [-0.0005, 0.0091] | [-0.0003, 0.0097] | 4.31 |
| J-direct/J-gather − J-gather | -0.0030 [-0.0044, -0.0017] | [-0.0047, -0.0014] | -3.02 |
| J-gather/J-direct − J-direct | 0.0031 [0.0018, 0.0043] | [0.0013, 0.0048] | 3.09 |

Matched open-loop contrast among the 67,958 episodes with a paid first action: 0.0032 [0.0003, 0.0062].

| Seed | J-direct utility | J-gather utility | Difference | F utility | G utility |
|---:|---:|---:|---:|---:|---:|
| 200 | 0.6975 | 0.7048 | 0.0072 | 0.6997 | 0.7087 |
| 201 | 0.6997 | 0.7027 | 0.0030 | 0.7003 | 0.7046 |
| 202 | 0.6978 | 0.7105 | 0.0127 | 0.6990 | 0.7014 |
| 203 | 0.6892 | 0.6961 | 0.0070 | 0.6923 | 0.6903 |
| 204 | 0.7041 | 0.7020 | -0.0021 | 0.6981 | 0.7048 |
| 205 | 0.6954 | 0.7037 | 0.0083 | 0.6962 | 0.7014 |
| 206 | 0.7027 | 0.7038 | 0.0011 | 0.7001 | 0.7002 |
| 207 | 0.7005 | 0.7053 | 0.0049 | 0.7001 | 0.6975 |
| 208 | 0.6919 | 0.6947 | 0.0028 | 0.6909 | 0.6978 |
| 209 | 0.6991 | 0.7057 | 0.0067 | 0.6965 | 0.7000 |

![Paired policy outcomes](sequential_cifar_utility.png)

### Realized action transitions

| Model | Depth | Action | Count | Corrected | Spoiled |
|---|---:|---|---:|---:|---:|
| D | 1 | Wait | 13,104 | 2,305 | 1,089 |
| D | 1 | TL | 10,835 | 626 | 353 |
| D | 1 | TR | 14,620 | 911 | 531 |
| D | 1 | BL | 17,008 | 1,325 | 630 |
| D | 1 | BR | 16,958 | 1,303 | 606 |
| D | 2 | Wait | 24,686 | 5,257 | 2,827 |
| D | 2 | TL | 5,031 | 397 | 230 |
| D | 2 | TR | 3,094 | 254 | 133 |
| D | 2 | BL | 7,207 | 612 | 332 |
| D | 2 | BR | 5,024 | 454 | 235 |
| G | 1 | Wait | 12,498 | 2,120 | 1,209 |
| G | 1 | TL | 12,058 | 826 | 455 |
| G | 1 | TR | 12,176 | 959 | 513 |
| G | 1 | BL | 15,371 | 1,424 | 670 |
| G | 1 | BR | 12,462 | 1,107 | 515 |
| G | 2 | Wait | 16,131 | 4,010 | 1,880 |
| G | 2 | TL | 4,897 | 429 | 248 |
| G | 2 | TR | 3,696 | 337 | 185 |
| G | 2 | BL | 4,940 | 578 | 236 |
| G | 2 | BR | 5,695 | 628 | 307 |
| F | 1 | Wait | 17,125 | 2,457 | 1,472 |
| F | 1 | TL | 12,457 | 735 | 392 |
| F | 1 | TR | 9,772 | 645 | 347 |
| F | 1 | BL | 13,172 | 997 | 500 |
| F | 1 | BR | 20,649 | 1,520 | 747 |
| F | 2 | Wait | 23,210 | 5,019 | 2,603 |
| F | 2 | TL | 5,412 | 418 | 235 |
| F | 2 | TR | 4,514 | 309 | 187 |
| F | 2 | BL | 9,936 | 801 | 440 |
| F | 2 | BR | 5,539 | 455 | 292 |
| V | 1 | Wait | 12,488 | 2,016 | 1,138 |
| V | 1 | TL | 11,902 | 788 | 457 |
| V | 1 | TR | 11,852 | 932 | 547 |
| V | 1 | BL | 11,825 | 1,077 | 491 |
| V | 1 | BR | 16,729 | 1,536 | 724 |
| V | 2 | Wait | 16,955 | 4,211 | 1,927 |
| V | 2 | TL | 4,429 | 362 | 226 |
| V | 2 | TR | 3,641 | 336 | 172 |
| V | 2 | BL | 5,492 | 588 | 262 |
| V | 2 | BR | 5,964 | 628 | 289 |
| J-direct | 1 | Wait | 17,600 | 2,536 | 1,433 |
| J-direct | 1 | TL | 17,208 | 1,011 | 549 |
| J-direct | 1 | TR | 15,329 | 892 | 488 |
| J-direct | 1 | BL | 13,338 | 941 | 447 |
| J-direct | 1 | BR | 15,179 | 1,170 | 568 |
| J-direct | 2 | Wait | 23,329 | 4,871 | 2,578 |
| J-direct | 2 | TL | 5,225 | 348 | 215 |
| J-direct | 2 | TR | 4,225 | 319 | 203 |
| J-direct | 2 | BL | 8,775 | 758 | 419 |
| J-direct | 2 | BR | 8,075 | 680 | 370 |
| J-gather | 1 | Wait | 11,906 | 1,985 | 1,024 |
| J-gather | 1 | TL | 15,367 | 1,088 | 650 |
| J-gather | 1 | TR | 11,051 | 804 | 377 |
| J-gather | 1 | BL | 14,122 | 1,230 | 545 |
| J-gather | 1 | BR | 15,512 | 1,342 | 581 |
| J-gather | 2 | Wait | 18,679 | 4,583 | 2,125 |
| J-gather | 2 | TL | 4,150 | 290 | 178 |
| J-gather | 2 | TR | 4,217 | 294 | 169 |
| J-gather | 2 | BL | 6,593 | 622 | 325 |
| J-gather | 2 | BR | 6,022 | 559 | 310 |

![Action sequences](sequential_cifar_sequences.png)

## 3. Spatial targeting and alternative hypotheses

| Selector | Matched accuracy [95% t interval] | After Wait | After reveal | Corrections | Spoiled |
|---|---:|---:|---:|---:|---:|
| random | 0.6967 [0.6922, 0.7013] | 0.7093 | 0.6936 | — | — |
| fixed | 0.6990 [0.6946, 0.7034] | 0.7118 | 0.6958 | — | — |
| D_native | 0.7005 [0.6960, 0.7050] | 0.7129 | 0.6974 | 27973 | 15734 |
| D_native_shuffled | 0.6986 [0.6940, 0.7032] | 0.7112 | 0.6955 | — | — |
| G_native | 0.6996 [0.6951, 0.7041] | 0.7122 | 0.6965 | 27512 | 15722 |
| G_native_shuffled | 0.6980 [0.6935, 0.7024] | 0.7108 | 0.6948 | — | — |
| F_native | 0.7000 [0.6960, 0.7041] | 0.7130 | 0.6968 | 27616 | 15611 |
| F_native_shuffled | 0.6984 [0.6940, 0.7029] | 0.7111 | 0.6953 | — | — |
| F_Uniform | 0.7005 [0.6959, 0.7050] | 0.7130 | 0.6974 | 27799 | 15572 |
| F_Learned | 0.7010 [0.6966, 0.7054] | 0.7132 | 0.6980 | 27934 | 15453 |
| F_Learned_permuted | 0.7008 [0.6965, 0.7051] | 0.7130 | 0.6977 | — | — |
| F_Learned_exchanged | 0.7008 [0.6965, 0.7052] | 0.7130 | 0.6978 | — | — |
| F_Sorted | 0.7003 [0.6961, 0.7045] | 0.7130 | 0.6971 | 27797 | 15664 |
| G_Uniform | 0.7008 [0.6965, 0.7050] | 0.7143 | 0.6974 | 27891 | 15519 |
| G_Learned | 0.7008 [0.6965, 0.7050] | 0.7136 | 0.6975 | 27954 | 15595 |
| G_Learned_permuted | 0.7005 [0.6966, 0.7045] | 0.7132 | 0.6974 | — | — |
| G_Learned_exchanged | 0.7006 [0.6966, 0.7047] | 0.7134 | 0.6974 | — | — |
| G_Sorted | 0.7005 [0.6961, 0.7049] | 0.7143 | 0.6970 | 27890 | 15661 |

| Paired spatial contrast | Accuracy difference [95% t interval] | Crossed bootstrap 95% | Extra correct / 1,000 reveals |
|---|---:|---:|---:|
| F_Learned − F_Uniform | 0.0005080 [-0.0000483, 0.0010643] | [-0.0004541, 0.0014140] | 0.51 |
| G_Learned − G_Uniform | -0.0000260 [-0.0004452, 0.0003932] | [-0.0008140, 0.0008140] | -0.03 |
| F_Learned − G_Learned | 0.0002440 [-0.0003467, 0.0008347] | [-0.0008005, 0.0012785] | 0.24 |
| F_native − G_native | 0.0004300 [-0.0004082, 0.0012682] | [-0.0007681, 0.0016421] | 0.43 |
| F_native − D_native | -0.0004680 [-0.0013396, 0.0004036] | [-0.0016601, 0.0008421] | -0.47 |
| F_Learned − F_Sorted | 0.0006960 [-0.0000004, 0.0013924] | [-0.0002641, 0.0016480] | 0.70 |
| G_Learned − G_Sorted | 0.0002600 [-0.0002857, 0.0008057] | [-0.0006421, 0.0011681] | 0.26 |
| F_Learned − F_Learned_permuted | 0.0001952 [-0.0000495, 0.0004398] | [-0.0002712, 0.0006425] | 0.20 |
| G_Learned − G_Learned_permuted | 0.0002176 [-0.0000970, 0.0005323] | [-0.0002116, 0.0006413] | 0.22 |
| F_Learned − F_Learned_exchanged | 0.0001700 [-0.0000574, 0.0003974] | [-0.0002412, 0.0005483] | 0.17 |
| G_Learned − G_Learned_exchanged | 0.0001088 [-0.0000803, 0.0002979] | [-0.0002451, 0.0004280] | 0.11 |
| F_native − random | 0.0033163 [0.0024447, 0.0041879] | [0.0021021, 0.0044215] | 3.32 |
| F_native − F_native_shuffled | 0.0016026 [0.0009786, 0.0022265] | [0.0006688, 0.0024709] | 1.60 |

Every spatial method sees the same five first-action states per image before one final reveal. The common unit of resampling is an original image. All methods pay the same final reveal cost. The shuffled-condition inputs may be out of distribution.

| Selector | TL / TR / BL / BR fractions | Choices different from own uniform control |
|---|---|---:|
| D_native | 0.275 / 0.189 / 0.317 / 0.219 | — |
| G_native | 0.266 / 0.228 / 0.252 / 0.255 | 292779 |
| F_native | 0.241 / 0.201 / 0.338 / 0.220 | 290308 |
| F_Uniform | 0.250 / 0.203 / 0.239 / 0.307 | 0 |
| F_Learned | 0.280 / 0.197 / 0.235 / 0.288 | 185921 |
| F_Sorted | 0.239 / 0.220 / 0.237 / 0.303 | 164892 |
| G_Uniform | 0.217 / 0.223 / 0.295 / 0.265 | 0 |
| G_Learned | 0.235 / 0.211 / 0.296 / 0.258 | 145867 |
| G_Sorted | 0.226 / 0.214 / 0.272 / 0.288 | 132328 |

| Perturbation | Fraction changed | Singleton rate |
|---|---:|---:|
| F_Learned_permuted | 0.1737 | 0.0000 |
| F_Learned_exchanged | 0.1244 | 0.0000 |
| G_Learned_permuted | 0.1387 | 0.0000 |
| G_Learned_exchanged | 0.0977 | 0.0000 |

![Alternative-hypothesis effects](sequential_cifar_spatial.png)

### Forced first reveal and shared second-decision policy

| Selector | Immediate accuracy | Final utility [95% t interval] |
|---|---:|---:|
| J | 0.6759 | 0.7001 [0.6963, 0.7039] |
| J_shuffled | 0.6745 | 0.6995 [0.6959, 0.7030] |
| D | 0.6765 | 0.7013 [0.6977, 0.7049] |
| D_shuffled | 0.6750 | 0.6996 [0.6967, 0.7026] |
| F | 0.6755 | 0.6993 [0.6963, 0.7024] |
| F_shuffled | 0.6748 | 0.6997 [0.6966, 0.7028] |
| G | 0.6744 | 0.6996 [0.6968, 0.7024] |
| G_shuffled | 0.6744 | 0.6993 [0.6964, 0.7022] |
| random | 0.6738 | 0.6990 [0.6958, 0.7022] |
| fixed | 0.6751 | 0.7010 [0.6977, 0.7043] |

| First reveal contrast | Difference [95% t interval] | Crossed bootstrap 95% | Gain / 1,000 images |
|---|---:|---:|---:|
| J − random | 0.0011 [-0.0014, 0.0036] | [-0.0015, 0.0038] | 1.11 |
| J − J_shuffled | 0.0006 [-0.0015, 0.0028] | [-0.0018, 0.0031] | 0.63 |
| J − fixed | -0.0009 [-0.0050, 0.0032] | [-0.0051, 0.0033] | -0.91 |
| F − G | -0.0003 [-0.0020, 0.0015] | [-0.0031, 0.0024] | -0.26 |
| F − F_shuffled | -0.0004 [-0.0018, 0.0011] | [-0.0024, 0.0018] | -0.37 |

Among 20,982 actually reached second-reveal states, J-gather accuracy 0.6255, uniform legal reveal 0.6209 (equal-weight seed means with nonempty subsets).

## 4. Calibration and alternative belief quality

| Model | Root Brier | Depth Brier | Visited Brier | Root ECE | Depth ECE | Visited ECE | Class NLL | Alternative NLL | Alternative top-1 | Error states |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D | 0.1734 | 0.1627 | 0.1664 | 0.0292 | 0.0266 | 0.0319 | 1.1984 | 2.1972 | 0.0852 | 161,982 |
| G | 0.1637 | 0.1561 | 0.1601 | 0.0240 | 0.0238 | 0.0302 | 0.8665 | 1.2241 | 0.5516 | 161,982 |
| F | 0.1734 | 0.1630 | 0.1668 | 0.0274 | 0.0234 | 0.0310 | 0.8875 | 1.2375 | 0.5460 | 161,982 |
| V | 0.1647 | 0.1571 | 0.1606 | 0.0212 | 0.0195 | 0.0261 | 0.9087 | 1.3484 | 0.5291 | 161,982 |
| J-direct | 0.1724 | 0.1627 | 0.1653 | 0.0259 | 0.0242 | 0.0294 | 0.8831 | 1.2255 | 0.5520 | 161,982 |
| J-gather | 0.1640 | 0.1565 | 0.1604 | 0.0254 | 0.0191 | 0.0274 | 0.8678 | 1.2255 | 0.5520 | 161,982 |

![Stop calibration](sequential_cifar_calibration.png)

Alternative NLL and top-1 condition on current errors. D assigns the uniform distribution to off-class labels. The uniform baseline's top-1 uses deterministic class-order tie breaking.

| Model | Root accuracy by confidence decile (low to high) |
|---|---|
| D | 0.246 / 0.372 / 0.459 / 0.541 / 0.619 / 0.706 / 0.784 / 0.860 / 0.934 / 0.980 |
| G | 0.207 / 0.347 / 0.434 / 0.534 / 0.623 / 0.728 / 0.808 / 0.888 / 0.944 / 0.987 |
| F | 0.251 / 0.369 / 0.459 / 0.545 / 0.620 / 0.694 / 0.785 / 0.863 / 0.933 / 0.982 |
| V | 0.216 / 0.344 / 0.440 / 0.538 / 0.622 / 0.718 / 0.808 / 0.885 / 0.945 / 0.986 |
| J-direct | 0.252 / 0.372 / 0.454 / 0.530 / 0.617 / 0.702 / 0.786 / 0.868 / 0.936 / 0.982 |
| J-gather | 0.208 / 0.347 / 0.435 / 0.530 / 0.627 / 0.725 / 0.810 / 0.884 / 0.946 / 0.987 |

| Model | Predicted net gains (Wait, TL, TR, BL, BR) | Realized gains |
|---|---|---|
| D | 0.0431 / 0.0432 / 0.0487 / 0.0512 / 0.0513 | 0.0418 / 0.0472 / 0.0468 / 0.0522 / 0.0500 |
| G | 0.0415 / 0.0436 / 0.0425 / 0.0485 / 0.0418 | 0.0418 / 0.0460 / 0.0461 / 0.0523 / 0.0504 |
| F | 0.0397 / 0.0334 / 0.0271 / 0.0357 / 0.0487 | 0.0413 / 0.0455 / 0.0464 / 0.0506 / 0.0483 |
| V | 0.0336 / 0.0417 / 0.0411 / 0.0371 / 0.0485 | 0.0424 / 0.0459 / 0.0467 / 0.0520 / 0.0501 |
| J-direct | 0.0507 / 0.0504 / 0.0494 / 0.0421 / 0.0485 | 0.0402 / 0.0450 / 0.0457 / 0.0504 / 0.0487 |
| J-gather | 0.0393 / 0.0477 / 0.0391 / 0.0399 / 0.0464 | 0.0405 / 0.0460 / 0.0463 / 0.0522 / 0.0510 |

| Same continuation on joint disagreement states | Count | Mean realized net gain over stopping |
|---|---:|---:|
| direct_stops | 5,031 | 0.0334 |
| gather_stops | 16,030 | -0.0084 |

## 5. Offered runner-up and cost changes

| Observer | Affected inputs (total) | Brier | Utility |
|---|---:|---:|---:|
| J-direct | 24,680 | 0.2289 | 0.5114 |
| J-gather | 24,680 | 0.1927 | 0.5265 |
| F | 24,680 | 0.2007 | 0.5264 |
| G | 24,680 | 0.1927 | 0.5250 |
| direct_top_two | 24,680 | 0.1987 | 0.5236 |

The image and later options are held fixed. The offered class is the student runner-up on low top-two logit-gap cases. F and G are evaluated by indexing their original full distribution. All models share the same continuation bank.

| Model | Scale | Frozen root utility | Refit linear root utility | Refit accuracy | Refit cost |
|---|---:|---:|---:|---:|---:|
| D | 0.5 | 0.7079 | 0.7076 | 0.7149 | 0.0073 |
| D | 1.0 | 0.7012 | 0.7007 | 0.7145 | 0.0138 |
| D | 2.0 | 0.6881 | 0.6882 | 0.7130 | 0.0247 |
| G | 0.5 | 0.7071 | 0.7085 | 0.7142 | 0.0056 |
| G | 1.0 | 0.7007 | 0.7023 | 0.7130 | 0.0107 |
| G | 2.0 | 0.6898 | 0.6934 | 0.7129 | 0.0195 |
| F | 0.5 | 0.7051 | 0.7056 | 0.7129 | 0.0073 |
| F | 1.0 | 0.6973 | 0.6980 | 0.7117 | 0.0137 |
| F | 2.0 | 0.6841 | 0.6849 | 0.7093 | 0.0244 |
| V | 0.5 | 0.7072 | 0.7078 | 0.7138 | 0.0060 |
| V | 1.0 | 0.7009 | 0.7017 | 0.7129 | 0.0113 |
| V | 2.0 | 0.6900 | 0.6920 | 0.7122 | 0.0202 |
| J-direct | 0.5 | 0.7058 | 0.7046 | 0.7118 | 0.0073 |
| J-direct | 1.0 | 0.6978 | 0.6974 | 0.7111 | 0.0137 |
| J-direct | 2.0 | 0.6846 | 0.6855 | 0.7097 | 0.0242 |
| J-gather | 0.5 | 0.7092 | 0.7090 | 0.7151 | 0.0061 |
| J-gather | 1.0 | 0.7029 | 0.7025 | 0.7141 | 0.0115 |
| J-gather | 2.0 | 0.6915 | 0.6926 | 0.7132 | 0.0207 |

The price-specific linear fits use the frozen root representation and least squares on cross-fitted return targets. The frozen-root policy changes the immediate prices but retains the original estimates of future costs.

![Accuracy and acquisition costs](sequential_cifar_cost.png)

## 6. Interpretation

**Categorical readout.** J-gather minus J-direct is 0.0052 [0.0022, 0.0081]. The primary interval supports a utility benefit.

The readout improves utility on 9 of 10 seeds. The gain decomposes into 2.57 additional correct predictions per thousand images plus 2.58 utility units saved in acquisition costs per thousand images. Root Brier falls from 0.1724 to 0.1640. J-gather stops without acquisition on 32.0% of images, versus 21.3% for J-direct. The crossed root-readout experiments also show a gain when downstream policy and its root continuation bank are held fixed. This supports the stopping readout as a contributor to the utility difference.

**Adaptive decisions.** J-gather gains 0.0036 over open-loop and 0.0022 over matched open-loop. Both specified lower bounds are positive.

The crossed bootstrap is a stricter sensitivity check over the shared set of images. Inspect its interval for matched open-loop in the comparison table. The fitted myopic root policy has similar utility. Thus the evidence for planning beyond one acquisition is weaker than the evidence for the categorical stopping readout. Restricting either Wait or Reveal reduces utility, indicating that the combination of later training and spatial observations matters in this simulator.

**Image-specific targeting.** The forced first reveal gains 0.0011 over random and 0.0006 over shuffled choices. The two required lower bounds do not jointly establish image-specific targeting.

**Alternative hypotheses.** F Learned minus F Uniform is 0.508 [-0.048, 1.064] additional correct answers per thousand forced reveals. The interval has no established positive lower bound. The selector already observes student logits, so alternative probabilities may supply redundant information.

On wrong-answer states the F observer predicts the true alternative as its most likely alternative in 54.6% of cases and has conditional log loss 1.237, versus 2.197 with uniform probabilities. Learning alternative classes is feasible in this setting. The paired acquisition result is much smaller than this descriptive belief-quality gain. Individual beneficial and harmful examples demonstrate why selecting a region based on alternatives can have mixed consequences.

Learned minus Sorted gives 0.0007, and Learned minus the within-state permutation gives 0.0002. The combined controls leave the identity-specific claim unresolved.

F minus G end-to-end utility is -0.0034 [-0.0061, -0.0006]. The seed-level interval favors G, although the crossed bootstrap includes zero. The simpler categorical parameterization has better current-certainty Brier here.

The student is frozen and Wait accesses a previously trained checkpoint. All observers use a finite two-acquisition horizon. The matched selectors assess decision-making using offline image counterfactuals. Secondary comparisons are exploratory.

## 7. Representative test examples

![Selected image examples](sequential_cifar_examples.png)

![Matched learned and uniform alternative disagreements](sequential_cifar_alternative_examples.png)

Examples use the lowest test image ID for each category, breaking ties by seed and first-action order. For the matched alternative examples both selectors saw the same starting view. The illustrated probabilities are conditional on the student being wrong. Scores are predicted probabilities of correctness after a legal reveal.

