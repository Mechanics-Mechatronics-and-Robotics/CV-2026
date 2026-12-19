# When should a neural classifier stop looking?

## Motivation and hypotheses

[Previous report](stop_doubting_report.md) and [saved forecasts](stop_doubting_results.json). At the original costs M2 reduced exact regret from 0.004941 to 0.000167. Its gain in held-out utility was 0.00527 [0.00387, 0.00667]. Its unnecessary deferral mass was zero. Premature answers still occupied 0.303% of probability mass. M1, the informed direct model, achieved 0.001781 regret. M2 also improved Wait MAE from 0.02554 to 0.01301. The splice controls implicate both the answer readout and jointly learned forecasts.

Test four questions in order.

1. Does assigning confidence from a distribution over ten target classes improve net utility relative to a direct correctness head with equally rich supervision?
2. Does a second decision use the newly observed evidence to select a better action than a plan fixed at the start?
3. Does the controller exploit both further student training and spatial evidence? Does the preferred patch depend on the individual image?
4. Does learning which alternatives are plausible improve where the observer looks next? Does an explicit certainty/alternatives factorization improve on categorical belief?

The primary test is question 1. Questions 2–4 and all robustness tests are secondary. Freeze this protocol before test evaluation. Preserve prior artifacts.

## Data and student

Use the local official CIFAR-10 Python batches under ../ac-models/data/cifar-10-batches-py/ relative to the repository root. The prior cifar_view_check.py shows the batch layout. Use canonical labels only. Form a fixed class-stratified partition of the 50,000 training images using NumPy default_rng(2026), shuffling indices within each class in class order. Per class allocate 3,000 student train, 1,500 observer train and 500 validation. Use the official 10,000 test images once the design is frozen. Save split indices or hashes. Keep every view of an image in the same split and fold. Estimate normalization from student train only.

For each seed 200–209 train one small CNN. Use three blocks of two 3×3 padded convolutions with batch normalization and ReLU followed by 2×2 max pooling, widths 32, 64, 96. Flatten the 4×4 output, linear to 128, ReLU, linear to 10. AdamW, lr 0.001, weight decay 0.0001, batch 128, 20 epochs. Use random horizontal flips before forming views. Save epochs 8 and 20. Use fixed evaluation mode for both. Report student accuracy and Brier by checkpoint and mask size. Share both checkpoints and all views across observer variants within a seed.

Every image starts as an 8×8 area-averaged RGB preview expanded by nearest neighbor to 32×32. A reveal replaces one aligned 16×16 quadrant with the original pixels. Concatenate a binary full-resolution mask as channel four. In training draw the number of revealed quadrants uniformly from 0,1,2 and draw a subset uniformly at that size. No reveal order is encoded. Use unaugmented views in observer training and evaluation. Cache frozen embeddings and logits for every reachable state by (image, checkpoint, mask). A future checkpoint and covered regions are accessible only through an action or for offline targets. Check that perturbing covered fine detail while preserving each 4×4 block mean leaves the visible input and policy identical.

## Two decisions to acquire evidence, followed by a required answer

Initial state is the epoch-8 student with preview only. At each state choose Stop, Wait, TL, TR, BL or BR, breaking equal scores in that order. Stop returns the current student's argmax class h. Wait switches once to the epoch-20 checkpoint on exactly the same visible view, cost 0.015. Each reveal costs 0.010 and runs the current checkpoint on the updated image. Mask invalid actions. Stop is mandatory after two paid actions. The second decision sees the updated state. This includes the option to stop after one acquisition. A later checkpoint represents access to additional training on other images. Its cost is a utility assumption for a delayed prediction.

    U = 1[terminal h = Y] − 0.015 × number of waits − 0.010 × number of reveals

There are 1 + 5 + 10 = 16 distinct reachable states and 1 + 5 + 20 = 26 legal ordered plans including stopping immediately. Verify that reordering the same two actions yields identical terminal inputs, logits and costs. An adaptive controller picks one action at a time using the information then available. Simulate each policy on the same images. Charge every selected action, including actions that spoil a correct answer.

## Architecture and supervision

State S comprises the current 128-dimensional embedding, ten logits, four mask bits, checkpoint bit and one-hot current h. Normalize continuous features using observer training data. Use the same information for every estimator. The state is Markov for the simulator given the visible image and checkpoint. The fixed embedding may discard evidence, so this is an empirical policy comparison.

Use a common MLP with two hidden ReLU layers of width 128. Outputs are a direct correctness logit d, ten class logits z and five continuation scores. Let π = softmax(z), δ = 1[h=Y]. All variants take the same inputs. The observer cannot return its own preferred class.

| Policy | Stop score | Stop training loss |
|---|---|---|
| D | sigmoid(d) | BCE(d, δ) with logits |
| G | π[h] | −log π[Y] |
| F | c = sigmoid(d) | BCE(d, δ) + conditional alternative loss on errors |
| V | π[h] | binary log loss on π[h] and δ |
| J-direct | sigmoid(d) | average of D and G losses |
| J-gather | π[h] | same fitted checkpoint as J-direct |

Use a stable logsumexp over the nine other classes for V. In binary classification the gathered BCE equals class cross-entropy. For ten classes an incorrect verdict identifies only the complement of h. V isolates this weaker supervision. J-direct versus J-gather is the primary comparison. Train one joint Stop network and read both outputs from the exact same weights. D versus G measures the end-to-end alternative with different supervision. V versus G tests the value of knowing which class was correct. All models allocate the same output dimensions. Exclude unused outputs from the loss.

### Factorized belief and the information available to the patch selector

For F, mask z[h] to −∞ before softmax. Set r[h]=0 and normalize the other nine logits. Reconstruct the full distribution p[h]=c and p[k]=(1−c)r[k] for k≠h. For G, p=π, c=π[h] and the same masked softmax gives r. Both can represent the same categorical distribution for a given h.

    L_F = mean_i BCEWithLogits(d_i, δ_i)
          + sum_{i: h_i ≠ Y_i} (−log r_i[Y_i]) / N
        = mean_i (−log p_i[Y_i])

Here N counts all examples in the batch. Index incorrect rows before gathering log probabilities so correct rows never multiply zero by infinity. An all-correct batch has zero alternative loss. Use coefficient 1 and the original equal weighting between Stop and continuation losses. Check normalization and loss equality on mixed, all-correct and all-wrong batches. As a further unit test, set all alternative logits equal. Then L_F equals the direct BCE plus mean(1−δ) log 9, with identical d gradients. D serves as the uniform-alternatives training control. For categorical metrics reconstruct D with r[k]=1/9 off h.

Compare F, G and D end to end with the original continuation heads. F versus G compares parameterizations under full-label supervision. F versus D measures the effect of adding the alternative loss to a shared encoder. In these models any influence on acquisition flows through shared features. A separate controlled experiment below tests the benefit of explicitly providing r to the patch selector.

For the runner-up stress test, reconstruct F's entire p using the original h and gather p at the offered class, exactly as for G. Use the same frozen J-gather continuation as in the original stress test. Report F and G alongside the joint readouts.

### Estimating continuation values without hindsight

At one remaining acquisition, the exact sample target for a valid paid action a is the terminal correctness after a. Fit the five outputs with masked BCE. Subtract the action price at selection. Combine the mean Stop loss and mean valid continuation loss with equal weights. Train on all five depth-one states per observer-training image. Average equally by image and valid action. Use the same training schedule for D, G, F, V and J. A forced terminal state needs no observer.

At the root, the continuation value includes the option to adapt the second decision to the newly observed view. For a fixed downstream policy μ define

    Qμ(S,a) = E[1[h_terminal = Y] − downstream costs | S, first action a] − k(a).

For each possible first action simulate μ at the resulting depth-one state, then record realized terminal correctness and any second action cost. Generate these training targets out of fold using three stratified observer-training folds. For each fold fit the depth-one network on the other two folds and evaluate the held-out fold. Each downstream action is chosen before accessing the held-out label or future view. Never maximize realized correctness across hidden futures to construct training labels. Refit the depth-one network on all observer training images for deployment.

Fit a separate root MLP per variant on the out-of-fold returns. Use the same Stop loss and average squared error on five linear outputs for the downstream return before the first cost. Subtract the first price exactly once at selection. Returns can be negative. Use shared downstream targets for both joint readouts by fitting two sets of five root outputs on the same joint trunk, one set per downstream readout, averaging the two continuation losses. For the primary contrast evaluate the two own-policy rollouts. Additionally cross the root Stop readout and downstream policy in a 2×2 table, always using the root continuation bank corresponding to the downstream policy. This isolates the effect of changing only the current stopping score.

Use AdamW, lr 0.001, weight decay 0.0001, batch 256, 25 epochs, lowest validation combined loss. For validation root targets use the deployed depth-one models and validation images. Pair model initialization for common parameters, fold assignments and minibatch permutations. Use fixed epochs for cross-fitting or select on the separate validation set. Fit normalization inside each fold. State all departures and training time. Keep test labels out of model selection and action selection.

## Comparisons that distinguish active acquisition from extra computation

- Report immediate Stop, Wait only, one random reveal, two random distinct reveals, Wait plus random reveal, and the best fixed plan selected on validation. Average random policies exactly over legal choices.
- Train an open-loop MLP with the same inputs and width as the root, predicting terminal correctness by BCE for all 16 distinct terminal states from the preview. Choose the highest predicted accuracy minus total cost once. Also evaluate a matched open-loop control by committing the joint policy's first action and using this MLP's scores to preselect its best legal suffix before seeing the new evidence, including immediate stopping after the first action. Compare paired utility overall and among images with a paid first action.
- Train a myopic controller using the joint architecture with immediate next-state correctness as root targets. Re-evaluate at depth one. Compare against the learned two-step strategy.
- To test spatial targeting, force the first reveal on every preview, choosing the joint model's highest-scoring reveal. Compare against a random quadrant and the best fixed quadrant on validation, applying the same downstream policy to all. Also shuffle selected quadrants across test images within initial predicted class and validation-defined confidence quintile. Average 100 permutations. Report both immediate accuracy and final utility. Repeat at the second step on identical reached states where a reveal was selected, comparing to uniformly random legal alternatives including the selected patch. Show sample counts and quadrant frequencies.
- For Wait-disabled and reveal-disabled controls recompute downstream legal choices and refit root continuation targets under the restriction. Use identical splits and optimization. Distinguish these from simply masking an output of the original policy.
- Include a validation-tuned maximum-softmax threshold at both depths with a fixed acquisition order. Select order and thresholds on validation over legal two-action sequences and {0,0.05,…,1}². Stop when the threshold is reached.
- Compute the per-image best realized terminal utility with access to all hidden outcomes as a hindsight upper bound. Its gap is a descriptive quantity. The Bayes-optimal policy is unknown here.

## Matched test of alternative hypotheses and patch choice

Use the five depth-one states of every image, once after Wait and once after each possible first reveal. Force one legal reveal and then Stop. All methods see the same states, pay identical costs and use the same frozen student. The target for each available quadrant j is the actual post-reveal correctness of that student. A state after Wait offers four quadrants, and a state after one reveal offers three. This removes selection by each policy's own stopping decisions and avoids confounding the patch score with later planning. Average the five outcomes within each image before aggregating.

**Native heads.** Compare the highest-scoring legal patch from F, G and D using their ordinary depth-one continuation outputs. Include uniform legal choice (exact average), a validation-selected fixed patch per first action, and a shuffled-choice control within first action, current student class and validation-defined student confidence quintile. Average 100 permutations. Also evaluate their own unconstrained sequential rollouts and the existing forced first-reveal test with the same frozen J-gather downstream policy for all selectors.

**Explicit alternative inputs.** For each of F and G freeze the depth-one observer. Train three small matched patch selectors for that source. Inputs are the same visible S, detached source certainty c and a ten-coordinate vector v. Use a 64-unit ReLU hidden layer followed by four logits, paired initialization and batches, the observer optimizer and validation schedule, and mean BCE over legal patches per state. Every training image must receive c and r from its already fitted out-of-fold depth-one observer. Use the deployed depth-one observer for validation and test. The source observer never receives gradients from this selector.

| Selector | v | What it tests |
|---|---|---|
| Uniform | 0 at h, 1/9 elsewhere | Same inputs and certainty with no ranking among alternatives |
| Learned | r | Explicit alternative identities and weights |
| Sorted | Descending nonzero probabilities in rank order, padded by a final zero | Concentration and shape without class identities |

Keep the original logits in S for all three. The experiment tests the added utility of an explicit representation when a selector can already infer alternatives from visible evidence. Use the same valid masks and labels. At test time also perturb only the Learned selector's r in two ways, leaving S and c fixed. First randomly permute the nine off-h entries within each state. Then exchange r between images within first action, h and validation-defined source certainty quintile. Average 100 permutations per intervention with fixed recorded seeds, report singleton rates and fraction of choices changed. Both interventions can create unfamiliar inputs. The separately trained controls provide the main comparison.

**Endpoints for question 4.** Predeclare F Learned minus F Uniform as the main spatial contrast. Also report G Learned minus G Uniform, F Learned minus G Learned, F minus G and F minus D for native heads, and Learned minus Sorted for each source. Use the paired intervals and crossed bootstrap in section 1 below, resampling all views of an image together. Report correct answers gained per 1,000 forced reveals, quadrant distributions, disagreement counts, corrections and spoiled answers. Show results separately after Wait and after a first reveal. On identical states give class log loss, Stop Brier, and conditional alternative top-1 accuracy and log loss among current errors for F, G and uniform. State counts and use stable log probabilities. Never condition action selection on correctness.

Distinguish three findings. Evidence for a useful explicit representation requires a positive paired lower bound over Uniform. Attribute a benefit specifically to alternative identities only if Learned also beats Sorted and within-state permutation reduces accuracy. Claim a factorization advantage over categorical belief only for the corresponding direct F versus G contrast with a positive lower bound. Report uncertainty and mixed findings, including any loss in unconstrained utility. These are exploratory tests. Include a paired effect plot with intervals and the lowest-ID beneficial and harmful disagreements between F Learned and Uniform, showing top alternative classes, patch scores, chosen regions and realized student predictions. Break example ties by seed then first-action order.

## Evaluation and interpretation

1. Primary endpoint is mean paired test utility of J-gather minus J-direct. Report all ten differences and a two-sided 95% Student t interval over seeds (9 df). Count a gain as supported if the lower bound exceeds zero. Report a crossed bootstrap over seeds and shared test-image IDs as a sensitivity check, resampling both axes independently with 2,000 draws. The seed interval conditions on this fixed test set. Report absolute gains per 1,000 images. Give utility, accuracy, mean total cost, fraction stopping at each depth, and frequencies of Wait, reveals and action sequences for all policies.
2. For J-gather, compare against both open-loop policies and the myopic controller. Claim an adaptive second-step benefit only with positive paired lower bounds against the two open-loop controls. Claim image-specific targeting only if both random and shuffled reveal controls are beaten with positive paired lower bounds. Show results against the fixed quadrant. Quantify incremental utility of Wait and reveals separately. Treat secondary intervals as exploratory. If a policy rarely uses an action, report the frequency and restrict claims accordingly.
3. On identical states report Stop Brier, reliability curves, ECE with 15 equal-width bins and accuracy by confidence decile. Include root, all five first-action states weighted equally, and visited states separately. Report per-action predicted versus realized net gains. For every acquisition report wrong→right and right→wrong transitions and costs. On episodes where the joint readouts disagree about stopping, replay the same continuation on each image and report its paired net gain over stopping. Include counts. Per-image outcomes are noisy evidence of value.
4. Repeat prices at 0.5× and 2×, with fixed Stop and depth-one forecasts. Recompute out-of-fold downstream actions and costs for each price. Refit only the linear root continuation outputs on frozen root features for each price, including a matched 1× refit for comparison. Report these as price-specific planning fits. Separately show the frozen-root heuristic using the original return estimates and changing immediate prices only. The latter retains the original expected downstream costs.
5. Stress the class readout by changing only the terminal answer available at the root. For the lowest validation-defined quartile of top-two logit gaps, offer the runner-up class instead of the top class, leaving the visual state and continuation options fixed. For the direct score recompute with the offered one-hot class. For the gathered score index the original distribution at the offered class. Use the same frozen J-gather continuation bank evaluated at the original state and the same J-gather downstream policy for both comparisons. Also report a direct comparator trained on uniformly sampled top-two offers with the same training labels. Measure Brier and utility on affected inputs. Treat this as a distribution shift. No binary complement identity holds for multiclass outputs.
6. Use figures for paired utility by seed, accuracy against acquisition cost, Stop calibration, second actions conditional on first, matched targeting interventions and examples with preview, acquired patches, competing class probabilities and costs. Select examples by a predeclared rule such as lowest test ID in each of four categories (successful early stop, helpful wait, helpful reveal, harmful acquisition). Include failures when available.
7. Save CPU-runnable scripts, configuration, split hashes, per-seed and per-image results, figures, package versions and a Markdown report under research/answer_uncertainty/ with the sequential_cifar prefix. Include reproducible commands, cache format and peak storage. A pipeline smoke test on a training-only subset may precede the ten-seed run. Freeze all choices before scoring the official test set.

Interpret each outcome independently. Better class forecasts can coexist with poor continuation estimates. A policy that waits on almost every image may exploit a stronger checkpoint while learning little about adaptive timing. A targeted reveal advantage under the matched interventions is stronger evidence of image-specific information acquisition than a high final accuracy alone.
