# Which patch would resolve this particular confusion?

## Motivation

The [sequential CIFAR study](sequential_cifar_report.md) found that the joint categorical readout improved overall utility by 0.00515 over the joint direct readout. F's native patch head beat its shuffled choices by 1.60 correct answers per 1,000 forced reveals. Explicit F alternatives added 0.508 per 1,000 over Uniform, with a seed 95% interval of [−0.048, 1.064]. Those are different contrasts.

Recounting seeds 200–209 gives 500,000 image × checkpoint/mask × seed decisions on 10,000 shared images. F Learned and Uniform disagreed 185,921 times. Learned won 9,709 and lost 9,455. Only 84,080 states had both a correct and an incorrect legal reveal. Of those, 47,680 began wrong and 36,400 began correct. F's leading alternative was the truth in 35,693 of the 47,680 recoverable wrong states with differing outcomes. These subsets use hidden outcomes and are diagnostic only. Reproduce by indexing student_h at NEXT[1:6,2:] with invalid entries masked, comparing each legal result to labels, and summing signs of spatial_F_Learned minus spatial_F_Uniform.

Hypothesis: learning the effect of each region conditional on the true class will make the identity of plausible alternatives useful for selection. The previous selector concatenated r to a global representation and supervised absolute post-reveal correctness. Its features already contained logits, and it lacked a local representation for each candidate region.

## Fixed benchmark and data hygiene

Start with the same five depth-one states per image, after Wait or after one of four first reveals. Force one legal quadrant reveal, then accept the frozen CNN's answer. All options cost 0.010. Preserve class and action ordering from sequential_cifar_student.py. Use the ten existing caches, seeds 200–209, with no student retraining. Verify configuration, split hashes, label order and state indexing. The cache contains global features and logits. Reconstruct visible RGB views from the original images and masks for the local encoder.

Use a fresh, fixed evaluation split within the original 15,000 observer-training images. With default_rng(2031), permute indices within each class in class order, reserving 300 per class for evaluation and 1,200 for fitting. Use the original 5,000 validation images only for model selection. Refit all observers, selectors and normalizers for this study. Previous observer weights and forecasts cannot enter the new fits. These held-out images were used in earlier research, so describe this as internal replication. Keep the previously analyzed official test set as a secondary locked replication after choices are frozen. Report both splits separately. Never include an evaluation image in any new fit. Keep all states from one image together. All variants share splits, caches and optimizer budgets.

## Expected improvement from a reveal

Let h be the current student class, H_j its class after revealing legal patch j, and Y the target. S contains only the current visible evidence and current student outputs. Estimate

    c = P(Y=h | S)
    r_k = P(Y=k | Y≠h,S), k≠h
    L_j = P(H_j≠h | Y=h,S)
    R_jk = P(H_j=k | Y=k,S), k≠h

Here L is the risk of losing a correct answer and R is the probability of recovering each possible alternative. By conditioning on Y, the expected change in correctness minus price is

    Δ_j = (1−c) Σ_{k≠h} r_k R_jk − c L_j − cost_j.

This identity needs no independence assumption. It uses a fixed terminal student. For forced selection choose the legal argmax. For the secondary optional decision, Stop if max Δ ≤ 0, otherwise buy the best patch. Break ties in original action order. Never let the observer return its own preferred class.

## Architecture

1. Fit the previous depth-one F observer as the primary frozen probability source. Repeat with G as secondary, extracting c=π[h] and r from masked softmax. Use the original four-action-region plus Wait targets and the original Stop loss for each. Generate out-of-fold probabilities on the fitting images using three class-stratified folds, then refit on all 12,000 images for validation and evaluation. Reuse each source across all matched comparisons. No gradients from the new selectors enter these observers.
2. Build a small spatial encoder from the CURRENT view, before the candidate reveal. Feed the same 32×32 RGB and visibility mask that the student sees. Use two 3×3 Conv–ReLU–2×2 average-pooling blocks, 32 then 64 channels, yielding an 8×8 feature map. Pool its four 4×4 quadrants independently. Concatenate each local vector with quadrant coordinates, current mask and a 64-dimensional projection of the original observer state (embedding, logits, current class and checkpoint). Project to 64 features u_j. Share weights across quadrants.
3. For each ordered pair of current class h and candidate k, form a 64-dimensional query from learned 16-dimensional class embeddings e_h, e_k and their difference via a two-layer MLP. Use a shared scorer on [u_j, q_hk, u_j ⊙ q_hk] with one hidden layer of 64 ReLU units and a scalar output t_jk. Interpret sigmoid(t_jh) as 1−L_j and sigmoid(t_jk) as R_jk for k≠h. Score all ten candidates before action selection. Compute c and r separately and use them in the explicit sum above. This isolates changing the weights at evaluation. The fitted response model can be shared by F and G.

## Supervision with paired outcomes

For each training state compute b_j = 1[H_j=Y] for every legal reveal from the cached counterfactual outcomes. During training supervise only column Y of the class-conditioned response tensor. Every other class column is unobserved for that image. Never fill it with negative labels. At deployment the true column is unknown and all columns enter via the predicted belief.

    L_abs = mean over legal j of BCEWithLogits(t_jY, b_j)
    L_rank = mean over pairs with b_j=1 and b_l=0 of softplus(t_lY − t_jY)
    L = L_abs + 0.5 L_rank

Use zero ranking loss for states without discordant pairs. Average each loss per state then per image, preserving the frequency of ties. Keep BCE to learn the absolute probability scale. The rank term may affect calibration. Include the BCE-only ablation and report calibrated performance on the optional decision. The learner sees Y only in its loss. Evaluate with and without the ranking term under predeclared settings.

Train 25 epochs with AdamW, lr 0.001, weight decay 0.0001, batch of 64 images × five states. Select by validation mean conditional BCE across all legal patches. Pair initialization of common parameters and minibatch order. Normalize RGB with student training statistics and observer features with fitting-fold statistics, using unit scale for SD below 0.001. Save best epoch, wall time, device, versions, split hashes and predictions.

## Controls and interventions

- Uniform legal choice (exact average), validation-best fixed quadrant per first action, and the prior F Learned and F Uniform concatenation selectors refitted on the new data.
- Spatial direct selector using the same local and global encoder with c and r as inputs, predicting one logit per patch. Use identical BCE and paired ranking supervision on b_j. Match trainable parameter counts within 10% by adjusting hidden width and report counts. This is the main architectural comparator.
- Class-conditioned model with the same trained weights and c under four mixtures. Use the learned r, uniform off-h weights, class frequencies conditional on h among training errors per first action (add-one smoothing), and r exchanged across images within first action, h and validation-defined c quintile. Average 100 exchanges and record singleton rates. Also randomly permute the nine off-h weights within each state 100 times, preserving concentration and c. Use paired random seeds across sources.
- Refit without local evidence by replacing each local vector with the mean of all four, keeping coordinates. Refit without ranking. Cross the two ablations to distinguish spatial information, pairwise training and their interaction. Repeat learned versus uniform and exchanged mixtures within each fit.
- As a diagnostic probe of the benefit of knowing the actual alternative with this response model, replace r by the true class on initially wrong states alone, keeping c fixed. This privileged probe can perform worse than a deployable policy. Label it as a diagnostic, never as an optimal policy or a training target for selection.
- Use a sanity check with two alternatives, two patches, c=0.4, equal L and recovery rows (0.9,0.1), (0.1,0.9). Exchanging alternative weights (0.8,0.2) and (0.2,0.8) must reverse the winner. Verify that with c=1 the selector minimizes damage, and with equal L and class-independent R the mixture cannot change the winner. Perturb covered fine detail while preserving preview block means and check all scores stay fixed.

## Endpoints and decision rules

Primary endpoint: paired gain in post-reveal accuracy per 1,000 forced reveals for the full class-conditioned architecture with F learned weights versus the identical frozen model with F weights exchanged across images within strata. This preserves typical class confusions, certainty and broad class frequency. The learned-versus-uniform contrast connects to the previous study. The comparison with the spatial direct selector measures whether the proposed architecture helps overall.

For each method average over the five states per image, then images per seed. Report the ten paired differences, 95% Student t interval over seeds (9 df) and a 2,000-draw crossed bootstrap resampling seeds and image IDs independently. Resample each image with all states together. Report full-precision source means in JSON. Use a positive lower bound on both intervals for the primary internal result. Require the same direction on the locked replication. Treat other comparisons as exploratory. Predeclare 2 additional correct answers per 1,000 as the proposed practical benchmark and distinguish that target from statistical support.

Claim evidence for the role of class identity only if the primary result is supported and within-state permutation also reduces accuracy with a positive paired lower bound. Claim a practical architectural improvement only if the full model also beats the matched spatial direct selector and the original concatenation selector with positive paired lower bounds. Gains against deliberately corrupted weights alone can reflect fragility. Report whether G reproduces the effect. No hyperparameter changes after evaluation begins.

Report initial-error recovery and initial-correct damage separately, including counts, paired wins and losses, unchanged outcomes, disagreement rates, quadrant distributions, and performance after Wait versus after a reveal. Show all-state results first. For interpretation only, decompose by whether any legal choices yield different correctness and whether the highest alternative equals Y on errors. Report conditional response BCE and Brier on the observed Y column, calibration of predicted post-reveal correctness, predicted versus realized net gains and optional Stop utility. Compare against always stopping and always revealing. For the baseline and each variant report the fraction of states in which changing the alternative weights actually changes the patch.

Save scripts, configurations, per-image scores, results and a Markdown report with the hypothesis_guided_reveal prefix. Include a paired effect plot, a correction-versus-damage plot, and per-candidate patch heatmaps for the lowest-ID beneficial and harmful disagreements between learned and exchanged weights (tie-break by seed then first action, using the first recorded exchange). Show the visible input, c, the top two alternatives, their recovery maps, damage map, selected patches and realized student outcomes. Keep the student caches and earlier studies intact.
