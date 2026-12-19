## Question

Can a trial-end eligibility trace train the readout of Hardy's recurrent network to produce a single tap using a score for the whole waveform? How do unpaired and paired TRACE compare with FORCE at the same number of weight updates?

## What I kept from Hardy's demo

I used Hardy's 200-neuron MATLAB CPU demo as the starting point. In Phase 1, I recorded the untrained network's clean response to a go cue, then trained the recurrent weights over 15 noisy trials to replay that activity. In Phase 2, I froze the recurrent weights and saved a new clean run for all three readouts to train on. All three also started with the same readout weights.

The model has two different targets. The recurrent target is the reference firing rate of each neuron over time. The readout target is a separate Gaussian tap with its peak at step 675. This is a one-tap, fixed-speed task, not a replication of the paper's temporal scaling results.

## How the readouts learned

- **FORCE:** I adapted Hardy's recursive least-squares readout update to replay the saved activity. FORCE uses the signed output error at each scoring step.
- **Unpaired TRACE:** I adapted the trial-end eligibility-trace idea from Xie and Seung (2004) to a continuous readout. I added a Gaussian nudge to the readout at each scoring step (SD = 0.02). Each weight's trace is the sum of its neuron's activity times the nudge across the scoring window. The score is the clean MSE plus the expected noise contribution, minus the nudged MSE.
- **Paired TRACE:** I used the same nudge in opposite directions and took half the difference between the negative- and positive-nudge MSEs. This cancels the squared-noise term. For both TRACE versions, I multiplied the score by the eligibility trace and learning rate to update the weights once per trial.

## Comparison and test

I swept integer learning rates from 1 to 25 and picked 7 because it gave the lowest unpaired TRACE MSE at 5,010 updates. I used the same rate and nudge sequence for both TRACE versions. FORCE made 501 updates per pass for 10 passes. TRACE made one update per trial, so I compared the methods at TRACE trial 5,010. This matches weight updates, not score evaluations: paired TRACE scores two waveforms per update.

I evaluated the frozen readouts on 10 new starting states at the original cue timing and at a cue 100 steps earlier. I measured waveform MSE and absolute error in the tap's peak time. I also continued both TRACE runs to 10,000 updates to compare their learning curves.
