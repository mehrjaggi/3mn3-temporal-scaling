# What is the CPU demo and why am I using it
Hardy's CPU demo is a smaller MATLAB example of the recurrent network from the paper. It runs on a CPU and uses 200 recurrent neurons to produce one tap after a go cue. While the paper looks at how a sequence of taps can be produced at different speeds, I'm using the demo's single-tap task at one speed.

This version already has a working baseline, and separates recurrent training from readout training. So, I can keep the trained recurrent network, the cue, and the target tap the same, and change how the readout weights learn. I can thus focus on implementing and testing an eligibility-trace learning rule before adding the complexity of multiple taps or speeds.

# What is already in place in the CPU demo
It trains two sets of weights in two phases:
1. **Recurrent Training**: The neuron-to-neuron weights are trained first. The untrained network is run once without added noise, and its activity is recorded as InnateTarg. The neuron-to-neuron weights are subsequently trained in 15 training trials to reproduce that innate target activity pattern, even when noise is added to the inputs. This is to produce a consistent behaviour from the internal recurrent network.
2. **Readout Training:** The recurrent weights are then frozen. At each time step, the 200 activity values are combined into a weighted-sum (readout value), which is treated as the output. The 'readout neuron' is a linear neuron with 200 input readout weights, one per internal neuron. The output at each step is compared with the tap target for that step stored in 'OutTarget'. During the training window, FORCE learning updates the readout weights after each step using the error of that step.

The two targets serve different purposes, InnateTarg tells you what the neurons should internally perform, and OutTarget tells you what the tap should ideally look like.

# My plan
I'll keep Phase 1 and the single-tap task identical. I will replace the Phase 2 readout update with a trial-based eligibility rule adapted from Xie and Seung (2004). The question I am asking is: **Can a trial-end eligibility-trace rule train Hardy's readout to reproduce a single tap using one waveform score per trial? Compared with FORCE, how quickly does the tap improve across Phase 2 training trials?**

## Implementation
Start both methods from the same trained recurrent network and the same initial readout weights.

- For each trial:
  - Reset the eligibility trace per readout weight to zero.
  - Keep the readout weights fixed during the trial.
  
  - At each step in the training window:
    - Get current activity of the 200 neurons.
    - Compute the clean readout: activity * readout weights, then sum them
    - Sample one Gaussian nudge from a separate random stream.
    - Store the clean readout + nudge as noisy output
    - Add each neuron's activity * nudge to the trace

  - Compare the noisy output to OutTarget at matching time steps.
  - Set reward to negative mean squared error for the selected window.
  - Add learning rate * reward * trace to the readout weights once.

- Check one trial's trace and update against manual calculation to ensure it's correct.
- Check that matched FORCE and trace trials have identical recurrent activity.
- Test both with learning and noise off. Compare tap timing and waveform error.