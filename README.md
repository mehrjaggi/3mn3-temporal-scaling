# temporal-scaling-proj

This project extends Hardy's MATLAB CPU demo. It keeps the trained recurrent network fixed and compares FORCE, unpaired TRACE, and paired TRACE on a single-tap task. See [readout-plan.md](readout-plan.md) for the implementation and results.

## How to run

1. Clone or download this repository.
2. Clone or download [Hardy's RNN repository](https://github.com/nhardy01/RNN). I used commit `cd3a02e`.
3. Put Hardy's `RNN` folder in your `Documents` folder. If you save it somewhere else, open `hardy_trace_demo.m` and set `hardyFolder` to the folder that directly contains Hardy's `RNN.m`.
4. Open `hardy_trace_demo.m` in MATLAB and click Run to execute the full script from the top. The script runs on the CPU; no GPU setup is needed.

The script trains the recurrent network, runs the TRACE learning-rate sweep, and compares the three readouts. It opens the figures in MATLAB and prints training and held-out test results in the Command Window.
