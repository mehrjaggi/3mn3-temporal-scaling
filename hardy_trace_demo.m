% Single-tap task adapted from CPU demo

%% Input setup
nSteps = 800; % original trial length
nChannels = 3; % keep 3 channels to match input weights
trainWindow = 300:800; % score steps so the rules use same window

% rows are input channels, columns are timesteps
% all channels start at 0
% 1 is speed input (unused), 3 is null, and channel 2 is go cue
inputs = zeros (nChannels, nSteps);

% give go cue on channel 2 by setting 250:300 to 5
% cue should tell network when to start
inputs(2, 250:300) = 5;

%% Phase 1 setup: recording clean activity target
% load RNN class from original folder
addpath(fullfile(getenv('HOME'), 'Documents', 'RNN'));

% match starting network: seed 69, recurrent gain 1.6, 200 neurons, 3 input
% channels, one readout
nNeurons = 200;
net = RNN(69, 1.6, nNeurons, nChannels, 1);
net.tau = 10 % Hardy's time constant for state update

% convert 3 input channels into weighted drive for all neurons
% no added noise; clean target
neuronInputs = net.generateNoiseInput(inputs, 0);

% start from clean network state and record neuron's activity
innateTarget = zeros(nNeurons, nSteps);
net.randStateRRN();
for t = 1:nSteps
    % advance one step and keep firing activity
    [~, innateTarget(:, t)] = net.IterateRNN_CPU(neuronInputs(:, t));
end


%% Phase 1 training: train recurrent weights

nRecTrials = 15; % match Hardy's # of recurr training trials
inputNoise = 0.05; % add noise to inputs so network can learn to recover clean pattern

% give network clean recording as internal target
net.setRNNTarget(innateTarget);
net.generateP_CPU(); % initialize the matrix used by the FORCE updates

% track how closely each noisy trial follows the clean recording
recError = zeros(1, nRecTrials);


for trial = 1:nRecTrials
    noisyInputs = net.generateNoiseInput(inputs, inputNoise);
    net.randStateRRN(); % start each trial from a fresh network state

    % update recurrent weights only in training widnow
    recActivity = net.trainRNNFORCE_CPU(innateTarget, trainWindow, noisyInputs);
    difference = recActivity(:, trainWindow) - innateTarget(:, trainWindow);
    recError(trial) = mean(difference(:).^2);
end

% plot clean target and 15 phase 1 training trials
figure;
plot(1:nRecTrials, recError, 'o-', 'LineWidth', 1.5);
xlabel('Training trial');
ylabel('Mean squared error from clean target');
title('Phase 1: Recurrent activity error');
xticks(1:nRecTrials);
grid on;

% clear temporary state before starting phase 2
net.clearStateVars();

%% Phase 2 setup: target tap waveform
steps = 1:800; % one target output value at each step of trial
tapPeak = 675; % step where Hardy's tap reaches peak
tapWidth = 50; % Gaussian width in steps

% build fixed bell-shaped tap; highest value is at tappeak, with width of
% tapwidth
OutTarget = exp(-0.5 * ((steps - tapPeak) / tapWidth).^2);

% match Hardy's centering by shifting waveform so trial avg = 0
OutTarget = OutTarget - mean(OutTarget);

% set scoring window to match Hardy's
scoreWindow = 300:800;

% check target waveform before running readout trial
figure('Color', [0.5 0.5 0.5]);
plot(steps, OutTarget, 'k', 'LineWidth', 1.5);
hold on;

% mark tap peak step
xline(tapPeak, '--r', 'Target peak');
hold off;
xlabel('Time step');
ylabel('Target amplitude');
title('Phase 2 setup: target tap graph', 'Color', 'k');
xlim([steps(1), steps(end)])
set(gca, 'Color', 'w', 'XColor', 'k', 'YColor', 'k');

%% Phase 2: output before readout training
% checking what the initial untrained output looks like

% map cue channels to neurons; 0 means no input noise
cleanInputs = net.generateNoiseInput(inputs, 0);

% reset neurons starting state
net.randStateRRN();

activityBefore = zeros(size(cleanInputs));
outputBefore = zeros(size(OutTarget));

for t = steps
    % advance network
    [~, activityBefore(:, t)] = net.IterateRNN_CPU(cleanInputs(:, t));
    % use that step's activty to compute readout's weighted sum
    outputBefore(t) = net.IterateOutCPU();
end

% put target above output
figure('Color', [1 1 1]);
tiledlayout(2, 1);
ax1 = nexttile;
plot(steps, OutTarget, 'k', 'LineWidth', 1.5);
title('Target tap', 'Color', 'k');
ylabel('Amplitude');

% plot readout
ax2 = nexttile;
plot(steps, outputBefore, 'b', 'LineWidth', 1.5);
title('Readout before training', 'Color', 'k');
ylabel('Amplitude');
xlabel('Time step');

set([ax1, ax2], 'Color', 'w', 'XColor', 'k', 'YColor', 'k');
linkaxes([ax1, ax2], 'xy');
xlim(ax2, [steps(1), steps(end)]);

%% Phase 2: building the trace for a single trial

% use same timesteps as readout training window from CPU demo
trainSteps = 300:800;

% keep all neurons, but only columns in training window
% each col has 200 activity values at a timestep

trainActivity = activityBefore(:, trainSteps);

% take clean output at the same steps
% convert to row vector so adding nudges gives a noise output per step
cleanTrialOutput = reshape(outputBefore(trainSteps), 1, []);

noiseSD = 0.02;

% draw gaussian nudge per step and add it to scalar readout
rng(69);
trialNudges = noiseSD * randn(1, numel(trainSteps));
noisyTrialOutput = cleanTrialOutput + trialNudges;

% start running total per readout weight
eligibilityTrace = zeros(size(trainActivity, 1), 1);

for k = 1:numel(trainSteps)
    % same nudge is used for all neurons
    % each contribution is dependent on its own activity
    eligibilityTrace = eligibilityTrace + ...
        trainActivity(:, k) * trialNudges(k);
end

% check for a finite trace value per neuron
assert(isequal(size(eligibilityTrace), [200, 1]));
assert(all(isfinite(eligibilityTrace)));

% make target a row vector to match noise output
targetTrial = reshape(OutTarget(trainSteps), 1, []);

% smaller waveform error gives a higher reward
reward = -mean((noisyTrialOutput - targetTrial).^2);

learningRate = 0.02;
% use same starting weights as outputBefore
wBefore = net.getwRecOut();
wAfter = wBefore(:) + learningRate * reward * eligibilityTrace(:);

% isolate effect of weight update without noise
cleanOutputAfter = wAfter.' * trainActivity;

figure('Color', 'w', 'Name', 'One-trial readout update');

ax1 = subplot(2, 1, 1);
plot(trainSteps, targetTrial, 'k', 'LineWidth', 1.5);
title('Target tap');
ylabel('Amplitude');
grid on;

ax2 = subplot(2, 1, 2);
plot(trainSteps, cleanTrialOutput, '--', 'LineWidth', 1.5);
hold on;
plot(trainSteps, cleanOutputAfter, '--', 'LineWidth', 1.5);
hold off;
title('Clean readout before and after an update');
xlabel('Time step');
ylabel('Amplitude');
legend('Before update', 'After update', 'Location', 'best');
grid on;

set([ax1, ax2], 'Color', 'w', 'XColor', 'k', 'YColor', 'k');
linkaxes([ax1, ax2], 'xy');

%% Phase 2: train readout across multiple trials and log MSE

% trial count
numReadoutTrials = 100000;

% use original weights
w = wBefore(:);

% give output nudges their own random stream so they dont mess with the
% random sequence used for the recurent network
nudgeStream = RandStream('dsfmt19937', 'Seed', 69);

% index 1 is the starting error
cleanMSE = zeros(1, numReadoutTrials +1);
cleanMSE(1) = mean((w.' * trainActivity - targetTrial).^2);

for trial = 1:numReadoutTrials
    % reuse the same recorded activity for the first loop
    % w is fixed while the trial is running
    cleanOutput = w.' * trainActivity;

    % draw a nudge per step, use that same nudge for output and trace
    nudges = noiseSD * randn(nudgeStream, 1, numel(trainSteps));
    noisyOutput = cleanOutput + nudges;

    % reset trace. each readoutweight now has its own running total
    trace = zeros(size(w));
    for k = 1:numel(trainSteps)
        trace = trace + trainActivity(:, k) * nudges(k);
    end
    
    % score whether the nudge beat the expected error at the current
    % weights
    cleanTrialMSE = mean((cleanOutput - targetTrial).^2);
    noisyTrialMSE = mean((noisyOutput - targetTrial).^2);

    reward = (cleanTrialMSE + noiseSD^2) - noisyTrialMSE;
    w = w + learningRate * reward * trace;

    % measure clean fit after update
    cleanOutputAfter = w.' * trainActivity;
    cleanMSE(trial + 1) = mean((cleanOutputAfter - targetTrial).^2);
end

% check for non finite numerical errors
assert(all(isfinite(cleanMSE)), 'Readout error became non-finite');

% show how clean error changes starting from trial 0
figure('Color', 'w', 'Name','Readout training error');
plot(0:numReadoutTrials, cleanMSE, '-o', 'LineWidth', 1.5);
set(gca, 'Color', 'w', 'XColor', 'k', 'YColor', 'k');
xlabel('Completed readout updates');
ylabel('Clean waveform MSE');
title('Readout error across trials', 'Color', 'k')
grid on;

%% Phase 2: compare the clean tap before and after training

% apply final readout weights to all 800 steps
outputAfter = w.' * activityBefore;

figure('Color', 'w', 'Name', 'Clean tap before and after training');
tiledlayout(2,1);

% target waveform
axTarget = nexttile;
plot(steps, OutTarget, 'k', 'LineWidth', 1.5);
title('Target tap');
ylabel('Amplitude');
grid on;

% compare original and trained readouts
axOutput = nexttile;
plot(steps, outputBefore, '--', 'LineWidth', 1.2);
hold on;
plot(steps, outputAfter, 'LineWidth', 1.5);
plot(steps, OutTarget, 'k:', 'LineWidth', 2);
hold off;
title('Clean readout before and after training');
xlabel('Time step');
ylabel('Amplitude');
legend('Before training', 'After training', 'Target', 'Location', 'best');
grid on;

set([axTarget, axOutput], 'Color', 'w', 'XColor', 'k', 'YColor', 'k');
linkaxes([axTarget, axOutput], 'xy');
xlim(axOutput, [steps(1), steps(end)]);