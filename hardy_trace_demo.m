% Single-tap experiment adapted from Hardy's StandardDynAttr_CPU.m.
% Phase 1: train the recurrent network to replay its own clean response to a go cue.
% Phase 2: freeze that network and compare FORCE with two TRACE readout rules.
% The readout learns a target tap; it does not change the recurrent activity.
% Dependency: Hardy's RNN.m (https://github.com/nhardy01/RNN).

% The clean recurrent target is a record of the network's own firing rates.
% The tap target is a separate waveform used to train the readout.
% I keep Hardy's recurrent training and change only how the readout learns.
% FORCE uses a signed error at each time step, while TRACE uses a score for
% the whole waveform.
% The earlier cue test checks whether the tap shifts with the cue, not
% whether it changes speed.
% 
% 
% The methods below are Hardy's code, not part of my trace
% implementation.
%
% RNN: sets up the network, initial state, and weights
% generateNoiseInput: turns the cue channels into input for each neuron and optionally adds noise
% randStateRRN: resets the network to a random starting activity without changing the weights
% IterateRNN_CPU: takes one euler step and saves the new state and firing rates in the network
% IterateOutCPU: calculates the output as a weighted sum of the current firing rates
% setRNNTarget: stores the clean reference activity on the network
% generateP_CPU: finds the existing connections and sets up the learning matrices
% trainRNNFORCE_CPU: runs a trial and trains the recurrent weights to match the reference activity
% clearStateVars: clears temporary activity and learning variables without erasing the cpu weights
% getwRecOut: returns the starting readout weights used for the comparison
% trainOutFORCE: provides the readout update that I adapted to work on a saved activity run

% **PLEASE CHECK README.MD IN GITHUB FOR INFO ON HOW TO RUN**


%% Input setup: single go cue

nSteps = 800; % original trial length
nChannels = 3; % keep 3 channels to match input weights from original demo

cueChannel = 2;
cueSteps = 250:300;
cueAmplitude = 5;
trainWindow = 300:nSteps; % score steps so the rules use same window

% input rows are channels and columns are time steps
% only channel 2 gets a go cue, and the speed cue stays off
inputs = zeros (nChannels, nSteps);
inputs(cueChannel, cueSteps) = cueAmplitude;

%% Phase 1 setup: recording clean recurrent target

% Please check README.md for information on how to run if it fails here
hardyFolder = fullfile(getenv('HOME'), 'Documents', 'RNN');
addpath(hardyFolder); % folder containing Hardy's RNN.m

networkSeed = 69;
recurrentGain = 1.6;
nNeurons = 200;
net = RNN(networkSeed, recurrentGain, nNeurons, nChannels, 1);
net.tau = 10;

% convert the 3 input channels into input for all 200 neurons
% the second argument is 0, as this reference run has no input noise
targetNeuronInputs = net.generateNoiseInput(inputs, 0);

% record a clean reference run before training any recurrent weights
% this is the target for the recurrent neurons
net.randStateRRN();
innateTarget = zeros(nNeurons, nSteps);
for t = 1:nSteps
    [~, innateTarget(:, t)] = net.IterateRNN_CPU(targetNeuronInputs(:, t));
end

%% Phase 1 training: train recurrent weights to replay reference activity

numRecurrentTrials = 15;
recurrentInputNoiseSD = 0.05;
recurrentMSE = zeros(numRecurrentTrials, 1);

% store the clean firing rates as the reference for 
% recurrent training in phase 1
net.setRNNTarget(innateTarget);

% set up the learning matrices for hardy's recurrent training rule
net.generateP_CPU();

% add input noise and start the network from a new state each trial
% change the recurrent weights so the activity gets closer to the clean run
for trial = 1:numRecurrentTrials
    noisyNeuronInputs = net.generateNoiseInput(inputs, recurrentInputNoiseSD);
    net.randStateRRN();
    
    % run one noisy trial, update the recurrent weights toward the clean
    % target during the training window, and save the firing rates
    trialActivity = net.trainRNNFORCE_CPU(innateTarget, trainWindow, noisyNeuronInputs);
    
    activityError = trialActivity(:, trainWindow) - innateTarget(:, trainWindow);
    
    % average the squared error over all neurons and all time steps
    % in the training window
    recurrentMSE(trial) = mean(activityError(:).^2);
end


figure;
plot(1:numRecurrentTrials, recurrentMSE, 'o-', 'LineWidth', 1.5);
xlabel('Training trial');
ylabel('Mean squared error from clean target');
title('Recurrent activity error');
xticks(1:numRecurrentTrials);
grid on;

%% CPU demo figure: recurrent target and final training error

% plot the clean activity and how far off the last training trial was
% positive error here means the neuron's activity was lower than the target

figure;
tiledlayout(2, 1);

nexttile;
imagesc(1:nSteps, 1:nNeurons, innateTarget);
colorbar;
clim([-1 1]);
ylabel('Neuron');
title('Clean recurrent activity target');

nexttile;
imagesc(1:nSteps, 1:nNeurons, innateTarget - trialActivity);
colorbar;
ylabel('Neuron');
xlabel('Time step');
title('Target minus activity on the final training trial');

% clear the previous activity and temporary learning variables 
% but keep the trained weights
net.clearStateVars();

%% Phase 2 setup: define target tap
steps = 1:nSteps;
tapPeak = 675;
tapWidth = 50;
trainSteps = trainWindow;

% make a Gaussian-shaped tap and center it to have mean of 0
OutTarget = exp(-0.5 * ((steps - tapPeak) / tapWidth).^2);
OutTarget = OutTarget - mean(OutTarget);

%% Phase 2: record activity and untrained readout

% save one clean run from the trained network

% all three methods get the same activity and 
% the same starting readout weights

cleanInputs = net.generateNoiseInput(inputs, 0);
net.randStateRRN();

activityBefore = zeros(nNeurons, nSteps);
outputBefore = zeros(1, nSteps);
wBefore = net.getwRecOut();

% store the weights as a column with one entry per neuron
wBefore = wBefore(:);

for t = steps
    [~, activityBefore(:, t)] = net.IterateRNN_CPU(cleanInputs(:, t));
    outputBefore(t) = net.IterateOutCPU();
end

figure;
plot(steps, OutTarget, 'LineWidth', 1.5);
hold on;
plot(steps, outputBefore, 'LineWidth', 1.5);
legend('Target tap', 'Untrained readout');
xlabel('Time step');
ylabel('Readout output');
title('Output before readout training');
grid on;

%% Phase 2: shared readout training data

trainActivity = activityBefore(:, trainSteps);
targetTrial = OutTarget(trainSteps);

initialTrainOutput = wBefore.' * trainActivity;
initialTrainMSE = mean((initialTrainOutput - targetTrial).^2);

numForceTrials = 10;

% force updates once per time step in the scoring window, 
% so 501 steps over 10 passes gives 5010 updates

% trace updates once per trial, so trial 5010 is where I compare them

matchedUpdates = numForceTrials * numel(trainSteps);

% this noise nudges the readout waveform, not the recurrent activity
noiseSD = 0.02;
traceSeed = 69;

%% Phase 2: select TRACE learning rate

% test rates 1 to 25 and pick the rate with the lowest unpaired trace error at 5010 updates
% the 10000 update curve shows what happens if training continues

sweepRates = 1:25;
numReadoutTrials = 10000;
sweepMSE = inf(numel(sweepRates), 2);

for rateIndex = 1:numel(sweepRates)
    usePairedTrace = false;
    cleanMSE = trainTraceReadout(trainActivity, targetTrial, wBefore, ...
        sweepRates(rateIndex), numReadoutTrials, noiseSD, traceSeed, ...
        usePairedTrace, matchedUpdates);

    sweepMSE(rateIndex, :) = [cleanMSE(matchedUpdates + 1), cleanMSE(end)];
end

[bestMSE, bestIndex] = min(sweepMSE(:, 1));
assert(isfinite(bestMSE), 'No tested rate gave a finite MSE at the set budget')
learningRate = sweepRates(bestIndex);
fprintf('Best tested rate at %d updates: %g (MSE % .6g)\n', ...
    matchedUpdates, learningRate, bestMSE);

figure;
semilogy(sweepRates, sweepMSE(:, 1), 'o-', ...
    sweepRates, sweepMSE(:, 2), 's-', 'LineWidth', 1.5);
xline(learningRate, 'w:', 'Selected rate', 'HandleVisibility', 'off');
legend(sprintf('%d updates', matchedUpdates), ...
    sprintf('%d updates', numReadoutTrials), 'Location', 'best')
xlabel('TRACE learning rate');
ylabel('Clean readout MSE');
title('Unpaired TRACE learning-rate sweep');
grid on;

%% Phase 2: compare unpaired and paired TRACE

traceLabels = {'Unpaired TRACE', 'Paired TRACE'};
mseByMode = nan(numReadoutTrials + 1, 2);
finalWeightsByMode = nan(numel(wBefore), 2);
matchedWeightsByMode = nan(numel(wBefore), 2);

% give paired and unpaired trace the same learning rate, starting weights, 
% and random nudges

% paired trace scores two waveforms per update, so the number of updates 
% matches but the number of scores doesn't

for traceMode = 1:2
    usePairedTrace = (traceMode == 2);
    [cleanMSE, finalWeights, matchedWeights] = trainTraceReadout( ...
        trainActivity, targetTrial, wBefore, learningRate, ...
        numReadoutTrials, noiseSD, traceSeed, usePairedTrace, ...
        matchedUpdates);

    mseByMode(:, traceMode) = cleanMSE;
    finalWeightsByMode(:, traceMode) = finalWeights;
    matchedWeightsByMode(:, traceMode) = matchedWeights;

    fprintf('%s: MSE at %d updates = %.6g; at %d updates = %.6g\n', ...
        traceLabels{traceMode}, matchedUpdates, cleanMSE(matchedUpdates + 1), ...
        numReadoutTrials, cleanMSE(end));
end

figure;
semilogy(0:numReadoutTrials, mseByMode(:, 1), 'b-', 'LineWidth', 1.2);
hold on;
semilogy(0:numReadoutTrials, mseByMode(:, 2), 'r--', 'LineWidth', 1.2);
xline(matchedUpdates, 'w:', sprintf('%d updates', matchedUpdates), ...
    'HandleVisibility', 'off');
legend(traceLabels, 'Location', 'best');
xlabel('Readout weight updates');
ylabel('Clean readout MSE');
title(sprintf('Paired vs. unpaired TRACE (learning rate %g)', learningRate));
grid on;

%% Phase 2: train FORCE readout on same recurrent activity
wForce = wBefore;

% start the RLS matrix that force uses to decide how much to change 
% each weight
P = eye(numel(wBefore)) / net.alpha;

% save the current output before changing the weights
% only update the weights inside the scoring window
forceTrialOutputs = zeros(numForceTrials, nSteps);

for trial = 1:numForceTrials
    for t = steps
        aRec = activityBefore(:, t);
        aOut = wForce.' * aRec;
        forceTrialOutputs(trial, t) = aOut;

        if t >= trainSteps(1) && t <= trainSteps(end)
            % use Hardy's force update, but replay the same saved activity
            % that trace gets
            outputError = aOut - OutTarget(t);
            k = P * aRec;
            c = 1 / (1 + aRec.' * k);
            P = P - c * (k * k.');
            wForce = wForce - c * outputError * k;
        end
    end
end

figure;
hTrials = plot(steps, forceTrialOutputs.', 'LineWidth', 0.8);
hold on;
hTarget = plot(steps, OutTarget, 'LineWidth', 2);
legend([hTarget, hTrials(1)], {'Target tap', 'FORCE training passes'}, ...
    'Location', 'best');
xlabel('Time step');
ylabel('Readout output');
title('FORCE output during training');
grid on;

% compare the frozen readouts at the same number of updates
% this is still training error because it uses the same activity
% the readouts learned from
comparisonWeights = [matchedWeightsByMode, wForce];
comparisonLabels = {'Unpaired TRACE', 'Paired TRACE', 'FORCE'};
comparisonOutputs = comparisonWeights.' * activityBefore;
comparisonMSE = mean((comparisonOutputs(:, trainSteps) - targetTrial).^2, 2);

disp(table(comparisonLabels(:), comparisonMSE, ...
    'VariableNames', {'Method', 'TrainingMSE'}));

figure;
plot(steps, OutTarget, 'LineWidth', 3);
hold on;
plot(steps, comparisonOutputs(1, :), 'b-', 'LineWidth', 1.2);
plot(steps, comparisonOutputs(2, :), 'r--', 'LineWidth', 1.2);
plot(steps, comparisonOutputs(3, :), 'w-.', 'LineWidth', 1.5);
legend([{'Target tap'}, comparisonLabels], 'Location', 'best');
xlabel('Time step');
ylabel('Readout output');
title(sprintf('Readout comparison after %d weight updates', matchedUpdates));
grid on;

%% test frozen readouts on new recurrent trajectories

% test if the tap moves earlier when the go cue moves 100 steps earlier

% move the scoring window and expected peak with the cue without stretching
% the tap
cueShifts = [0, -100];
numTestTrials = 10;
numMethods = numel(comparisonLabels);
testMSE = zeros(numMethods, numTestTrials, numel(cueShifts));
testPeakError = zeros(size(testMSE));

for condition = 1:numel(cueShifts)
    cueShift = cueShifts(condition);
    shiftedCueSteps = cueSteps + cueShift;
    testWindow = trainSteps + cueShift;
    expectedPeak = tapPeak + cueShift;

    testInputs = inputs;
    testInputs(cueChannel, :) = 0;
    testInputs(cueChannel, shiftedCueSteps) = cueAmplitude;
    testNeuronInputs = net.generateNoiseInput(testInputs, 0);

    for trial = 1:numTestTrials
        % reuse the same trial seeds at both cue timings so the starting 
        % states match
        rng(1000 + trial);
        net.randStateRRN();
        testActivity = zeros(nNeurons, nSteps);

        for t = steps
            [~, testActivity(:, t)] = net.IterateRNN_CPU(testNeuronInputs(:, t));
        end

        % give all three readouts the same activity for each test trial
        % don't add nudges or change any weights during testing
        testOutputs = comparisonWeights.' * testActivity;
        scoredOutputs = testOutputs(:, testWindow);
        testMSE(:, trial, condition) = mean((scoredOutputs - targetTrial).^2, 2);

        [~, peakIndex] = max(scoredOutputs, [], 2);

        % convert the peak's position in the scoring window back to a 
        % time step in the full trial
        actualPeak = testWindow(1) + peakIndex - 1;
        testPeakError(:, trial, condition) = abs(actualPeak - expectedPeak);

        if condition == 1 && trial == 1
            figureActivity = testActivity;
            figureForceOutput = testOutputs(end, :);
        end
    end
end

meanTestMSE = squeeze(mean(testMSE, 2));
meanPeakError = squeeze(mean(testPeakError, 2));
disp(table(comparisonLabels(:), meanTestMSE(:, 1), meanTestMSE(:, 2), ...
    meanPeakError(:, 1), meanPeakError(:, 2), 'VariableNames', ...
    {'Method', 'OriginalCueMSE', 'EarlyCueMSE', ...
    'OriginalPeakErrorSteps', 'EarlyPeakErrorSteps'}));

% plot the FORCE output and the recurrent activity that produced it on the 
% same test trial

figure;
tiledlayout(2, 1, 'TileSpacing', 'compact');
axOut = nexttile;
plot(steps, OutTarget, 'w:', 'LineWidth', 1.5);
hold on;
plot(steps, figureForceOutput, 'b-', 'LineWidth', 1.5);
xline(cueSteps(1), 'w--', 'Go cue', 'HandleVisibility', 'off');
legend('Target tap', 'FORCE output', 'Location', 'best');
ylabel('Readout output');
title('Held-out trial at trained cue timing');

axActivity = nexttile;
imagesc(steps, 1:nNeurons, figureActivity);
clim([-1 1]);
colorbar;
xlabel('Time step');
ylabel('Recurrent neuron');
title('Recurrent activity from the same trial');
linkaxes([axOut, axActivity], 'x');
xlim([1 nSteps]);

%% helper function: train the trace readout
function [cleanMSE, w, wMatched] = trainTraceReadout( ...
    activity, target, wStart, rate, nUpdates, noiseSD, seed, usePaired, ...
    matchedUpdate)

w = wStart(:);
wMatched = nan(size(w));
target = target(:).';
nTimeSteps = size(activity, 2);

% use a separate random stream so both trace versions get the same nudges
stream = RandStream('dsfmt19937', 'Seed', seed);

cleanOutput = w.' * activity;
cleanMSE = inf(nUpdates + 1, 1);
cleanMSE(1) = mean((cleanOutput - target).^2);

for update = 1:nUpdates
    nudge = noiseSD * randn(stream, 1, nTimeSteps);
    waveformError = cleanOutput - target;
    msePlus = mean((waveformError + nudge).^2);

    % paired trace compares the errors from opposite nudges on the same output
    % unpaired trace compares the positively nudged output to the error I'd expect from noise
    % a positive reward favors the positive nudge
    if usePaired
        mseMinus = mean((waveformError - nudge).^2);
        reward = 0.5 * (mseMinus - msePlus);
    else
        reward = cleanMSE(update) + noiseSD^2 - msePlus;
    end

    % for each neuron, multiply its activity by the nudge at each step and add the products
    % this gives one eligibility trace value per weight for the trial
    eligibility = activity * nudge.';

    % use the trial's reward and each neuron's eligibility trace to 
    % update the weights once
    w = w + rate * reward * eligibility;
    cleanOutput = w.' * activity;
    nextMSE = mean((cleanOutput - target).^2);
    if ~isfinite(nextMSE)
        break;
    end

    % save the error without nudges

    % index 1 is before training, so the error after update k is stored 
    % at k + 1
    cleanMSE(update + 1) = nextMSE;

    if update == matchedUpdate
        wMatched = w;
    end
end
end