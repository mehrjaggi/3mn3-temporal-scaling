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