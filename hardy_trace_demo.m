% Single-tap task adapted from CPU demo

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