activity = [0.8 0.5; 0.2 0.6]; % rows are neurons, columns are steps
nudges = [0.03 -0.02]; % one constant nudge per step
trace = zeros(2, 1); % table storing traces for 2 neurons

for t = 1:2
    trace = trace + activity(:, t) * nudges(t);
end

disp(trace)

% sets weights for each neuron, 2x1 matrix
readout_weights = [0.5; 0.5];

% target outputs in a row
target = [0.60 0.55];

% learning rate
learningRate = 0.1;

% flips weight column into a row, and multiplies by all activity
cleanOutput = readout_weights.' * activity;

% adds preset nudges to form noisy output
noisyOutput = cleanOutput + nudges;

% subtract target, square, then average to set reward; negative reward so a
% smaller error is numerically bigger. the greatest reward would then be 0.
reward = -mean((noisyOutput - target).^2);

% turns reward into two weight changes; one per trace
weightChange = learningRate * reward * trace;

% adds each change to corresponding old weight, for next trial
newWeights = readout_weights + weightChange;

% print two changes
disp('weight change')
disp(weightChange)