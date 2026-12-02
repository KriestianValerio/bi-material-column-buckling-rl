% =========================================================================
% 3D DOUBLE-COLUMN DDPG STRUCTURAL OPTIMIZATION MAIN SCRIPT
% =========================================================================

% --- 0. Clear Memory & Initialize COMSOL LiveLink API ---
clear functions;
clearvars -except model;
clc;
if ~exist('mphload', 'file')
    addpath('C:\Program Files\COMSOL\COMSOL62\Multiphysics\mli');
    mphstart;
end

% --- 1. Load LiveLink and 3D COMSOL Model ---
import com.comsol.model.util.*
if ~exist('model', 'var')
    modelPath = 'C:\Users\beml.simulation\Desktop\Rio\Basic_Model_for_Double_column_DesignedTop.mph';
    model = mphload(modelPath);
end

% --- 2. Define Action & Observation Spaces ---
% Length: 10mm to 60mm | Width: 4mm to 12mm
actionInfo = rlNumericSpec([2 1], ...
    'LowerLimit', [0.01; 0.004], ...
    'UpperLimit', [0.06; 0.012]);
actionInfo.Name = 'Leg Dimensions [L_L; L_W] (m)';

obsInfo = rlNumericSpec([2 1], ...
    'LowerLimit', [0.01; 0.004], ...
    'UpperLimit', [0.06; 0.012]);
obsInfo.Name = 'Current Dimensions [L_L; L_W] (m)';

% --- 3. Wrap into RL Environment ---
% Reset starts at safe known state: 40mm length, 8mm width
resetFx = @() deal([0.040; 0.008], struct());

% CLEAR PERSISTENT RECORD BEFORE CREATING ENV
clear myStepFunction;
env = rlFunctionEnv(obsInfo, actionInfo, @(action, obs) myStepFunction(action, model), resetFx);
disp('RL Environment for 3D Double-Column Model Initialized Successfully!');

% --- 4. Build Neural Networks for Actor and Critic ---
numObs = obsInfo.Dimension(1);
numAct = actionInfo.Dimension(1);

% --- Actor Network ---
actorPath = [
    featureInputLayer(numObs, 'Name', 'obs')
    fullyConnectedLayer(64, 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(64, 'Name', 'fc2')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(numAct, 'Name', 'fc3')
    tanhLayer('Name', 'tanh1')
    scalingLayer('Name', 'scale', ...
        'Scale', (actionInfo.UpperLimit - actionInfo.LowerLimit)/2, ...
        'Bias', (actionInfo.UpperLimit + actionInfo.LowerLimit)/2)];
actorNet = dlnetwork(actorPath);
actor = rlContinuousDeterministicActor(actorNet, obsInfo, actionInfo);

% --- Critic Network ---
statePath = [
    featureInputLayer(numObs, 'Name', 'obs')
    fullyConnectedLayer(32, 'Name', 'fc1')];
actionPath = [
    featureInputLayer(numAct, 'Name', 'act')
    fullyConnectedLayer(32, 'Name', 'fc2')];
commonPath = [
    additionLayer(2, 'Name', 'add')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(64, 'Name', 'fc3')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(1, 'Name', 'out')];
criticNet = layerGraph();
criticNet = addLayers(criticNet, statePath);
criticNet = addLayers(criticNet, actionPath);
criticNet = addLayers(criticNet, commonPath);
criticNet = connectLayers(criticNet, 'fc1', 'add/in1');
criticNet = connectLayers(criticNet, 'fc2', 'add/in2');
criticNet = dlnetwork(criticNet);
critic = rlQValueFunction(criticNet, obsInfo, actionInfo, ...
    'ObservationInputNames', 'obs', ...
    'ActionInputNames', 'act');

% --- 5. Configure DDPG Agent Options ---
agentOpts = rlDDPGAgentOptions(...
    'SampleTime', 1, ...
    'TargetSmoothFactor', 1e-3, ...
    'DiscountFactor', 0.99, ...
    'MiniBatchSize', 64);
agentOpts.ActorOptimizerOptions.LearnRate = 1e-4;
agentOpts.CriticOptimizerOptions.LearnRate = 1e-3;


actionRange = actionInfo.UpperLimit - actionInfo.LowerLimit;  % [0.05; 0.008]
noiseStdFraction = 0.10;  % ~10% of each dimension's range
agentOpts.NoiseOptions.StandardDeviation = noiseStdFraction * actionRange;

agentOpts.NoiseOptions.StandardDeviationDecayRate = 1e-4; %%%%% Can change

agentOpts.NoiseOptions.Mean = 0;
agentOpts.NoiseOptions.MeanAttractionConstant = 0.15;

agent = rlDDPGAgent(actor, critic, agentOpts);

% --- 6. Run Training Loop ---
trainOpts = rlTrainingOptions(...
    'MaxEpisodes', 350, ...
    'MaxStepsPerEpisode', 1, ...
    'ScoreAveragingWindowLength', 10, ...
    'Plots', 'training-progress');
trainingStats = train(agent, env, trainOpts);

% --- 7. Extract Final Optimal Parameters ---
% if exist('bestOptimizationRecord', 'var') && bestOptimizationRecord.L_L > 0
%     fprintf('\n========================================\n');
%     fprintf('      3D MODEL OPTIMIZATION RESULTS     \n');
%     fprintf('========================================\n');
%     fprintf('Optimal Length (L_L) : %.4f m (%.2f mm)\n', bestOptimizationRecord.L_L, bestOptimizationRecord.L_L*1000);
%     fprintf('Optimal Width  (L_W) : %.4f m (%.2f mm)\n', bestOptimizationRecord.L_W, bestOptimizationRecord.L_W*1000);
%     fprintf('Resulting Tilt Angle : %.4f deg\n', bestOptimizationRecord.angle);
%     fprintf('Peak von Mises Stress: %.5f MPa\n', bestOptimizationRecord.stress);
%     fprintf('========================================\n');
% else
%     warning('No candidate satisfied the stress limit <= 0.30 MPa during training.');
% end

if exist('bestOptimizationRecord', 'var') && bestOptimizationRecord.L_L > 0
    fprintf('\n========================================\n');
    fprintf('      3D MODEL OPTIMIZATION RESULTS     \n');
    fprintf('========================================\n');
    fprintf('Optimal Length (L_L) : %.4f m (%.2f mm)\n', bestOptimizationRecord.L_L, bestOptimizationRecord.L_L*1000);
    fprintf('Optimal Width  (L_W) : %.4f m (%.2f mm)\n', bestOptimizationRecord.L_W, bestOptimizationRecord.L_W*1000);
    fprintf('Resulting Tilt Angle : %.4f deg\n', bestOptimizationRecord.angle);
    fprintf('               Angle : %.6f rad\n', deg2rad(bestOptimizationRecord.angle));
    fprintf('Peak von Mises Stress: %.5f MPa\n', bestOptimizationRecord.stress);
    fprintf('========================================\n');
else
    warning('No candidate satisfied the stress limit <= 0.30 MPa during training.');
end

% =========================================================================
% LOCAL FUNCTIONS
% =========================================================================
function [nextObs, reward, isDone, info] = myStepFunction(action, model)
    persistent bestRecord
    if isempty(bestRecord)
        bestRecord = struct('maxReward', -Inf, ...
                            'L_L', 0, ...
                            'L_W', 0, ...
                            'angle', 0, ...
                            'stress', Inf);
    end

    L_L_m = action(1);
    L_W_m = action(2);

    % --- DEBUG: confirm the actor is actually proposing different
    % dimensions episode to episode. If L_L/L_W barely change across
    % many printed lines, the bug is in agent exploration/action
    % selection, NOT in evaluate_beam.m or the COMSOL model itself.
    fprintf('DEBUG action received: L_L=%.5f m, L_W=%.5f m\n', L_L_m, L_W_m);

    % Calls external evaluate_beam.m
    [angle_deg, max_stress_MPa] = evaluate_beam(model, L_L_m, L_W_m);

    if isnan(angle_deg) || isnan(max_stress_MPa)
        reward = -500;
    else
        stress_limit_MPa = 0.30;

        % Continuous bounded penalty vs positive scaled reward
        if max_stress_MPa > stress_limit_MPa
            stress_violation = (max_stress_MPa - stress_limit_MPa) / stress_limit_MPa;
            reward = -100 - 400 * tanh(2.0 * stress_violation);
        else
            % 0.44 deg * 100 = +44.0 reward (plus a baseline bonus of +10)
            reward = 10 + (angle_deg * 1000);
        end

        fprintf('Testing L_L = %.2f mm | L_W = %.2f mm ... OK | Angle = %.4f deg | Stress = %.4f MPa | Reward = %.2f\n', ...
            L_L_m*1000, L_W_m*1000, angle_deg, max_stress_MPa, reward);

        % Log best valid state candidate
        if (max_stress_MPa <= stress_limit_MPa) && (reward > bestRecord.maxReward)
            fprintf('*** NEW BEST FOUND! L_L=%.2f mm, L_W=%.2f mm, Reward=%.2f ***\n', ...
                L_L_m*1000, L_W_m*1000, reward);
            bestRecord.maxReward = reward;
            bestRecord.L_L = L_L_m;
            bestRecord.L_W = L_W_m;
            bestRecord.angle = angle_deg;
            bestRecord.stress = max_stress_MPa;
            assignin('base', 'bestOptimizationRecord', bestRecord);
        end
    end

    nextObs = [L_L_m; L_W_m];
    isDone = true;
    info = struct();
end