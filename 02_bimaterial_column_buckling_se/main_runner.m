% =========================================================================
% MODULAR COMSOL + MATLAB RL TOOLBOX STRUCTURAL OPTIMIZATION RUNNER
% =========================================================================
clear functions; clc; clearvars -except model;

% --- 1. Load LiveLink & COMSOL Model ---
import com.comsol.model.util.*
if ~exist('mphload', 'file')
    addpath('C:\Program Files\COMSOL\COMSOL62\Multiphysics\mli');
    mphstart;
end

modelPath = 'C:\Users\beml.simulation\.comsol\v62\llmatlab\Rio_BucklingSingleColumn.mph';
% modelPath = 'C:\Users\beml.simulation\.comsol\v62\llmatlab\Rio_BucklingSingleColumn_Bare+SoftGa.mph';
% modelPath = 'C:\Users\beml.simulation\.comsol\v62\llmatlab\Rio_BucklingSingleColumn_Soft+StiffGa.mph';

if ~exist('model', 'var') || isempty(model)
    fprintf('Loading COMSOL model file...\n');
    model = mphload(modelPath);
end

% --- 2. Instantiate Modular Environment ---
env = ComsolColumnEnv(model);
obsInfo = getObservationInfo(env);
actInfo = getActionInfo(env);

% --- 3. Build DDPG Agent ---
numObs = obsInfo.Dimension(1);
numAct = actInfo.Dimension(1);

% Actor Network
actorPath = [
    featureInputLayer(numObs, 'Name', 'obs')
    fullyConnectedLayer(64, 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(64, 'Name', 'fc2')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(numAct, 'Name', 'fc3')
    tanhLayer('Name', 'tanh1')
    scalingLayer('Name', 'scale', ...
        'Scale', (actInfo.UpperLimit - actInfo.LowerLimit)/2, ...
        'Bias', (actInfo.UpperLimit + actInfo.LowerLimit)/2)];
actorNet = dlnetwork(actorPath);
actor = rlContinuousDeterministicActor(actorNet, obsInfo, actInfo);

% Critic Network
statePath = [featureInputLayer(numObs, 'Name', 'obs'); fullyConnectedLayer(32, 'Name', 'fc1')];
actionPath = [featureInputLayer(numAct, 'Name', 'act'); fullyConnectedLayer(32, 'Name', 'fc2')];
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
critic = rlQValueFunction(criticNet, obsInfo, actInfo, ...
    'ObservationInputNames', 'obs', 'ActionInputNames', 'act');

% DDPG Agent Options
agentOpts = rlDDPGAgentOptions('SampleTime', 1, 'DiscountFactor', 0.99, 'MiniBatchSize', 32);

% --- INCREASE NOISE TO 0.3 FOR WIDER EXPLORATION ---
agentOpts.NoiseOptions.StandardDeviation = 0.30 * (actInfo.UpperLimit - actInfo.LowerLimit);
agentOpts.NoiseOptions.StandardDeviationDecayRate = 1e-3; % Slowly decay noise so it converges
agentOpts.ExperienceBufferLength = 1000; % Ensure buffer retains diverse past samples

agent = rlDDPGAgent(actor, critic, agentOpts);

% --- 4. Run RL Training Loop ---
trainOpts = rlTrainingOptions(...
    'MaxEpisodes', 200, ...
    'MaxStepsPerEpisode', 1, ...
    'Plots', 'training-progress', ... 
    'Verbose', true);
fprintf('Starting RL Training...\n');
trainingStats = train(agent, env, trainOpts);

% Extract Optimal Results safely
if isprop(env, 'BestRecord') && ~isempty(env.BestRecord)
    best_AR  = env.BestRecord.AR;
    best_TR  = env.BestRecord.TR;
    best_Pcr = env.BestRecord.Pcr;
else
    [best_Pcr, max_idx] = max(trainingStats.EpisodeReward);
    best_AR  = NaN;
    best_TR  = NaN;
end

% Display Optimization Summary
fprintf('\n+--------------------------------------------------+\n');
fprintf('|           RL OPTIMIZATION RECAP RESULT           |\n');
fprintf('+--------------------------------------------------+\n');
if isnan(best_AR)
    fprintf('  Predicted Max Stress (\\sigma_{cr}) : %8.4f MPa (Found at Episode %d)\n', best_Pcr, max_idx);
else
    fprintf('  Optimal Aspect Ratio (AR)   : %8.4f\n', best_AR);
    fprintf('  Optimal Thickness Ratio (TR): %8.4f\n', best_TR);
    fprintf('  Material Split (T1 : T2)    : %4.1f%% : %4.1f%%\n', best_TR*100, (1-best_TR)*100);
    fprintf('  Predicted Max Stress        : %8.4f MPa\n', best_Pcr);
end
fprintf('+--------------------------------------------------+\n\n');

% %--- 5. Generate Grid Sweep & Export to Single Excel ---
% fprintf('\nGenerating Grid Sweep Data for Excel Export...\n');
% AR_vec = 10:2:20;      % Aspect Ratio grid
% TR_vec = 0.2:0.2:0.8;  % Thickness Ratio grid
% 
% totalSteps = length(AR_vec) * length(TR_vec);
% 
% % Pre-allocate table structure to avoid MATLAB table expansion warnings
% resultsTable = table('Size', [totalSteps, 7], ...
%     'VariableTypes', {'double', 'double', 'double', 'double', 'double', 'double', 'double'}, ...
%     'VariableNames', {'AR', 'TR', 'Pcr_MPa', 'v_critical_mm', 'w_critical_mm', 'v_20pct_mm', 'w_20pct_mm'});
% 
% counter = 1;
% fprintf('Starting Grid Sweep (%d total iterations)...\n', totalSteps);
% 
% for ar_val = AR_vec
%     for tr_val = TR_vec
%         [pcr, v_crit, w_crit, v_20, w_20] = evaluate_column(model, ar_val, tr_val);
% 
%         % Populate pre-allocated table row directly
%         resultsTable(counter, :) = {ar_val, tr_val, pcr, v_crit, w_crit, v_20, w_20};
% 
%         fprintf('Grid [%d/%d] | TR = %.2f | AR = %.2f -> Pcr = %.4f MPa | v_cr = %.4f | w_cr = %.4f | v_20 = %.4f | w_20 = %.4f mm\n', ...
%             counter, totalSteps, tr_val, ar_val, pcr, v_crit, w_crit, v_20, w_20);
% 
%         counter = counter + 1;
%         drawnow;
%     end
% end
% 
% % Export to Excel
% % excelFileName = 'Buckling_Column_Unified_Results.xlsx';
% % excelFileName = 'Buckling_Column_TPU+SoftGa_Results.xlsx';
% excelFileName = 'Buckling_Column_SoftGa+StiffGa.xlsx';
% writetable(resultsTable, excelFileName, 'Sheet', 'Buckling_Summary');
% fprintf('\nSuccess! Unified data exported cleanly to: %s\n', excelFileName);