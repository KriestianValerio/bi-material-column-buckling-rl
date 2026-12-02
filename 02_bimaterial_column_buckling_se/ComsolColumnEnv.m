classdef ComsolColumnEnv < rl.env.MATLABEnvironment
    properties
        Model
        State = [0.5; 15]
        BestRecord
    end

    methods
        function this = ComsolColumnEnv(modelHandle)
            ObservationInfo = rlNumericSpec([2 1], ...
                'LowerLimit', [0.2; 10], ...
                'UpperLimit', [0.8; 20]);
            ObservationInfo.Name = 'Design State [TR; AR]';

            ActionInfo = rlNumericSpec([2 1], ...
                'LowerLimit', [0.2; 10], ...
                'UpperLimit', [0.8; 20]);
            ActionInfo.Name = 'Proposed Parameters [TR; AR]';

            this = this@rl.env.MATLABEnvironment(ObservationInfo, ActionInfo);
            this.Model = modelHandle;
            this.resetBestRecord();
        end

        function [Observation, Reward, IsDone, LoggedSignals] = step(this, Action)
            LoggedSignals = struct();

            TR_val = double(Action(1));
            AR_val = double(Action(2));

            fprintf('Testing TR = %.4f (Ratio %.1f:%.1f) | AR = %.2f ... ', ...
                TR_val, TR_val*10, (1-TR_val)*10, AR_val);

            [Pcr, ~, ~] = evaluate_column(this.Model, AR_val, TR_val);

            if isnan(Pcr) || isinf(Pcr)
                Reward = -500;
                fprintf('FAILED | Penalty Reward: -500\n');
            else
                Reward = Pcr;
                fprintf('OK | Pcr (Critical Stress): %.4f | Reward: %.4f\n', Pcr, Reward);

                if Reward > this.BestRecord.maxReward
                    fprintf('*** NEW BEST FOUND! TR=%.3f, AR=%.2f, Pcr=%.4f ***\n', ...
                        TR_val, AR_val, Pcr);
                    this.BestRecord.maxReward = Reward;
                    this.BestRecord.TR = TR_val;
                    this.BestRecord.AR = AR_val;
                    this.BestRecord.Pcr = Pcr;
                    assignin('base', 'bestOptimizationRecord', this.BestRecord);
                end
            end

            this.State = [TR_val; AR_val];
            Observation = this.State;
            IsDone = true; 
        end

        function InitialObservation = reset(this)
            init_TR = 0.2 + rand() * 0.6;
            init_AR = 10 + rand() * 10;
            this.State = [init_TR; init_AR];
            InitialObservation = this.State;
        end

        function resetBestRecord(this)
            this.BestRecord = struct('maxReward', -Inf, 'TR', 0, 'AR', 0, 'Pcr', 0);
        end
    end
end


% classdef ComsolColumnEnv < rl.env.MATLABEnvironment
% 
%     properties
% 
%         Model
% 
%         State = [0.5; 15]
% 
%         BestRecord
% 
%     end
% 
% 
% 
%     methods
% 
%         function this = ComsolColumnEnv(modelHandle)
% 
%             ObservationInfo = rlNumericSpec([2 1], ...
% 
%                 'LowerLimit', [0.2; 10], ...
% 
%                 'UpperLimit', [0.8; 20]);
% 
%             ObservationInfo.Name = 'Design State [TR; AR]';
% 
% 
% 
%             ActionInfo = rlNumericSpec([2 1], ...
% 
%                 'LowerLimit', [0.2; 10], ...
% 
%                 'UpperLimit', [0.8; 20]);
% 
%             ActionInfo.Name = 'Proposed Parameters [TR; AR]';
% 
% 
% 
%             this = this@rl.env.MATLABEnvironment(ObservationInfo, ActionInfo);
% 
%             this.Model = modelHandle;
% 
%             this.resetBestRecord();
% 
%         end
% 
% 
% 
%         function [Observation, Reward, IsDone, LoggedSignals] = step(this, Action)
% 
%             LoggedSignals = struct();
% 
% 
% 
%             TR_val = Action(1);
% 
%             AR_val = Action(2);
% 
% 
% 
%             fprintf('Testing TR = %.4f (Ratio %.1f:%.1f) | AR = %.2f ... ', ...
% 
%                 TR_val, TR_val*10, (1-TR_val)*10, AR_val);
% 
% 
% 
%             % Capture primary Pcr output for RL reward evaluation
% 
%             [Pcr, ~, ~] = evaluate_column(this.Model, AR_val, TR_val);
% 
% 
% 
%             if isnan(Pcr) || isinf(Pcr)
% 
%                 Reward = -500;
% 
%                 fprintf('FAILED | Penalty Reward: -500\n');
% 
%             else
% 
%                 Reward = Pcr;
% 
%                 fprintf('OK | Pcr (Critical Stress): %.4f | Reward: %.4f\n', Pcr, Reward);
% 
% 
% 
%                 if Reward > this.BestRecord.maxReward
% 
%                     fprintf('*** NEW BEST FOUND! TR=%.3f, AR=%.2f, Pcr=%.4f ***\n', ...
% 
%                         TR_val, AR_val, Pcr);
% 
%                     this.BestRecord.maxReward = Reward;
% 
%                     this.BestRecord.TR = TR_val;
% 
%                     this.BestRecord.AR = AR_val;
% 
%                     this.BestRecord.Pcr = Pcr;
% 
%                     assignin('base', 'bestOptimizationRecord', this.BestRecord);
% 
%                 end
% 
%             end
% 
% 
% 
%             this.State = [TR_val; AR_val];
% 
%             Observation = this.State;
% 
%             IsDone = true; 
% 
%         end
% 
% 
% 
%         function InitialObservation = reset(this)
% 
%             init_TR = 0.2 + rand() * 0.6;
% 
%             init_AR = 10 + rand() * 10;
% 
%             this.State = [init_TR; init_AR];
% 
%             InitialObservation = this.State;
% 
%         end
% 
% 
% 
%         function resetBestRecord(this)
% 
%             this.BestRecord = struct('maxReward', -Inf, 'TR', 0, 'AR', 0, 'Pcr', 0);
% 
%         end
% 
%     end
% 
% end