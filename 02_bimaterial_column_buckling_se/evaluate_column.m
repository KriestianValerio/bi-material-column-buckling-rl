function [Pcr, v_crit, w_crit, v_20, w_20] = evaluate_column(model, AR, TR)
% EVALUATE_COLUMN
% Robust Two-Pass Evaluation using Topological Component Coupling Operators (mphglobal)
% Pass 1: Solves sol4 (swept para 0->1) & sol2 (linear buckling) -> Pcr, lambda, v_20, w_20.
% Pass 2: Updates Study 5 sweep range to '0, lambda' and solves sol5 -> v_crit, w_crit.

Pcr = NaN; 
v_crit = NaN; w_crit = NaN; 
v_20 = NaN;   w_20 = NaN;

% Parameter bounds check
if TR < 0.2 || TR > 0.8 || AR < 10 || AR > 20
    return;
end

try
    % --- 1. Set Geometry Parameters ---
    model.param.set('AR', sprintf('%f', AR));
    model.param.set('TR', sprintf('%f', TR));

    % --- 2. Rebuild Geometry & Quad Mesh ---
    try
        model.geom('geom1').runAll;
    catch ME_geom
        fprintf('   [Warning] Geometry update failed for AR=%.2f, TR=%.2f: %s\n', AR, TR, ME_geom.message);
        return;
    end

    try
        model.mesh('mesh1').run;
    catch ME_mesh
        fprintf('   [Warning] Quad mesh generation failed for AR=%.2f, TR=%.2f\n', AR, TR);
        return;
    end

    % --- 3. PASS 1: Swept Preload (sol4) & Linear Buckling (sol2) ---
    try
        model.sol('sol4').runAll; 
    catch ME_sol4
        fprintf('   [Warning] sol4 failed for AR=%.2f, TR=%.2f: %s\n', AR, TR, ME_sol4.message);
        return; 
    end

    try
        model.sol('sol2').runAll; 
    catch ME_sol2
        fprintf('   [Warning] sol2 failed for AR=%.2f, TR=%.2f: %s\n', AR, TR, ME_sol2.message);
        return; 
    end

    % --- 4. Extract 20% Reference Displacements at para = 1 from sol4 ---
    try
        model.result.dataset('dset_sol4').set('solution', 'sol4');
    catch
        model.result.dataset.create('dset_sol4', 'Solution');
        model.result.dataset('dset_sol4').set('solution', 'sol4');
    end

    try
        % Lateral displacement (v) at mid-height cross-section via aveop2
        v20_val = mphglobal(model, 'aveop2(v)', 'dataset', 'dset_sol4', 'outersolnum', 'end');
        v_20 = v20_val(end);

        % Axial displacement (w) at top boundary face via maxop2
        w20_val = mphglobal(model, 'maxop2(w)', 'dataset', 'dset_sol4', 'outersolnum', 'end');
        w_20 = w20_val(end);
    catch ME_eval20
        fprintf('   [Warning] Failed to extract 20%% strain displacements from sol4: %s\n', ME_eval20.message);
    end

    % --- 5. Extract Critical Load Factor (lambda) & Stress (Pcr) ---
    try
        model.result.dataset('dset_sol2').set('solution', 'sol2');
    catch
        model.result.dataset.create('dset_sol2', 'Solution');
        model.result.dataset('dset_sol2').set('solution', 'sol2');
    end

    try
        lambda_vals = mphglobal(model, 'solid.mue1', 'dataset', 'dset_sol2');
        pos_lambda = lambda_vals(lambda_vals > 0 & ~isnan(lambda_vals) & ~isinf(lambda_vals));
        if isempty(pos_lambda)
            return;
        end
        lambda = min(pos_lambda);
    catch
        lambda_vals = mphglobal(model, 'lambda', 'dataset', 'dset_sol2');
        lambda = min(lambda_vals(lambda_vals > 0));
    end

    % Evaluate pre-stress specifically at para = 1 step
    expr_Pcr = 'lambda * abs(aveop1(withsol(''sol4'', solid.sz, setval(para, 1)))) / 1e6';
    Pcr_vals = mphglobal(model, expr_Pcr, 'dataset', 'dset_sol2');
    pos_Pcr = Pcr_vals(Pcr_vals > 0 & ~isnan(Pcr_vals) & ~isinf(Pcr_vals));
    if ~isempty(pos_Pcr)
        Pcr = min(pos_Pcr);
    end

    % --- 6. PASS 2: Ramped Displacement Sweep via Study 5 (sol5) ---
    try
        try
            studyTag = char(model.sol('sol5').studyTag());
        catch
            studyTag = 'std5';
        end

        model.study(studyTag).feature('stat').set('plist', sprintf('0, %f', lambda));
        model.sol('sol5').runAll;

        try
            model.result.dataset('dset_sol5').set('solution', 'sol5');
        catch
            model.result.dataset.create('dset_sol5', 'Solution');
            model.result.dataset('dset_sol5').set('solution', 'sol5');
        end

        % Extract critical lateral displacement (v) at mid-height via aveop2
        vc_val = mphglobal(model, 'aveop2(v)', 'dataset', 'dset_sol5', 'outersolnum', 'end');
        v_crit = vc_val(end);

        % Extract critical axial displacement (w) at top boundary via maxop2
        wc_val = mphglobal(model, 'maxop2(w)', 'dataset', 'dset_sol5', 'outersolnum', 'end');
        w_crit = wc_val(end);

    catch ME_sol5
        fprintf('   [Warning] sol5 execution or point displacement extraction failed: %s\n', ME_sol5.message);
    end
catch ME_global
    fprintf('evaluate_column error: %s\n', ME_global.message);
end
end