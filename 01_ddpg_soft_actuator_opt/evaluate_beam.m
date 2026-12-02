function [angle_deg, max_stress_MPa] = evaluate_beam(model, L_L_m, L_W_m)
% Geometric validity check
if L_W_m >= 0.0095
    angle_deg = NaN; max_stress_MPa = NaN; return;
end

try
    % 1. Update Global Parameters
    model.param.set('para', '1');
    model.param.set('L_L', sprintf('%f[m]', L_L_m));
    model.param.set('L_W', sprintf('%f[m]', L_W_m));

    % 2. Rebuild Geometry & Mesh
    model.geom('geom1').run;
    model.mesh('mesh1').run;

    % 3. Clear solution cache & re-run Study
    model.sol('sol1').clearSolution;
    model.study('std1').run;

    % 4. Query peak von Mises stress directly in Pascals
    max_stress_Pa = mphmax(model, 'solid.mises', 3, 'dataset', 'dset1', 'solnum', 'end');

    % 5. Query 'angle' variable directly from dataset (in radians)
    angle_val = mphmax(model, 'angle', 3, 'dataset', 'dset1', 'solnum', 'end');

    % Direct radian-to-degree conversion
    angle_deg = rad2deg(angle_val);

    % 6. Convert Stress Units to MPa
    max_stress_MPa = max_stress_Pa / 1e6;

catch ME
    fprintf('evaluate_beam error: %s\n', ME.message);
    angle_deg = NaN; max_stress_MPa = NaN;
end
end