function run_tests()
%RUN_TESTS Offline numerical checks for both methods.
root=fileparts(mfilename('fullpath'));
old=path; restore=onCleanup(@()path(old)); %#ok<NASGU>
addpath(fullfile(root,'MTPL'),fullfile(root,'MMTPL'),fullfile(root,'bench'));
test_mtpl_components();
test_mmtpl();
test_network_helpers();
test_warmup();
% Exercise both the direct and the matrix-free MTPL normal equations.
oldrng=rng; restore_rng=onCleanup(@()rng(oldrng)); %#ok<NASGU>
rng(111); X={randn(4,15),randn(4,8)}; y={randn(15,1),randn(1,8)};
S={sparse(15,15),sparse(8,8)};
for m=[0 100]
    opts=struct('maxDirect',m,'nIterOut',4,'nIterIn',4,'init',0,'absTol',0);
    before=rng;
    [theta,s,A,B,G]=Least_MTPL(X,y,S,.1,.1,.1,3,opts);
    assert(isequal(before,rng));
    assert(numel(s.Fval)==5 && all(diff(s.Fval)<=1e-8));
    for t=1:2
        assert(norm(theta{t}-(A+B{t})*(G{t}(:,1)+G{t}(:,2:end)),'fro')<1e-10);
    end
end
disp('All MATLAB/Octave checks passed.');
end
