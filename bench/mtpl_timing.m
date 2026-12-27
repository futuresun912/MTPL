function times=mtpl_timing(csvPath,repeats)
%MTPL_TIMING Alternate fixed linear configurations from mtpl_sarcos.
% Time training, including initialization, on all 800 refit rows per task.
% Both methods use the same graph and penalties. The second configuration
% trades a more expensive start for fewer outer and inner iterations.
% This measures each selected fit, not equal iteration budgets, training
% to convergence, graph construction, hyperparameter search or inference.
if nargin<1, csvPath=''; end
if nargin<2, repeats=5; end
assert(isscalar(repeats) && repeats>=1 && repeats==fix(repeats));
root=fileparts(fileparts(mfilename('fullpath')));
prior=path; restore=onCleanup(@()path(prior)); %#ok<NASGU>
addpath(fullfile(root,'MTPL'),fullfile(root,'bench'));
D=load(fullfile(root,'MTPL','sarcos_01.mat'),'trSet','vaSet');
T=numel(D.trSet.X); X=cell(T,1); y=X;
for t=1:T
    U=[D.trSet.X{t};D.vaSet.X{t}];
    lo=min(U); width=max(U)-lo; width(width==0)=1;
    X{t}=[(U-lo)./width,ones(size(U,1),1)]';
    y{t}=[D.trSet.Y{t};D.vaSet.Y{t}]';
end
S=network_graph(X,[],5,.01);
o=struct('init',1,'ridge',.1,'smooth',.05,'nIterOut',10,'nIterIn',10,...
    'nIterGraph',1,'absTol',1e-5,'flagEta','line');
configs={o,o};
o.init=3; o.localWindow=192; o.localRidge=.003;
o.maxDirect=0; o.cgSteps=4; o.nIterOut=2; o.nIterIn=5;
configs{2}=o;
times=zeros(2*repeats,7);
for rep=0:repeats
    order=[1 2]; if mod(rep,2)==0, order=[2 1]; end
    for h=1:2
        j=order(h);
        cpu=cputime; clock=tic;
        [~,s]=Least_MTPL(X,y,S,2^-10,2^-2,2^-6,11,configs{j});
        elapsed=toc(clock); cpu=cputime-cpu;
        if rep==0, continue; end
        times(2*(rep-1)+h,:)=[rep,h,configs{j}.init,elapsed,cpu,s.Fval(1),s.Fval(end)];
        fprintf('Repeat %d, init %d: wall %.3f s, CPU %.3f s\n',rep,configs{j}.init,elapsed,cpu);
    end
end
if ~isempty(csvPath)
    fid=fopen(csvPath,'w'); assert(fid>=0,'Cannot open result file.');
    closer=onCleanup(@()fclose(fid)); %#ok<NASGU>
    fprintf(fid,'repeat,order,init,wall_s,cpu_s,initial_obj,final_obj\n');
    fprintf(fid,'%d,%d,%d,%.12g,%.12g,%.15g,%.15g\n',times');
end
end
