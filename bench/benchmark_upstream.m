function rows = benchmark_upstream(ijDir, prDir, csvPath, mode, repeats)
%BENCHMARK_UPSTREAM Compare the two releases under a fixed solver budget.
%   From the repository root, use the two upstream checkouts below.
%   https://github.com/JiankunWang912/MTPL  02ba30ea02e8d24f35b724d3f07bb581d63009e3
%   https://github.com/JiankunWang912/MMTPL d5181dc0b0f87a887d353ac5b5c2631e8a079829
%   addpath('bench')
%   benchmark_upstream('../MTPL','../MMTPL','results/timing.csv')
% Supply the folders containing the unmodified Least_MTPL.m (IJCAI) and
% Least_MMTPL.m (PR). Either folder can be '' to skip that study. The toy
% inputs in this repo must match those of the upstream release. No data
% preparation, file I/O or diagnostics outside the solvers are timed.
% A temporary, renamed copy of each upstream solver uses randn for standard
% normals, sum(X(:)) for sum(X,'all'), and a dense BLAS implementation of
% pdist2(X,X). This avoids dependencies on the Statistics toolbox. Timing
% refers to these compatible copies and does not measure stock MATLAB.
% The methods preserve the same initial state and objective, but can take
% different update steps. Speedup is a fixed-budget measurement, not time
% to convergence. train_rmse is pooled over the training observations.
% theta_rel_error is Frobenius error divided by the true coefficient norm.
% Optional mode 'original' runs only the references. Default is 'both'.
if nargin < 3, csvPath = ''; end
if nargin < 4, mode = 'both'; end
if nargin < 5, repeats = 5; end
assert(any(strcmp(mode,{'both','original'})) && repeats>=1 && repeats==floor(repeats));
assert(~isempty(ijDir) || ~isempty(prDir),'Provide at least one upstream folder.');
root = fileparts(fileparts(mfilename('fullpath')));
priorPath = path; priorRng = rng;
scratch = tempname;
mkdir(scratch);
restore = onCleanup(@() cleanup_bench(priorPath,priorRng,scratch)); %#ok<NASGU>
addpath(fullfile(root,'MTPL'),fullfile(root,'MMTPL'),scratch,'-begin');
names = {'MTPL','MMTPL'};
dirs = {ijDir,prDir};
files = {'toyData.mat','toyData_Syn.mat'};
lambdas = {[4,256,64],[64,1/16,1/4]};
opts = struct('init',0,'nIterOut',3,'nIterGraph',3,'nIterIn',12,...
              'absTol',0,'dbFlag',false,'flagEta','line','eta',1e-5);
nImpl = 1 + strcmp(mode,'both');
rows = struct([]);
for m = 1:2
    if isempty(dirs{m}), continue; end
    model = names{m};
    orig = ['Least_' model];
    ref = ['bench_reference_' model];
    make_reference(fullfile(dirs{m},[orig '.m']),orig,ref,scratch);
    dataFile = fullfile(root,model,files{m});
    D = load(dataFile);
    args = [{D.data,D.target,D.S},num2cell(lambdas{m})];
    if m == 1, args{end+1} = 6; end
    args{end+1} = opts;
    methods = {ref,orig};
    timings = zeros(repeats,nImpl);
    % Warm up each solver once. Reverse the order every second timed pair.
    for rep = 0:repeats
        seq = 1:nImpl;
        if mod(rep,2)==0, seq=fliplr(seq); end
        for impl = seq
            rng('default');
            run = str2func(methods{impl});
            start = tic;
            if m == 1
                [theta,stats,A,B,G] = run(args{:});
            else
                [theta,stats,A,B] = run(args{:});
                G = [];
            end
            elapsed = toc(start);
            assert(numel(stats.Fval)==opts.nIterOut+1,'Unexpected outer iteration count.');
            assert(all(isfinite(stats.Fval)),'Non-finite objective.');
            if rep > 0, timings(rep,impl)=elapsed; end
            if rep ~= repeats, continue; end
            [obj,fit,err] = check_objective(D,theta,A,B,G,lambdas{m});
            assert(abs(obj-stats.Fval(end)) <= 1e-7*max(1,abs(obj)),...
                   'Terminal objective does not match the returned model.');
            startVal(impl)=stats.Fval(1); %#ok<AGROW>
            finalVal(impl)=obj; %#ok<AGROW>
            trainFit{impl}=fit; %#ok<AGROW>
            thetaError(impl)=err; %#ok<AGROW>
        end
    end
    assert(abs(startVal(1)-startVal(nImpl))<=1e-9*max(1,startVal(1)),...
           'Initialization mismatch. Check the order of RNG draws.');
    seconds = median(timings,1);
    labels = {'upstream_compat','optimized'};
    for j=1:nImpl
        i=numel(rows)+1;
        rows(i).model=model;
        rows(i).solver=labels{j};
        rows(i).tasks=numel(D.data);
        rows(i).observations=sum(cellfun(@numel,D.target));
        rows(i).outer=opts.nIterOut;
        rows(i).graph=opts.nIterGraph;
        rows(i).inner=opts.nIterIn;
        rows(i).initial_obj=startVal(j);
        rows(i).final_obj=finalVal(j);
        rows(i).train_rmse=sqrt(mean((trainFit{j}-vertcat_rows(D.target)).^2));
        rows(i).theta_rel_error=thetaError(j);
        rows(i).max_fit_delta=max(abs(trainFit{j}-trainFit{1}));
        rows(i).median_s=seconds(j);
        rows(i).speedup=seconds(1)/seconds(j);
        for r=1:repeats, rows(i).(sprintf('seconds_%d',r))=timings(r,j); end
        fprintf('%s %-15s %.6g -> %.6g, %.5f s, %.2fx, fit delta %.5g\n',...
                model,labels{j},startVal(j),finalVal(j),seconds(j),...
                rows(i).speedup,rows(i).max_fit_delta);
    end
end
if ~isempty(csvPath)
    fid = fopen(csvPath,'w'); assert(fid>=0,'Cannot open benchmark CSV.');
    closeFile = onCleanup(@() fclose(fid)); %#ok<NASGU>
    fprintf(fid,'%s\n',strjoin(fieldnames(rows),','));
    for row=rows
        vals = struct2cell(row);
        fprintf(fid,'%s,%s',row.model,row.solver);
        fprintf(fid,',%.15g',vals{3:end});
        fprintf(fid,'\n');
    end
end
end

function [obj,fit,err] = check_objective(D,theta,A,B,G,l)
% Calculate the nonsmoothed objective using only the returned parameters.
pred=cell(size(D.data));
for t=1:numel(pred)
    pred{t}=sum(D.data{t}.*theta{t},1);
end
fit=vertcat_rows(pred);
obj=sum((fit-vertcat_rows(D.target)).^2);
err=norm([theta{:}]-[D.theta{:}],'fro')/norm([D.theta{:}],'fro');
if ~isempty(G)
    obj=obj+l(1)*(sum(A(:).^2)+sum(cellfun(@(x) sum(x(:).^2),B)));
    for t=1:numel(G)
        obj=obj+l(2)*fusion(G{t}(:,2:end),D.S{t})+l(3)*sum(abs(G{t}(:)));
    end
else
    B=[B{:}];
    obj=obj+l(1)*sum(sqrt(sum(A.^2,2)))+l(2)*fusion(B,D.S)+l(3)*sum(abs(B(:)));
end
end

function val=fusion(C,S)
[i,j,w]=find(S);
val=sqrt(sum((C(:,i)-C(:,j)).^2,1))*w;
end

function v=vertcat_rows(X)
v=cellfun(@(x) x(:),X(:),'UniformOutput',false);
v=vertcat(v{:});
end

function make_reference(src,oldName,newName,scratch)
code=fileread(src);
code=strrep(code,oldName,newName);
code=strrep(code,'normrnd(0,1,','randn(');
code=strrep(code,'pdist2(','dense_self_distances(');
code=regexprep(code,'sum\((S[^\n;]+),''all''\)','sum_entries($1)');
assert(isempty(strfind(code,',''all''')),'Unsupported upstream sum syntax.');
fid=fopen(fullfile(scratch,[newName '.m']),'w');
assert(fid>=0,'Cannot create temporary benchmark copy.');
fprintf(fid,'%s\n',code);
fprintf(fid,'%s\n',...
  'function s=sum_entries(x)',...
  's=sum(x(:));',...
  'end',...
  'function d=dense_self_distances(x,y,metric)',...
  'q=sum(x.^2,2);',...
  'd=max(0,bsxfun(@plus,q,q'')-2*(x*y''));',...
  'd(1:size(d,1)+1:end)=0;',...
  'if nargin<3, d=sqrt(d); else, assert(strcmp(metric,''squaredeuclidean'')); end',...
  'end');
fclose(fid);
rehash;
end

function cleanup_bench(priorPath,priorRng,scratch)
clear bench_reference_MTPL bench_reference_MMTPL
path(priorPath);
rng(priorRng);
rmdir(scratch,'s');
end
