function rows=mtpl_sarcos(csvPath,validationOnly,mode)
%MTPL_SARCOS Compare linear MTPL starts on the released SARCOS holdout.
%   addpath('bench'); mtpl_sarcos('results/mtpl_sarcos.csv');
%   mtpl_sarcos('results/validation.csv',true); % never loads the test set
%   mtpl_sarcos('results/mtpl_local.csv',false,'local');
%   mtpl_sarcos('results/mtpl_global.csv',false,'global');
% In full mode the first row uses the previous linear validation winner
% from sarcos_demo. Ablations select their own start using the same
% residual-start grid and iteration limits, without the older reference.
% Candidate windows concern initialization only. Both the training graph
% and prediction use five neighbors including ties. The unoptimized
% initial parameter predictions are scored as a separate diagnostic.
% Each task has 600 training, 200 validation and 200 test examples.
if nargin<1, csvPath=''; end
if nargin<2, validationOnly=false; end
if nargin<3, mode='full'; end
assert(any(strcmp(mode,{'full','local','global'})),'Unknown ablation mode.');
root=fileparts(fileparts(mfilename('fullpath')));
prior=path; guard=onCleanup(@()path(prior)); %#ok<NASGU>
addpath(fullfile(root,'MTPL'),fullfile(root,'bench'));
source=fullfile(root,'MTPL','sarcos_01.mat');
D=load(source,'trSet','vaSet');
% Columns: scale (1=min-max, 2=standard), residual window, local ridge,
% log2 fusion weight. The other penalties and rank are fixed across rows.
grid=[1   0 0     -2;
      1  96 .003  -2;
      1 192 .003  -2;
      1 192 .003  -6;
      1 192 .01   -2;
      1 384 .003  -2;
      2 192 .3    -2;
      2 192 .3    -6;
      2 384 .1    -6];
rows=struct([]);
lastScale=0;
ids=1:size(grid,1);
if strcmp(mode,'local')
    ids=2:size(grid,1);
elseif strcmp(mode,'global')
    % The global model has no local residuals, local ridge, or network
    % penalty. All candidates within each scaling are exactly equivalent.
    ids=[3 7];
end
for j=ids
    a=grid(j,:);
    if lastScale~=a(1)
        batch=prepare(D.trSet,D.vaSet.X,a(1));
        lastScale=a(1);
    end
    row=assess(batch,D.vaSet.Y,a,j,'validation',mode);
    rows=[rows;row]; %#ok<AGROW>
end
[~,pick]=min([rows.rmse]); winner=ids(pick);
fprintf('Selected validation row %d.\n',winner);
if ~validationOnly
    % Freeze the configuration before any held-out inputs are loaded.
    locked=winner;
    if strcmp(mode,'full'), locked=unique([1 winner]); end
    H=load(source,'teSet');
    train.X=cellfun(@vertcat,D.trSet.X,D.vaSet.X,'UniformOutput',false);
    train.Y=cellfun(@vertcat,D.trSet.Y,D.vaSet.Y,'UniformOutput',false);
    lastScale=0;
    for j=locked
        a=grid(j,:);
        if lastScale~=a(1)
            batch=prepare(train,H.teSet.X,a(1));
            lastScale=a(1);
        end
        row=assess(batch,H.teSet.Y,a,j,'test',mode);
        rows=[rows;row]; %#ok<AGROW>
    end
end
if ~isempty(csvPath)
    fid=fopen(csvPath,'w'); assert(fid>=0,'Cannot open result file.');
    closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
    fprintf(fid,'%s\n',strjoin(fieldnames(rows),','));
    for j=1:numel(rows)
        v=struct2cell(rows(j));
        fprintf(fid,'%s,%s,%s',v{1:3});
        fprintf(fid,',%.15g',v{4:end});
        fprintf(fid,'\n');
    end
end
end

function b=prepare(train,query,scale)
T=numel(train.X);
for t=1:T
    X=train.X{t}; Q=query{t};
    if scale==1
        lo=min(X); width=max(X)-lo;
    else
        lo=mean(X); width=std(X,1,1);
    end
    width(width==0)=1;
    b.X{t}=[(X-lo)./width,ones(size(X,1),1)]';
    b.Q{t}=[(Q-lo)./width,ones(size(Q,1),1)]';
    b.y{t}=train.Y{t}(:)';
    b.novel{t}=~ismember(Q,X,'rows');
end
[b.S,~,b.N]=network_graph(b.X,b.Q,5,.01);
end

function row=assess(b,target,a,j,phase,mode)
scales={'minmax','standard'};
opts=struct('mode',mode,'init',1,'ridge',.1,'smooth',.05,'nIterOut',10,'nIterIn',10,...
    'nIterGraph',1,'keepStart',true,'absTol',1e-5,'flagEta','line');
if a(2)>0
    opts.init=3; opts.localWindow=a(2); opts.localRidge=a(3);
    opts.maxDirect=0; opts.cgSteps=4; opts.nIterOut=2; opts.nIterIn=5;
end
l=[2^-10,2^a(4),2^-6]; K=11;
[theta,s,~,~,G]=Least_MTPL(b.X,b.y,b.S,l(1),l(2),l(3),K,opts);
assert(all(isfinite(s.Fval)) && all(diff(s.Fval)<=1e-7));
if strcmp(mode,'global')
    assert(all(cellfun(@(z) nnz(z(:,2:end))==0,G)));
elseif strcmp(mode,'local')
    assert(all(cellfun(@(z) nnz(z(:,1))==0,G)));
end
clock=tic; pred=network_predict(b.Q,theta,b.N); predictTime=toc(clock);
[r,n,m]=network_metrics(target,pred);
p0=network_predict(b.Q,s.initialTheta,b.N);
[r0,n0,m0]=network_metrics(target,p0);
for t=1:numel(b.X)
    actual{t}=target{t}(b.novel{t}); %#ok<AGROW>
    forecast{t}=pred{t}(b.novel{t}); %#ok<AGROW>
end
[ru,nu,mu]=network_metrics(actual,forecast);
row=struct('phase',phase,'scaling',scales{a(1)},'mode',mode,'candidate',j,'init',opts.init,...
    'local_window',a(2),'local_ridge',a(3),'ridge',opts.ridge,...
    'lambda1',l(1),'lambda2',l(2),'lambda3',l(3),'rank',K,...
    'n_train_per_task',numel(b.y{1}),'n_eval_per_task',numel(target{1}),...
    'outer_steps',s.nIter,'inner_limit',opts.nIterIn,...
    'initial_obj',s.Fval(1),'final_obj',s.Fval(end),...
    'initial_rmse',r0,'initial_nmse',n0,'initial_mae',m0,...
    'rmse',r,'nmse',n,'mae',m,'start_s',s.initialTime,'fit_s',s.time,...
    'predict_s',predictTime,'novel_count',sum(cellfun(@numel,actual)),...
    'novel_rmse',ru,'novel_nmse',nu,'novel_mae',mu);
fprintf('%s %s %d RMSE %.6f -> %.6f NMSE %.6f MAE %.6f fit %.3fs\n',...
    phase,mode,j,r0,r,n,m,s.time);
end
