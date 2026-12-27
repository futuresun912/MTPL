function results = sarcos_demo(csvPath,validationOnly)
%SARCOS_DEMO Evaluate both MATLAB solvers on the released sarcos_01 split.
%   addpath('bench'); sarcos_demo('results/sarcos_demo.csv');
% 600/200/200 per task: select by validation RMSE, refit on 800 and predict
% the 200 held-out observations once per estimator and feature family.
% This common split is not the PR 70/20/10 protocol or a ten-run mean.
% Linear candidates use 21 original features plus bias. The separately
% reported quadratic extension uses an explicit degree-2 polynomial map.
% Lambda columns use solver API order. MMTPL uses p=1 and has no K.
% Novel-only metrics ignore queries that exactly duplicate a training
% input in the same task. They are diagnostics and do not drive selection.
if nargin<1, csvPath=''; end
if nargin<2, validationOnly=false; end
root=fileparts(fileparts(mfilename('fullpath')));
oldpath=path; restore=onCleanup(@() path(oldpath)); %#ok<NASGU>
addpath(fullfile(root,'MTPL'),fullfile(root,'MMTPL'),fullfile(root,'bench'));
source=fullfile(root,'MTPL','sarcos_01.mat');
D=load(source,'trSet','vaSet');
names={'MTPL','MMTPL','Ridge'};
features={'minmax','standard','quadratic'};
% Candidate columns are log2 penalties in API order, then latent rank.
% First MTPL entry uses the released demo's lambda and K combination.
grid={[-10 6 -6 11; -10 0 -6 11; -10 -2 -6 11; -10 -6 -6 11; ...
       -10 -10 -6 11; -6 -2 -10 7; -2 -2 -6 7; -2 0 -2 7], ...
      [-10 0 -6 0; -10 -2 -6 0; -10 -6 -6 0; -10 -10 -6 0; ...
       -6 -2 -10 0; -2 -2 -6 0; -2 0 -2 0; 0 -4 -2 0], ...
      [0 0 0 0]};
% Test a small subset under standard scaling or degree-2 expansion.
subset={1:8,1:8,1; [3 4],[2 8],1; [3 4],[2 8],1};
results=struct([]); chosen=zeros(2,3); scores=inf(2,3);
for h=1:3
    family=1+(h==3);
    [X,y,Q]=scale_data(D.trSet,D.vaSet.X,features{h});
    [local,joint,neighbors]=network_graph(X,Q,5,.01);
    for m=1:3
        for j=subset{h,m}
            trial=evaluate(m,names{m},features{h},grid{m}(j,:),X,y,Q,...
                D.vaSet.Y,local,joint,neighbors,'validation');
            results=[results;trial]; %#ok<AGROW>
            if trial.rmse<scores(family,m)
                scores(family,m)=trial.rmse; chosen(family,m)=numel(results);
            end
        end
    end
end
if ~validationOnly
    % Access test features and labels only after all selections are fixed.
    H=load(source,'teSet');
    train.X=cellfun(@vertcat,D.trSet.X,D.vaSet.X,'UniformOutput',false);
    train.Y=cellfun(@vertcat,D.trSet.Y,D.vaSet.Y,'UniformOutput',false);
    for h=1:3
        family=1+(h==3);
        if ~any(strcmp({results(chosen(family,:)).features},features{h})), continue; end
        [X,y,Q]=scale_data(train,H.teSet.X,features{h});
        [local,joint,neighbors]=network_graph(X,Q,5,.01);
        for m=1:3
            config=results(chosen(family,m));
            if ~strcmp(config.features,features{h}), continue; end
            p=[log2(max(realmin,[config.lambda1,config.lambda2,config.lambda3])),config.rank];
            test=evaluate(m,names{m},features{h},p,X,y,Q,H.teSet.Y,...
                          local,joint,neighbors,'test');
            results=[results;test]; %#ok<AGROW>
        end
    end
end
if ~isempty(csvPath)
    fid=fopen(csvPath,'w'); assert(fid>=0,'Cannot open results file.');
    guard=onCleanup(@() fclose(fid)); %#ok<NASGU>
    fprintf(fid,'%s\n',strjoin(fieldnames(results),','));
    for j=1:numel(results)
        v=struct2cell(results(j));
        fprintf(fid,'%s,%s,%s',v{1:3});
        fprintf(fid,',%.15g',v{4:end});
        fprintf(fid,'\n');
    end
end
end

function [X,y,Q]=scale_data(train,query,features)
T=numel(train.X); X=cell(T,1); y=X; Q=X;
for t=1:T
    U=double(train.X{t}); V=double(query{t});
    if strcmp(features,'minmax')
        lo=min(U,[],1); width=max(U,[],1)-lo;
    else
        lo=mean(U,1); width=std(U,1,1);
    end
    width(width==0)=1;
    X{t}=transform((U-lo)./width,features)';
    Q{t}=transform((V-lo)./width,features)';
    y{t}=double(train.Y{t}(:)');
end
end

function F=transform(X,features)
% For quadratic features, F*F' equals (1 + X*X'/d).^2.
if strcmp(features,'quadratic')
    d=size(X,2); [i,j]=find(triu(true(d),1));
    F=[sqrt(2/d)*X, X.^2/d, (sqrt(2)/d)*(X(:,i).*X(:,j))];
else
    F=X;
end
F=[F,ones(size(F,1),1)];
end

function row=evaluate(m,name,features,p,X,y,Q,target,local,joint,neighbors,phase)
l=2.^p(1:3); K=p(4);
opts=struct('init',m,'smooth',.05,'nIterOut',10,'nIterGraph',1,...
            'nIterIn',10,'absTol',1e-5,'flagEta','line','dbFlag',false,...
            'ridge',.1);
if strcmp(features,'quadratic')
    opts.cgSteps=10; opts.nIterOut=4; opts.nIterIn=5;
end
clock=tic;
if m==1
    [theta,stats]=Least_MTPL(X,y,local,l(1),l(2),l(3),K,opts);
elseif m==2
    [theta,stats]=Least_MMTPL(X,y,joint,l(1),l(2),l(3),opts);
else
    l=[0 0 0]; stats.Fval=NaN; theta=cell(size(X));
    for t=1:numel(X)
        U=X{t}; b=(U*U'+opts.ridge*eye(size(U,1)))\(U*y{t}');
        theta{t}=repmat(b,1,size(U,2));
    end
end
fitTime=toc(clock);
clock=tic;
if m==3
    pred=cellfun(@(A,U) A(:,1)'*U,theta,Q,'UniformOutput',false);
else
    pred=network_predict(Q,theta,neighbors);
end
predictTime=toc(clock);
[r,n,a]=network_metrics(target,pred);
novelY=cell(size(target)); novelPred=cell(size(pred));
for t=1:numel(target)
    keep=~ismember(Q{t}',X{t}','rows');
    novelY{t}=target{t}(keep);
    novelPred{t}=pred{t}(keep);
end
[r0,n0,a0]=network_metrics(novelY,novelPred);
spread=sum(cellfun(@(A) sum(sum((A-mean(A,2)).^2)),theta));
total=sum(cellfun(@(A) sum(A(:).^2),theta));
row=struct('model',name,'phase',phase,'features',features,'n_columns',size(X{1},1),...
    'lambda1',l(1),'lambda2',l(2),'lambda3',l(3),'rank',K,'ridge',opts.ridge,...
    'n_train_per_task',numel(y{1}),'n_eval_per_task',numel(target{1}),...
    'outer_steps',numel(stats.Fval)-1,'initial_obj',stats.Fval(1),...
    'final_obj',stats.Fval(end),'within_task_fraction',spread/max(eps,total),...
    'rmse',r,'nmse',n,'mae',a,'fit_s',fitTime,'predict_s',predictTime,...
    'novel_count',sum(cellfun(@numel,novelY)),'novel_rmse',r0,'novel_nmse',n0,'novel_mae',a0);
fprintf('%s %s %s RMSE %.6f NMSE %.6f MAE %.6f fit %.3fs predict %.3fs\n',...
        name,phase,features,r,n,a,fitTime,predictTime);
end
