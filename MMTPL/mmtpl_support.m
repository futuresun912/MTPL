function rows=mmtpl_support(out)
%MMTPL_SUPPORT Extra synthetic support study with held-out graph vertices.
% Use mmtpl_synthetic() for the published parameter setting. Here we select
% penalties by prediction on unseen vertices, then refit on the whole toy
% graph. The graph is supplied by the dataset. It reveals sample clusters.
% Labels of the held-out vertices do not affect the fit or its initialization.
% No ground-truth coefficient, mask or task grouping enters model selection.
root=fileparts(fileparts(mfilename('fullpath')));
old=path; restore=onCleanup(@()path(old)); %#ok<NASGU>
addpath(fullfile(root,'MMTPL'),fullfile(root,'bench'));
if nargin==0, out=fullfile(root,'results'); end
if ~exist(out,'dir'), mkdir(out); end
D=load(fullfile(root,'MMTPL','toyData_Syn.mat'),'data','target','S');
T=numel(D.data); train=cell(1,T); val=cell(1,T); edge=cell(1,T);
trainY=cell(1,T); valY=cell(1,T);
rng0=rng; guard=onCleanup(@()rng(rng0)); %#ok<NASGU>
rng(61000,'twister');
keep=[]; offset=1;
for t=1:T
    n=size(D.data{t},2);
    sample=offset+(1:n);
    order=randperm(n); nval=round(.2*n);
    held=order(1:nval); seen=order(nval+1:end);
    train{t}=D.data{t}(:,seen); trainY{t}=D.target{t}(seen);
    val{t}=D.data{t}(:,held); valY{t}=D.target{t}(held);
    edge{t}=D.S(sample(held),sample(seen));
    assert(all(sum(edge{t},2)>0),'A validation vertex has no training neighbors.');
    keep=[keep,offset,sample(seen)]; %#ok<AGROW>
    offset=offset+n+1;
end
% Keep A at the published 64. Vary graph and B penalties on the paper grid.
opts=struct('cliqueMoves',true,'init',3,'absTol',1e-3,'nIterOut',1000,'nIterIn',30);
penalty=[4 .25;4 1;4 4;4 16;16 .25;16 1;16 4;16 16];
loss=zeros(sum(cellfun(@numel,valY)),size(penalty,1));
for j=1:size(penalty,1)
    w=penalty(j,:);
    theta=Least_MMTPL(train,trainY,D.S(keep,keep),64,w(1),w(2),opts);
    pred=network_predict(val,theta,edge);
    residual=[pred{:}]-[valY{:}];
    loss(:,j)=residual(:).^2;
end
mse=mean(loss,1); se=std(loss,0,1)/sqrt(size(loss,1));
[~,best]=min(mse);
% A one-standard-error rule prefers the strongest B sparsity penalty.
% Among equal B penalties select the smaller validation loss.
eligible=find(mse<=mse(best)+se(best));
eligible=eligible(penalty(eligible,2)==max(penalty(eligible,2)));
[~,at]=min(mse(eligible)); selected=eligible(at);
fd=fopen(fullfile(out,'mmtpl_support_validation.csv'),'w'); assert(fd>=0);
closeVal=onCleanup(@()fclose(fd)); %#ok<NASGU>
fprintf(fd,'lambdaA,lambdaGraph,lambdaB,validation_mse,se,selected\n');
for j=1:size(penalty,1)
    fprintf(fd,'64,%g,%g,%.15g,%.15g,%d\n',penalty(j,:),mse(j),se(j),j==selected);
end
% Compare both optimizers at the same selected parameters. The first row
% also reproduces the released parameters without the new acceleration.
options=[1/16 .25 0;penalty(selected,:) 0;penalty(selected,:) 1];
labels={'paper_parameters','validation_selected','validation_clique'};
rows=struct([]);
truth=load(fullfile(root,'MMTPL','toyData_Syn.mat'),'Bt','theta','A');
expected=[truth.Bt{:}];
n=cellfun(@numel,D.target); n=n(:)';
idx=1+cumsum([0 n(1:end-1)+1]);
taskGroups=expected(:,idx); expected(:,idx)=[];
for j=1:size(options,1)
    opts.cliqueMoves=logical(options(j,3));
    [model,s,A,B]=Least_MMTPL(D.data,D.target,D.S,64,options(j,1),options(j,2),opts);
    assert(all(isfinite(s.Fval)) && all(diff(s.Fval)<=1e-8));
    F=[B{:}]; globalB=F(:,idx); F(:,idx)=[];
    mask=expected~=0; guess=F~=0;
    tp=nnz(mask & guess);
    rows(j).model=labels{j};
    rows(j).lambdaA=64; rows(j).lambdaGraph=options(j,1); rows(j).lambdaB=options(j,2);
    rows(j).local_nnz=nnz(guess); rows(j).true_local_nnz=nnz(mask);
    rows(j).precision=tp/max(1,nnz(guess));
    rows(j).recall=tp/nnz(mask);
    rows(j).local_f1=2*tp/(nnz(guess)+nnz(mask));
    rows(j).theta_relative=norm([model{:}]-[truth.theta{:}],'fro')/norm([truth.theta{:}],'fro');
    rows(j).row_support_exact=isequal(any(A~=0,2),any(truth.A~=0,2));
    rows(j).task_separation=separation(globalB,taskGroups);
    gaps=zeros(T,1);
    for t=1:T
        gaps(t)=separation(B{t}(:,2:end),truth.Bt{t}(:,2:end));
    end
    rows(j).min_sample_separation=min(gaps);
    rows(j).objective=s.Fval(end); rows(j).iterations=s.nIter;
    rows(j).clique_steps=s.cliqueSteps; rows(j).clique_ratio=s.cliqueRatio;
    rows(j).time_s=s.time;
    fprintf('%s: precision %.4f recall %.4f F1 %.4f rel.err. %.5g\n',...
        labels{j},rows(j).precision,rows(j).recall,rows(j).local_f1,rows(j).theta_relative);
end
fd2=fopen(fullfile(out,'mmtpl_support.csv'),'w'); assert(fd2>=0);
closeResults=onCleanup(@()fclose(fd2)); %#ok<NASGU>
fprintf(fd2,'%s\n',strjoin(fieldnames(rows),','));
for row=rows
    v=struct2cell(row);
    fprintf(fd2,'%s',row.model); fprintf(fd2,',%.15g',v{2:end}); fprintf(fd2,'\n');
end
end

function gap=separation(F,target)
% A positive gap means every within-group distance is below every other one.
[ii,jj]=find(triu(true(size(F,2)),1));
same=all(target(:,ii)==target(:,jj),1);
dist=sqrt(sum((F(:,ii)-F(:,jj)).^2,1));
gap=min(dist(~same))-max(dist(same));
end
