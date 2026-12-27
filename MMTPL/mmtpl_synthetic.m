function rows = mmtpl_synthetic()
%MMTPL_SYNTHETIC Evaluate the released PR 2025 toy dataset and Fig. 4 ablation.
%   From the repository root: addpath('MMTPL'); rows = mmtpl_synthetic();
%   No true coefficient or group label is passed to either fit. The graph
%   is part of the experiment and contains within-task cluster information.
%   ARI is adjusted Rand index. For each diagnostic, k equals the number
%   of distinct true coefficient vectors. Cluster identities are hidden.
%   local_ap is tie-aware average precision of |B_local| over *all* entries.
%   local_support_f1 uses exact nonzeros, with no magnitude threshold.
%   All errors below refer to synthetic parameter recovery / in-sample fit.
root = fileparts(fileparts(mfilename('fullpath')));
previous = path; restore = onCleanup(@()path(previous)); %#ok<NASGU>
addpath(fullfile(root,'MTPL'),fullfile(root,'MMTPL'),fullfile(root,'bench'));
D=load(fullfile(root,'MMTPL','toyData_Syn.mat'));
out=fullfile(root,'results');
if ~exist(out,'dir'), mkdir(out); end
% Reproduce paper lambda1=2^-4, lambda2=2^-2, lambda3=2^6 in API order.
opts=struct('init',3,'nIterIn',30,'nIterOut',1000,'absTol',1e-3,...
            'p',1,'nIterGraph',1,'smooth',1e-3);
names={'MMTPL','fixed_A_ones'};
rows=struct([]);
h=fopen(fullfile(out,'mmtpl_trace.csv'),'w'); assert(h>=0);
closeTrace=onCleanup(@()fclose(h)); %#ok<NASGU>
fprintf(h,'model,iteration,objective,sse,A_penalty,graph_penalty,B_penalty\n');
for m=1:2
    opts.fixedA=m==2;
    [theta,st,A,B]=Least_MMTPL(D.data,D.target,D.S,64,1/16,1/4,opts);
    assert(all(isfinite(st.Fval)) && all(diff(st.Fval)<=1e-8));
    for k=1:numel(st.Fval)
        fprintf(h,'%s,%d,%.15g,%.15g,%.15g,%.15g,%.15g\n',...
            names{m},k-1,st.Fval(k),st.terms(k,:));
    end
    if opts.fixedA, assert(all(A(:)==1)); end
    n=cellfun(@numel,D.target); n=n(:)'; T=numel(B);
    offset=1+cumsum([0 n(1:end-1)+1]);
    F=[B{:}]; F0=[D.Bt{:}];
    G=F(:,offset); G0=F0(:,offset);
    F(:,offset)=[]; F0(:,offset)=[];
    b=mean_models(B); truth=[D.theta{:}]; fit=[theta{:}];
    residual=sum([D.data{:}].*fit,1)-[D.target{:}];
    assert(abs(sum(residual.^2)-st.terms(end,1))<=1e-7*max(1,st.terms(end,1)));
    localARI=zeros(T,1);
    for t=1:T
        localARI(t)=cluster_score(B{t}(:,2:end),D.Bt{t}(:,2:end));
    end
    active=any(A~=0,2); actual=any(D.A~=0,2);
    rows(m).method=names{m};
    rows(m).iterations=st.nIter;
    rows(m).stopped_by_tolerance=st.converged;
    rows(m).initial_objective=st.Fval(1);
    rows(m).objective=st.Fval(end);
    rows(m).train_rmse=sqrt(mean(residual.^2));
    rows(m).theta_rel_error=norm(fit-truth,'fro')/norm(truth,'fro');
    rows(m).active_rows=nnz(active);
    rows(m).row_f1=f1(active,actual);
    rows(m).local_nnz=nnz(F);
    rows(m).true_local_nnz=nnz(F0);
    rows(m).local_sparsity=1-nnz(F)/numel(F);
    rows(m).true_local_sparsity=1-nnz(F0)/numel(F0);
    rows(m).local_support_f1=f1(F~=0,F0~=0);
    rows(m).local_ap=average_precision(abs(F(:)),F0(:)~=0);
    rows(m).mean_sample_ari=mean(localARI);
    rows(m).task_ari_global=cluster_score(G,G0);
    rows(m).task_ari_mean=cluster_score(b,G0);
    rows(m).runtime_s=st.time;
    fprintf('%s: active rows %s, theta rel.err. %.5f, task ARI %.4f, mean sample ARI %.4f\n',...
        names{m},mat2str(find(active)'),rows(m).theta_rel_error,...
        rows(m).task_ari_global,rows(m).mean_sample_ari);
end
h2=fopen(fullfile(out,'mmtpl_synthetic.csv'),'w'); assert(h2>=0);
closeTable=onCleanup(@()fclose(h2)); %#ok<NASGU>
fprintf(h2,'%s\n',strjoin(fieldnames(rows),','));
for row=rows
    fields=struct2cell(row);
    fprintf(h2,'%s',row.method); fprintf(h2,',%.15g',fields{2:end}); fprintf(h2,'\n');
end
end

function C=mean_models(B)
C=zeros(size(B{1},1),numel(B));
for t=1:numel(B)
    C(:,t)=B{t}(:,1)+mean(B{t}(:,2:end),2);
end
end

function score=f1(P,T)
score=2*nnz(P&T)/max(nnz(P)+nnz(T),1);
end

function score=average_precision(S,T)
[sorted,order]=sort(S,'descend'); cut=find([diff(sorted)~=0;true]);
tp=cumsum(T(order)); precision=tp(cut)./cut;
score=sum(precision.*diff([0;tp(cut)]))/nnz(T);
end

function ari=cluster_score(Z,Y)
[~,~,labels]=unique(Y','rows'); k=max(labels);
n=size(Z,2); C=zeros(size(Z,1),k);
% Deterministic farthest-first seeding, followed by Lloyd iterations.
[~,first]=max(sum((Z-mean(Z,2)).^2,1));
C(:,1)=Z(:,first); distances=inf(1,n);
for j=2:k
    distances=min(distances,sum((Z-C(:,j-1)).^2,1));
    [~,idx]=max(distances); C(:,j)=Z(:,idx);
end
pred=zeros(1,n);
for iter=1:100
    old=pred; d2=zeros(k,n);
    for j=1:k, d2(j,:)=sum((Z-C(:,j)).^2,1); end
    [~,pred]=min(d2,[],1);
    if isequal(pred,old), break; end
    for j=1:k
        in=pred==j;
        if any(in), C(:,j)=mean(Z(:,in),2); end
    end
end
tbl=accumarray([labels(:),pred(:)],1);
pairs=@(x)sum(x(:).*(x(:)-1))/2;
a=pairs(sum(tbl,1)); b=pairs(sum(tbl,2)); expected=a*b/pairs(n);
denom=(a+b)/2-expected;
if denom==0, ari=1; else, ari=(pairs(tbl)-expected)/denom; end
end
