function rows = mtpl_synthetic()
%MTPL_SYNTHETIC Check the released IJCAI toy experiment (Fig. 2).
% From the repository root run addpath('MTPL'), then mtpl_synthetic().
% The supplied graph exposes clique membership. This experiment is about
% in-sample parameter recovery with that graph, not prediction on new data.
% Only X, Y and the graph enter training. Exact nonzeros of G(:,2:end)
% are scored after the best within-task row permutation (all 6! choices).
% The global column is reported separately and left out of the local F1.
% Distances use Euclidean norms. Identical designed local codes define
% a true group, which can span several disconnected graph cliques.
% The shared basis penalty is divided equally among task objectives.
root=fileparts(fileparts(mfilename('fullpath')));
prior=path; restore=onCleanup(@()path(prior)); %#ok<NASGU>
addpath(fullfile(root,'MTPL'),fullfile(root,'MMTPL'),fullfile(root,'bench'));
D=load(fullfile(root,'MTPL','toyData.mat'));
out=fullfile(root,'results');
if ~exist(out,'dir'), mkdir(out); end
K=6; lambda=[4 256 64];
opts=struct('init',2,'nIterOut',500,'nIterIn',30,'nIterGraph',2,'absTol',1e-5);
[theta,st,A,B,G]=Least_MTPL(D.data,D.target,D.S,lambda(1),lambda(2),lambda(3),K,opts);
assert(all(isfinite(st.Fval)) && all(diff(st.Fval)<=1e-8));
T=numel(G); rows=struct([]);
for t=1:T
    g=G{t}(:,2:end); g0=D.Gt{t}(:,2:end);
    y=D.target{t}(:)'; residual=y-sum(D.data{t}.*theta{t},1);
    % Eq. (7) counts both directed entries of a symmetric graph.
    [i,j,v]=find(D.S{t}); tv=sqrt(sum((g(:,i)-g(:,j)).^2,1))*v;
    penalty=lambda(1)*(sum(A(:).^2)/T+sum(B{t}(:).^2)) ...
           +lambda(2)*tv+lambda(3)*sum(abs(G{t}(:)));
    [i,j]=find(triu(true(size(g,2)),1));
    same=all(g0(:,i)==g0(:,j),1);
    adjacent=full(D.S{t}(sub2ind(size(D.S{t}),i,j)))'~=0;
    dist=sqrt(sum((g(:,i)-g(:,j)).^2,1));
    % A column permutation of the learned dictionary corresponds to the
    % inverse row permutation of the codes. Signs do not affect support.
    permutations=perms(1:K);
    overlap=double(g~=0)*double(g0~=0)';
    idx=sub2ind([K K],permutations,repmat(1:K,size(permutations,1),1));
    tp=max(sum(overlap(idx),2));
    rows(t).task=t;
    rows(t).iterations=st.nIter;
    rows(t).stopped_by_tolerance=abs(st.Fval(end)-st.Fval(end-1))<opts.absTol*st.Fval(end-1);
    rows(t).task_objective=sum(residual.^2)+penalty;
    rows(t).train_rmse=sqrt(mean(residual.^2));
    rows(t).theta_rel_error=norm(theta{t}-D.theta{t},'fro')/norm(D.theta{t},'fro');
    rows(t).global_nnz=nnz(G{t}(:,1));
    rows(t).true_global_nnz=nnz(D.Gt{t}(:,1));
    rows(t).local_nnz=nnz(g);
    rows(t).true_local_nnz=nnz(g0);
    rows(t).local_sparsity=1-nnz(g)/numel(g);
    rows(t).true_local_sparsity=1-nnz(g0)/numel(g0);
    rows(t).local_support_f1=2*tp/(nnz(g)+nnz(g0));
    rows(t).mean_within_clique=mean(dist(adjacent));
    rows(t).mean_between_cliques=mean(dist(~adjacent));
    rows(t).mean_within_true_group=mean(dist(same));
    rows(t).mean_between_true_groups=mean(dist(~same));
    rows(t).max_within_true_group=max(dist(same));
    rows(t).min_between_true_groups=min(dist(~same));
    fprintf('MTPL task %d, local F1 %.4f, theta rel. error %.5f\n',...
        t,rows(t).local_support_f1,rows(t).theta_rel_error);
end
assert(abs(sum([rows.task_objective])-st.Fval(end))<=1e-8*max(st.Fval(end),1));
fid=fopen(fullfile(out,'mtpl_synthetic.csv'),'w'); assert(fid>=0);
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',strjoin(fieldnames(rows),','));
for row=rows
    fields=struct2cell(row);
    fprintf(fid,'%d',row.task); fprintf(fid,',%.15g',fields{2:end}); fprintf(fid,'\n');
end
h=fopen(fullfile(out,'mtpl_trace.csv'),'w'); assert(h>=0);
closeTrace=onCleanup(@()fclose(h)); %#ok<NASGU>
fprintf(h,'iteration,objective\n');
fprintf(h,'%d,%.15g\n',[0:st.nIter;st.Fval']);
end
