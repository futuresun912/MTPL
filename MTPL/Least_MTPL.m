function [theta, STATS, A, B, G] = Least_MTPL(X,Y,S,lambda1,lambda2,lambda3,numK,opts)
%LEAST_MTPL Sparse network Lasso, Wang and Sun, IJCAI 2022, Eq. (7).
% X{t}: d-by-n, Y{t}: n responses, S{t}: n-by-n nonnegative adjacency.
% theta{t} = (A+B{t}) * (G{t}(:,1) + G{t}(:,2:end)).
% Penalties in order: squared Frobenius, network fusion, entrywise l1.
% init=0 random, 1 ridge, 2 graph-component ridge, 3 local residual ridge.
% init=3 uses at most localWindow training neighbors plus distance ties
% to seed each personalized model with a weighted ridge residual fit.
% Its localRidge regularizer affects the start only. No test data enter
% training. The model, graph, loss and subsequent updates are unchanged.
% opts.keepStart saves initial training parameters in STATS.initialTheta.
% opts.warmSteps (default 0) adds preliminary alternating iterations.
% All penalties start at opts.warmFraction (default .1) of target and
% increase geometrically. STATS.warmFval scores each candidate at the
% target penalties, starting at step 0. The best starts STATS.Fval.
% STATS.warmTime is included in total time. nIter counts main steps only.
% Modes: full/global/local.
if nargin<8, opts=struct(); end
timer=tic;
o = defaults(opts);
assert(iscell(X) && ~isempty(X) && iscell(Y) && iscell(S));
T=numel(X); d=size(X{1},1); K=numK;
assert(numel(Y)==T && numel(S)==T && d>0 && K>=1 && K==fix(K));
ll=[lambda1,lambda2,lambda3];
assert(numel(ll)==3 && all(isfinite(ll)) && all(ll>=0) && lambda1>0);
prev=rng; cleanup=onCleanup(@()rng(prev)); %#ok<NASGU>
if o.seed==0, rng('default'); else, rng(o.seed,'twister'); end
E=cell(T,1);
for t=1:T
    n=size(X{t},2); Y{t}=double(Y{t}(:)');
    assert(size(X{t},1)==d && numel(Y{t})==n && n>0 && isequal(size(S{t}),[n n]));
    assert(all(isfinite(X{t}(:))) && all(isfinite(Y{t})));
    X{t}=double(X{t}); W=sparse(double(S{t}));
    v=nonzeros(W); assert(all(isfinite(v)) && all(v>=0));
    % Collapse directed pairs without halving the objective. Drop self-loops.
    W=triu(W+W',1); [i,j,w]=find(W);
    E{t}=struct('i',i(:),'j',j(:),'w',w(:),'n',n);
    if o.init==2, E{t}.block=components(W,K); end
end
[A,B,G]=initial(X,Y,E,d,K,o);
polish=o.init==2 && all(cellfun(@(e) ~isempty(e.block),E));
if polish, [A,B,G]=balance(A,B,G,E,ll); end
warmTime=0; warmBestStep=0; warmFval=zeros(o.warmSteps+1,1);
warmFval(1)=objective(X,Y,E,A,B,G,ll);
if o.warmSteps>0
    clockWarm=tic;
    bestA=A; bestB=B; bestG=G;
    for j=1:o.warmSteps
        scale=o.warmFraction^((o.warmSteps-j+1)/o.warmSteps);
        [A,B,G]=alternate(X,Y,E,A,B,G,scale*ll,o,polish);
        % Compare on a common scale, never across different penalties.
        warmFval(j+1)=objective(X,Y,E,A,B,G,ll);
        if isfinite(warmFval(j+1)) && warmFval(j+1)<warmFval(warmBestStep+1)
            bestA=A; bestB=B; bestG=G; warmBestStep=j;
        end
    end
    A=bestA; B=bestB; G=bestG;
    clear bestA bestB bestG
    warmTime=toc(clockWarm);
end
initialTime=toc(timer);
if o.keepStart
    initialTheta=cell(T,1);
    for t=1:T
        initialTheta{t}=(A+B{t})*(G{t}(:,1)+G{t}(:,2:end));
    end
end
F=zeros(o.nIterOut+1,1);
F(1)=warmFval(warmBestStep+1);
for it=1:o.nIterOut
    [A,B,G]=alternate(X,Y,E,A,B,G,ll,o,polish);
    F(it+1)=objective(X,Y,E,A,B,G,ll);
    if ~isfinite(F(it+1)), error('MTPL:nonfinite','Non-finite objective'); end
    if o.dbFlag, fprintf('MTPL %d  %.10g\n',it,F(it+1)); end
    if abs(F(it+1)-F(it)) < o.absTol*max(eps,F(it)), break; end
end
theta=cell(T,1);
for t=1:T, theta{t}=(A+B{t})*(G{t}(:,1)+G{t}(:,2:end)); end
STATS=struct('Fval',F(1:it+1),'nIter',it,'time',toc(timer),'mode',o.mode,'initialTime',initialTime);
STATS.warmFval=warmFval; STATS.warmBestStep=warmBestStep; STATS.warmTime=warmTime;
if o.keepStart, STATS.initialTheta=initialTheta; end
end

function [A,B,G]=alternate(X,Y,E,A,B,G,ll,o,polish)
for t=1:numel(X)
    Q=(A+B{t})'*X{t};
    if o.init==2 && ~isempty(E{t}.block) && ~strcmp(o.mode,'global')
        [G{t},fused]=pooled(Q,Y{t},G{t},E{t},ll,o);
        if fused, continue; end
    end
    G{t}=coefficients(Q,Y{t},G{t},E{t},ll(2),ll(3),o);
end
[A,B]=bases(X,Y,G,A,B,ll(1),o);
if polish, [A,B,G]=balance(A,B,G,E,ll); end
end

function o=defaults(o)
s=struct('nIterOut',60,'nIterIn',30,'nIterGraph',2,'absTol',1e-5,...
    'init',1,'flagEta','line','eta',1e-5,'seed',0,'dbFlag',false,...
    'warmSteps',0,'warmFraction',.1,...
    'localWindow',192,'localRidge',.25,'keepStart',false,...
    'mode','full','maxDirect',500,'cgSteps',40,'ridge',0.1,'smooth',1e-6);
names=fieldnames(s);
for j=1:numel(names)
    k=names{j}; if ~isfield(o,k), o.(k)=s.(k); end
end
assert(isnumeric(o.warmSteps) && isscalar(o.warmSteps) && isreal(o.warmSteps) && isfinite(o.warmSteps) && ...
    o.warmSteps>=0 && o.warmSteps==fix(o.warmSteps),'warmSteps must be a nonnegative integer.');
assert(isnumeric(o.warmFraction) && isscalar(o.warmFraction) && isreal(o.warmFraction) && o.warmFraction>0 && ...
    o.warmFraction<=1,'warmFraction must be in (0,1].');
o.warmSteps=double(o.warmSteps); o.warmFraction=double(o.warmFraction);
v=[o.nIterOut,o.nIterIn,o.nIterGraph,o.cgSteps];
assert(all(isfinite(v)) && all(v>=1 & v==fix(v)) && o.absTol>=0);
assert(any(o.init==[0 1 2 3]) && any(strcmp(o.mode,{'full','global','local'})));
if o.init==3
    assert(isscalar(o.localWindow) && isfinite(o.localWindow) && o.localWindow>=1 ...
        && o.localWindow==fix(o.localWindow),'localWindow must be a positive integer.');
    assert(isscalar(o.localRidge) && isfinite(o.localRidge) && o.localRidge>0,...
        'localRidge must be positive.');
end
assert(any(strcmp(o.flagEta,{'fixed','line'})) && o.eta>0 && o.smooth>0 && o.ridge>0);
end

function [A,B,G]=initial(X,Y,E,d,K,o)
T=numel(X); B=cell(T,1); G=B;
if o.init==0
    A=randn(d,K);
    for t=1:T, B{t}=randn(d,K); end
    for t=1:T, G{t}=randn(K,E{t}.n+1); end
else
    W=zeros(d,T);
    for t=1:T
        W(:,t)=ridgeFit(X{t},Y{t},o.ridge);
    end
    [U,~,~]=svd(W,'econ'); r=min(size(U,2),K);
    A=zeros(d,K); A(:,1:r)=U(:,1:r);
    for t=1:T
        e=E{t}; n=e.n;
        H=W(:,t); id=ones(1,n);
        if o.init==3 && ~strcmp(o.mode,'global')
            [C,G{t}]=local_start(X{t},Y{t},W(:,t),K,o);
            B{t}=C-A;
            continue
        end
        if o.init==2 && ~isempty(e.block)
            id=e.block.id; H=zeros(d,max(id));
            for c=1:size(H,2)
                a=id==c;
                H(:,c)=ridgeFit(X{t}(:,a),Y{t}(a),o.ridge);
            end
        end
        % Estimate a compact dictionary from training responses only.
        if size(H,2)>1
            [U,D,V]=svd(H,'econ'); r=min(K,size(D,1));
            C=zeros(d,K); C(:,1:r)=U(:,1:r)*sqrt(D(1:r,1:r));
            L=zeros(K,size(H,2)); L(1:r,:)=sqrt(D(1:r,1:r))*V(:,1:r)';
            % Orthogonal rotation for sparse initial scores.
            R=eye(K);
            for q=1:24
                Z=L'*R; [u,~,v]=svd(L*(Z.^3-Z.*mean(Z.^2,1)),'econ');
                R=u*v';
            end
            C=C*R; L=R'*L;
            b=median(L,2); G{t}=[b,L(:,id)-b]; B{t}=C-A;
        else
            h=A'*H; C=A;
            if norm(h)<1e-8, h(1)=1; end
            B{t}=(H-C*h)*h'/(h'*h);
            G{t}=[h,zeros(K,n)];
        end
    end
    % Minimum-penalty common basis for fixed task dictionaries.
    C=cellfun(@(b)b+A,B,'UniformOutput',false);
    A=sum(cat(3,C{:}),3)/(T+1);
    for t=1:T, B{t}=C{t}-A; end
end
for t=1:T
    if strcmp(o.mode,'local')
        G{t}(:,2:end)=G{t}(:,2:end)+G{t}(:,1); G{t}(:,1)=0;
    elseif strcmp(o.mode,'global'), G{t}(:,2:end)=0; end
end
end

function w=ridgeFit(X,y,reg)
[d,n]=size(X);
if d<=n, w=(X*X'+reg*eye(d))\(X*y');
else, w=X*((X'*X+reg*eye(n))\y'); end
end

function [C,G]=local_start(X,y,w,K,o)
% Around each training point, fit a correction to the global ridge fit.
% The Gaussian at the last included neighbor has weight exp(-4).
% Track only a block of distances, independently of the number of tasks.
[d,n]=size(X); q=min(n,o.localWindow);
res=y-w'*X;
H=zeros(d,n);
xx=sum(X.^2,1);
% For short feature vectors one matrix multiply assembles every local
% normal equation in a block. Limit cached moments to 16 MiB of doubles.
batch=d<=q && d*(d+1)*n<=2^21 && n<=6*q;
if batch
    gram=reshape(reshape(X,d,1,n).*reshape(X,1,d,n),d*d,n);
    moments=[gram; X.*res]; clear gram
    R=o.localRidge*eye(d);
end
block=max(1,min(256,floor(2^18/n)));
for lo=1:block:n
    idx=lo:min(n,lo+block-1);
    D=max(0,xx'+xx(idx)-2*(X'*X(:,idx)));
    D(sub2ind(size(D),idx,1:numel(idx)))=0;
    sorted=sort(D,1);
    cut=sorted(q,:); tol=32*eps(max(1,xx(idx)));
    if batch
        weights=exp(-4*D./max(cut,tol));
        weights(D>cut+tol)=0;
        M=moments*weights;
        for j=1:numel(idx)
            H(:,idx(j))=w+(reshape(M(1:d*d,j),d,d)+R)\M(d*d+1:end,j);
        end
    else
        for j=1:numel(idx)
            near=find(D(:,j)<=cut(j)+tol(j));
            weights=exp(-2*D(near,j)'/max(cut(j),tol(j)));
            U=X(:,near).*weights;
            H(:,idx(j))=w+ridgeFit(U,res(near).*weights,o.localRidge);
        end
    end
end
% Balance the two factors of the truncated SVD. For fixed totals, a
% coordinatewise median of [0, totals] minimizes the joint L1 penalty.
[U,D,V]=svd(H,'econ'); r=min([K,d,n]);
scale=sqrt(diag(D(1:r,1:r)));
C=zeros(d,K); C(:,1:r)=U(:,1:r).*scale';
Z=zeros(K,n); Z(1:r,:)=scale.*V(:,1:r)';
g=median([zeros(K,1),Z],2);
G=[g,Z-g];
end

function G=coefficients(Q,y,G,e,l2,l3,o)
% Majorize graph TV on its edges. Compare against the exact nonsmooth
% objective before accepting each inexact inner solve.
n=e.n; line=strcmp(o.flagEta,'line');
shared=~strcmp(o.mode,'local'); local=~strcmp(o.mode,'global');
if ~local, l2=0; end
orig=cost(Q,y,G,e,l2,l3);
for h=1:o.nIterGraph
    if l2>0 && ~isempty(e.w)
        delta=G(:,e.i+1)-G(:,e.j+1);
        a=l2*e.w./max(o.smooth,sqrt(sum(delta.^2,1))');
        W=sparse(e.i,e.j,a,n,n); W=W+W';
        L=spdiags(sum(W,2),0,n,n)-W;
    else
        L=sparse(n,n);
    end
    step=1; scale=[1/max(1,n),ones(1,n)];
    if o.init==0, scale(:)=1; end % match the released random-start metric
    if ~line, step=o.eta; scale(:)=1; end
    best=G; V=G; U=G; z=1; last=inf;
    for j=1:o.nIterIn
        r=sum(Q.*(V(:,1)+V(:,2:end)),1)-y;
        Z=2*Q.*r; grad=[sum(Z,2), Z+V(:,2:end)*L];
        accepted=false;
        for trial=1:80
            tau=step*scale;
            H=V-grad.*tau;
            H=sign(H).*max(abs(H)-l3*tau,0);
            if ~shared, H(:,1)=0; end
            if ~local, H(:,2:end)=0; end
            diff=H-V; localDiff=diff(:,2:end);
            dr=sum(Q.*(diff(:,1)+localDiff),1);
            % Exact quadratic remainder avoids subtracting two large losses.
            if ~line || 2*(dr*dr')+sum(sum((localDiff*L).*localDiff)) <= sum(sum(diff.^2,1)./tau)
                accepted=true; break
            end
            step=step/2;
        end
        if ~accepted, break; end
        val=sum((r+dr).^2)+0.5*sum(sum((H(:,2:end)*L).*H(:,2:end)))+l3*sum(abs(H(:)));
        if o.init==0 || val<=last, best=H; end
        if j>1 && abs(last-val)<0.1*o.absTol*max(eps,last), break; end
        if o.init~=0 && val>last, z=1; end
        znew=(1+sqrt(1+4*z*z))/2;
        V=H+((z-1)/znew)*(H-U); U=H; z=znew; last=val;
    end
    f=cost(Q,y,best,e,l2,l3);
    if ~isfinite(f) || f>orig, break; end
    G=best;
    if orig-f<o.absTol*max(eps,orig), break; end
    orig=f;
end
end

function [A,B]=bases(X,Y,G,A,B,reg,o)
[d,K]=size(A); m=d*K; T=numel(X);
if m<=o.maxDirect
    H=reg*eye(m); b=zeros(m,1);
    for t=1:T
        P=G{t}(:,1)+G{t}(:,2:end);
        % Each row is kron(P(:,i)', X(:,i)'). No replicated identity.
        Z=reshape(reshape(X{t},d,1,[]).*reshape(P,1,K,[]),m,[]);
        D=Z*Z'; c=Z*Y{t}';
        bt=(D+reg*eye(m))\(c-D*A(:));
        H=H+D; b=b+c-D*bt; B{t}=reshape(bt,d,K);
    end
    A=reshape(H\b,d,K);
else
    % Joint matrix-free normal equations for large d*K.
    P=cell(T,1); b=zeros(d,K,T+1); x=b;
    x(:,:,1)=A;
    for t=1:T
        P{t}=G{t}(:,1)+G{t}(:,2:end);
        b(:,:,t+1)=(X{t}.*Y{t})*P{t}'; x(:,:,t+1)=B{t};
    end
    b(:,:,1)=sum(b(:,:,2:end),3);
    [v,~]=pcg(@(v)normal(v,X,P,d,K,reg),b(:),1e-7,o.cgSteps,[],[],x(:));
    score=@(z) z'*normal(z,X,P,d,K,reg)-2*b(:)'*z;
    if score(v)<=score(x(:))
        x=reshape(v,d,K,T+1); A=x(:,:,1);
        for t=1:T, B{t}=x(:,:,t+1); end
    end
end
end

function y=normal(x,X,P,d,K,reg)
U=reshape(x,d,K,[]); y=reg*U;
for t=1:numel(X)
    pred=sum(X{t}.*((U(:,:,1)+U(:,:,t+1))*P{t}),1);
    a=(X{t}.*pred)*P{t}';
    y(:,:,1)=y(:,:,1)+a; y(:,:,t+1)=y(:,:,t+1)+a;
end
y=y(:);
end

function f=cost(Q,y,G,e,l2,l3)
r=sum(Q.*(G(:,1)+G(:,2:end)),1)-y;
a=G(:,e.i+1)-G(:,e.j+1);
f=sum(r.^2)+l2*(sqrt(sum(a.^2,1))*e.w)+l3*sum(abs(G(:)));
end

function f=objective(X,Y,E,A,B,G,l)
f=l(1)*sum(A(:).^2);
for t=1:numel(X)
    f=f+cost((A+B{t})'*X{t},Y{t},G{t},E{t},l(2),l(3))+l(1)*sum(B{t}(:).^2);
end
end

function b=components(W,K)
% Small sets of disconnected cliques admit a cheap fused proposal.
n=size(W,1); b=[];
[p,~,bounds,~]=dmperm(W+W'+speye(n));
count=diff(bounds); m=numel(count);
if m<2 || m>4*K+1 || nnz(W)==0 || nnz(W)~=sum(count.*(count-1))/2, return; end
id=zeros(1,n);
for c=1:m, id(p(bounds(c):bounds(c+1)-1))=c; end
b=struct('id',id,'count',count(:)','P',sparse(1:n,id,1,n,m));
end

function [G,fused]=pooled(Q,y,G,e,l,o)
% Solve the restricted lasso in which coefficients are tied within each
% component. The standard update can still split any of these components.
fused=false; b=e.block; P=b.P; id=b.id; count=b.count;
g=G(:,1); H=(G(:,2:end)*P)./count;
r=y-sum(Q.*(g+H(:,id)),1);
D=max((Q.^2)*P,eps);
for sweep=1:min(o.nIterIn,12)
    old=[g,H];
    for j=1:size(Q,1)
        q=Q(j,:);
        u=H(j,:)+((q.*r)*P)./D(j,:);
        z=sign(u).*max(0,abs(u)-0.5*l(3)*count./D(j,:));
        r=r+q.*(H(j,id)-z(id)); H(j,:)=z;
        if strcmp(o.mode,'full')
            d=max(q*q',eps); u=g(j)+q*r'/d;
            z=sign(u)*max(0,abs(u)-0.5*l(3)/d);
            r=r+q*(g(j)-z); g(j)=z;
        end
    end
    if norm([g,H]-old,'fro')<=o.absTol*max(1,norm(old,'fro')), break; end
end
if strcmp(o.mode,'full')
    % With fixed total coefficients a median minimizes the entrywise l1.
    delta=median([-g,H(:,id)],2); g=g+delta; H=H-delta;
end
V=[g,H(:,id)];
if cost(Q,y,V,e,l(2),l(3))>cost(Q,y,G,e,l(2),l(3)), return; end
G=V;
% For each clique of size m, assign flow (grad_j-grad_i)/m on its
% edges. Its divergence cancels all within-clique gradient variation.
% If the flow fits in the TV subgradient balls, splitting a clique
% has no first-order advantage over moving the entire clique.
gradNorm=sqrt(sum((2*Q.*r).^2,1));
fused=all(2*gradNorm <= l(2)*min(e.w)*count(id));
end

function [A,B,G]=balance(A,B,G,E,l)
% A sign or permutation change leaves the loss, TV and l1 unchanged.
% Realign the factors to the shared dictionary by signed pair swaps.
T=numel(B); K=size(A,2); C=cellfun(@(b) A+b,B,'UniformOutput',false);
A=sum(cat(3,C{:}),3)/(T+1);
for t=1:T
    V=C{t}; M=abs(V'*A); idx=1:K;
    for rep=1:K
        delta=M+M'-diag(M)-diag(M)';
        [gain,where]=max(delta(:));
        if gain<=0, break; end
        [i,j]=ind2sub([K K],where);
        idx([i j])=idx([j i]); M([i j],:)=M([j i],:);
    end
    V=V(:,idx); b=sum(V.*A,1); s=ones(1,K); s(b<0)=-1;
    V=V.*s; G{t}=G{t}(idx,:).*s';
    % On fused cliques the TV is zero. Rescale each column by the
    % minimizer of ||s*V-A||^2 + (lambda3/lambda1)*||g||_1/s.
    e=E{t};
    if l(2)==0 || ~any(any(G{t}(:,e.i+1)~=G{t}(:,e.j+1)))
        a=sum(V.^2,1); b=abs(b);
        h=l(3)/(2*l(1))*sum(abs(G{t}),2)'; use=a>0 & h>0;
        r=b(use)./a(use); q=h(use)./a(use); x=r+q.^(1/3);
        for k=1:6, x=x-(x.^2.*(x-r)-q)./(x.*(3*x-2*r)); end
        V(:,use)=V(:,use).*x; G{t}(use,:)=G{t}(use,:)./x';
    end
    C{t}=V;
end
A=sum(cat(3,C{:}),3)/(T+1);
for t=1:T, B{t}=C{t}-A; end
end
