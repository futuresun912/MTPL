function [theta, STATS, A, B] = Least_MMTPL(data, target, S, lambda1, lambda2, lambda3, opts)
%LEAST_MMTPL Multi-level network Lasso. Each data{t} is d-by-n(t).
%   Original API order: lambda1 = ||A||_2,1, lambda2 = graph, lambda3 = ||B||_1.
%   In Wang, Fei & Sun (Pattern Recognition 2025), these are lambda3,1,2.
%   S has one global node then n(t) local nodes per task. The graph term
%   sums over ordered pairs as in equations (8) and (12).
%   opts.warmSteps (default 0) adds preliminary alternating iterations.
%   All penalties start at opts.warmFraction (default .1) of target and
%   increase geometrically. STATS.warmFval scores each candidate at the
%   target penalties, starting at step 0. The best starts STATS.Fval.
%   STATS.warmTime is included in total time. nIter counts main steps only.
%   opts.init = 0 original random, 1 original ridge + random, 2 ridge,
%               3 graph-component ridge. opts.p in (0,1], default 1.
%   Optional opts.initialA (d-by-T) and opts.initialB (d-by-(N+T))
%   override init together. Only use weights learned on training data.
%   opts.residual in [0,1] seeds a fraction of the ridge residual in
%   the final (constant-one) feature when init=2, default zero.
%   opts.cliqueMoves (default false) accelerates exactly fused components
%   on disjoint complete local graphs with p=1. A dual-flow check tests
%   whether splitting them can lower the objective at fixed component means.
%   STATS.cliqueRatio <= 1 certifies only this restricted claim. A failed
%   test releases the ties for the remaining iterations.
%   opts.nIterIn, nIterOut, nIterGraph bound proximal, outer, and reweighting
%   loops. opts.fixedA = true freezes A at ones for the paper's ablation.
%   opts.part (or mode) = 'full', 'global' or 'local'. opts.balance enables rescaling
%   of the factors while preserving their product. No toolbox required.
%   In line mode an analytical diagonal bound replaces backtracking.
%   STATS.terms columns are SSE and weighted A, graph, B penalties.
%   STATS.work counts B proximal passes, graph reweights and A passes.
%   STATS.warmWork gives these counts separately for the warm steps.
%   STATS.converged denotes the relative objective tolerance only. The
%   factorized problem is nonconvex and a stationary point is not guaranteed.
if nargin < 7, opts = struct(); end
clock0 = tic;
cfg = struct('init',2,'p',1,'nIterIn',30,'nIterOut',1000,'nIterGraph',1,...
    'warmSteps',0,'warmFraction',.1,...
    'absTol',1e-3,'dbFlag',false,'flagEta','line','eta',1e-5,'fixedA',false,...
    'cliqueMoves',false,'seed',0,'residual',0,'part','full','balance',true,'ridge',1e-2,'smooth',1e-3);
fields = fieldnames(opts);
for k = 1:numel(fields), cfg.(fields{k}) = opts.(fields{k}); end
if isfield(opts,'mode') && ~isfield(opts,'part'), cfg.part=opts.mode; end
T = numel(data);
assert(T>0 && numel(target)==T && iscell(data) && iscell(target),'Invalid task cells');
d = size(data{1},1);
assert(d>0,'Empty feature dimension');
n = zeros(1,T);
for t = 1:T
    n(t) = size(data{t},2);
    assert(n(t)>0 && size(data{t},1)==d && numel(target{t})==n(t),'Inconsistent task dimensions');
    target{t}=reshape(target{t},1,[]);
end
N = sum(n); K = N+T;
X = double([data{:}]); y = double([target{:}]);
assert(isreal(X) && isreal(y) && all(isfinite(X(:))) && all(isfinite(y)), 'Non-finite or complex data');
assert(isequal(size(S),[K K]),'S needs one global and n(t) local nodes per task');
weights = [lambda1 lambda2 lambda3];
assert(numel(weights)==3 && all(isfinite(weights)) && all(weights>=0),'Invalid regularization');
assert(isscalar(cfg.p) && cfg.p>0 && cfg.p<=1,'p must be in (0,1]');
assert(isnumeric(cfg.warmSteps) && isscalar(cfg.warmSteps) && isreal(cfg.warmSteps) && isfinite(cfg.warmSteps) && ...
    cfg.warmSteps>=0 && cfg.warmSteps==fix(cfg.warmSteps),'warmSteps must be a nonnegative integer.');
assert(isnumeric(cfg.warmFraction) && isscalar(cfg.warmFraction) && isreal(cfg.warmFraction) && cfg.warmFraction>0 && ...
    cfg.warmFraction<=1,'warmFraction must be in (0,1].');
cfg.warmSteps=double(cfg.warmSteps); cfg.warmFraction=double(cfg.warmFraction);
counts = [cfg.nIterIn cfg.nIterOut cfg.nIterGraph];
assert(all(isfinite(counts)) && all(counts>0 & counts==floor(counts)),'Invalid iteration limits');
assert(all(isfinite([cfg.absTol cfg.smooth cfg.eta cfg.ridge])) && cfg.absTol>=0 && cfg.smooth>0 && cfg.eta>0 && cfg.ridge>0,'Invalid numerical parameters');
assert(any(strcmp(cfg.flagEta,{'line','fixed'})),'Unknown flagEta');
assert(any(strcmp(cfg.part,{'full','local','global'})),'Unknown model part');
assert(isscalar(cfg.residual) && cfg.residual>=0 && cfg.residual<=1,'Invalid residual fraction');
fixedStep = strcmp(cfg.flagEta,'fixed');
g = 1+cumsum([0 n(1:end-1)+1]);
task = repelem(1:T,n);
l = (1:N)+task;
gt = g(task);
H = sparse(1:N,task,1,N,T);
freeze = [];
if strcmp(cfg.part,'global'), freeze = l; end
if strcmp(cfg.part,'local'), freeze = g; end
% Merge the two orientations after taking the p-th power. Self-loops
% contribute exactly zero. Zero-weight edges are never evaluated.
S = sparse(double(S));
sv = nonzeros(S);
assert(isreal(sv) && all(isfinite(sv)) && all(sv>=0),'S needs finite nonnegative weights');
Sp = spfun(@(v) v.^cfg.p,S);
[ei,ej,ew] = find(triu(Sp+Sp',1));
if lambda2==0, ei=zeros(0,1); ej=ei; ew=ei; end
if isfield(cfg,'initialA') || isfield(cfg,'initialB')
    assert(isfield(cfg,'initialA') && isfield(cfg,'initialB'),'Supply both initial factors.');
    A=double(cfg.initialA); F=double(cfg.initialB);
    assert(isequal(size(A),[d T]) && isequal(size(F),[d K]) && isreal(A) && ...
           isreal(F) && all(isfinite(A(:))) && all(isfinite(F(:))),'Invalid initial factors.');
else
    [A,F] = mmtpl_start(data,target,S,g,l,n,cfg);
end
F(:,freeze) = 0;
if cfg.fixedA
    F = F.*A(:,repelem(1:T,n+1));
    A = ones(d,T);
end
clique=false; cliqueRatio=NaN; cliqueSteps=0;
if cfg.cliqueMoves
    assert(cfg.p==1 && lambda2>0 && strcmp(cfg.part,'full'),...
           'Clique moves require p=1, full model and positive graph penalty.');
    C=mmtpl_cliques(S,l,g);
    clique=~isempty(C) && isequal(F(:,l),F(:,l(C.representative)));
    if clique, localEdge=ismember(ei,l); end
end
% Loss and derivatives use only the observed columns, without blkdiag(X).
hist = zeros(cfg.nIterOut+1,1);
parts = zeros(cfg.nIterOut+1,4);
work = zeros(cfg.nIterOut,3);
[hist(1),parts(1,:),dist] = evaluate(A,F);
assert(isfinite(hist(1)),'Non-finite initial objective. Check scaling and p.');
stop = false;
warmTime=0; warmBestStep=0; warmFval=zeros(cfg.warmSteps+1,1);
warmFval(1)=hist(1); warmWork=zeros(cfg.warmSteps,3);
if cfg.warmSteps>0
    clockWarm=tic;
    bestA=A; bestF=F; tiedStart=clique;
end
for pass = 1:cfg.warmSteps+cfg.nIterOut
    out=pass-cfg.warmSteps;
    if out<=0
        % Take one outer step at each reduced penalty, reusing the sparse
        % graph, distances, current factors and ordinary update code.
        out=1;
        scale=cfg.warmFraction^((cfg.warmSteps-pass+1)/cfg.warmSteps);
        lambda1=weights(1)*scale; lambda2=weights(2)*scale; lambda3=weights(3)*scale;
        [hist(1),parts(1,:)]=evaluate(A,F,dist);
        work(1,:)=0;
    end
    A0 = A; F0 = F;
    Z = X.*A(:,task);
    % A diagonal quadratic upper bound follows from weighted Cauchy-Schwarz.
    % Each observation has both a local and a global copy of its features.
    denom = zeros(d,K);
    denom(:,l) = 4*abs(Z).*sum(abs(Z),1);
    denom(:,g) = denom(:,l)*H;
    if clique
        cliqueSteps=cliqueSteps+1;
        pooled=denom(:,l)*C.mean;
        denom(:,l)=pooled(:,C.member);
    end
    last = hist(out);
    for irls = 1:cfg.nIterGraph
        Fprev = F;
        % For p<1 the common normalization cannot be dropped. Use the
        % tangent to the smoothed graph penalty as a quadratic majorizer.
        if isempty(ei)
            L = sparse(K,K); degree = zeros(1,K);
        else
            delta = hypot(dist, max(1e-10,cfg.smooth/(out*irls)));
            normP = sum(ew.*delta.^cfg.p)^(1/cfg.p);
            w = lambda2 * normP^(1-cfg.p) .* ew .* delta.^(cfg.p-2);
            assert(all(isfinite(w)),'Non-finite graph majorizer. Check scaling and p.');
            % Local graph costs vanish identically along tied directions.
            if clique, w(localEdge)=0; end
            W = sparse(ei,ej,w,K,K);
            W = W+W'; degree = full(sum(W,1));
            L = spdiags(degree',0,K,K)-W;
        end
        if fixedStep
            step = cfg.eta;
        else
            step = 1./max(denom+2*degree,1e-12);
        end
        U = F; q = 1; old = Inf;
        for k = 1:cfg.nIterIn
            residual = sum(Z.*(U(:,l)+U(:,gt)),1)-y;
            G = zeros(d,K);
            G(:,l) = Z.*(2*residual);
            G(:,g) = G(:,l)*H;
            if clique
                % Average both gradients and curvature. This also divides
                % the component's repeated l1 penalty by its cardinality.
                pooled=G(:,l)*C.mean;
                G(:,l)=pooled(:,C.member);
            end
            G = G + U*L;
            V = U-step.*G;
            V = sign(V).*max(abs(V)-lambda3*step,0);
            V(:,freeze) = 0;
            r = sum(Z.*(V(:,l)+V(:,gt)),1)-y;
            f = r*r' + .5*sum(sum((V*L).*V)) + lambda3*sum(abs(V(:)));
            if f>old && q>1
                U=F; q=1; continue
            end
            qnew = (1+sqrt(1+4*q*q))/2;
            U = V+((q-1)/qnew)*(V-F);
            F = V; q = qnew;
            if abs(old-f)<cfg.absTol*.1*max(old,eps), break; end
            old = f;
        end
        if clique
            % Finish the local update with exact one-coordinate minimizers.
            % Every tied move leaves all within-component distances zero.
            r=sum(Z.*(F(:,l)+F(:,gt)),1)-y;
            for feature=1:d
                z=Z(feature,:);
                b=F(feature,l(C.nodes));
                h=2*(z.^2)*C.mean;
                q=h.*b-2*(z.*r)*C.mean;
                v=sign(q).*max(abs(q)-lambda3,0)./max(h,realmin);
                v(h==0)=0;
                r=r+z.*(v(C.member)-b(C.member));
                F(feature,l)=v(C.member);
            end
        end
        work(out,1) = work(out,1)+k;
        work(out,2) = irls;
        [current,~,nextdist] = evaluate(A,F);
        if ~isfinite(current) || current>last
            F = Fprev; break
        end
        dist = nextdist;
        if abs(last-current)<cfg.absTol*.1*max(last,eps), break; end
        last = current;
    end
    if ~cfg.fixedA
        Z = X.*(F(:,l)+F(:,gt));
        if fixedStep
            step = cfg.eta;
        else
            % One step per row keeps the l2,1 proximal map exact.
            step = 1./max(max((2*abs(Z).*sum(abs(Z),1))*H,[],2),1e-12);
        end
        U = A; q = 1; old = Inf;
        for k=1:cfg.nIterIn
            residual = sum(Z.*U(:,task),1)-y;
            G = (Z.*(2*residual))*H;
            V = U-step.*G;
            V = V.*max(1-lambda1*step./max(sqrt(sum(V.^2,2)),eps),0);
            r = sum(Z.*V(:,task),1)-y;
            f = r*r'+lambda1*sum(sqrt(sum(V.^2,2)));
            if f>old && q>1
                U=A; q=1; continue
            end
            qnew = (1+sqrt(1+4*q*q))/2;
            U = V+((q-1)/qnew)*(V-A);
            A = V; q = qnew;
            if abs(old-f)<cfg.absTol*.1*max(old,eps), break; end
            old = f;
        end
        work(out,3) = k;
    end
    % Updating A does not change any graph distance in B.
    [val,terms,dist] = evaluate(A,F,dist);
    if cfg.balance && ~cfg.fixedA && terms(2)>0 && sum(terms(3:4))>0
        % The penalty along A <- c*A, B <- B/c is c*RA + RB/c.
        c = sqrt(sum(terms(3:4))/terms(2));
        A=A*c; F=F/c; dist=dist/c;
        terms(2)=terms(2)*c; terms(3:4)=terms(3:4)/c; val=sum(terms);
    end
    if ~isfinite(val) || val>hist(out)
        A=A0; F=F0;
        val=hist(out); terms=parts(out,:);
        [~,~,dist]=evaluate(A,F);
        if fixedStep, error('MMTPL:step','Fixed step rejected. Reduce opts.eta or use line mode.'); end
    end
    hist(out+1)=val; parts(out+1,:)=terms;
    if cfg.dbFlag, fprintf('MMTPL %d  objective %.10g\n',out,val); end
    stop = abs(hist(out)-val)<cfg.absTol*max(hist(out),eps);
    if clique && (stop || out==cfg.nIterOut)
        % On a clique of size c, flows (g_j-g_i)/c have divergence
        % mean(g)-g_i. They offset all within-clique loss gradients if
        % their norms fit in the dual balls for the actual graph penalty.
        Z=X.*A(:,task);
        dloss=Z.*(2*(sum(Z.*(F(:,l)+F(:,gt)),1)-y));
        flowNorm=sqrt(sum((dloss(:,C.i)-dloss(:,C.j)).^2,1))';
        cliqueRatio=max(flowNorm./(lambda2*C.capacity));
        if cliqueRatio>1
            clique=false; stop=false;
        end
    end
    if pass<=cfg.warmSteps
        warmWork(pass,:)=work(1,:);
        % Restore the target penalties before recording candidate scores.
        lambda1=weights(1); lambda2=weights(2); lambda3=weights(3);
        warmFval(pass+1)=evaluate(A,F,dist);
        if isfinite(warmFval(pass+1)) && warmFval(pass+1)<warmFval(warmBestStep+1)
            bestA=A; bestF=F; warmBestStep=pass;
        end
        if pass==cfg.warmSteps
            A=bestA; F=bestF; bestA=[]; bestF=[];
            clique=tiedStart && isequal(F(:,l),F(:,l(C.representative)));
            cliqueSteps=0; cliqueRatio=NaN;
            work(1,:)=0;
            [hist(1),parts(1,:),dist]=evaluate(A,F);
            warmTime=toc(clockWarm);
        end
        continue
    end
    if stop, break; end
end
theta = mat2cell(A(:,task).*(F(:,l)+F(:,gt)),d,n);
B = mat2cell(F,d,n+1);
STATS = struct('Fval',hist(1:out+1),'terms',parts(1:out+1,:),...
    'work',work(1:out,:),'iterations',out,'converged',stop,...
    'cliqueSteps',cliqueSteps,'cliqueRatio',cliqueRatio,...
    'nIter',out,'mode',cfg.part,'edgeCount',numel(ei),'time',toc(clock0),'p',cfg.p);

STATS.warmFval=warmFval; STATS.warmBestStep=warmBestStep; STATS.warmTime=warmTime;
STATS.warmWork=warmWork;

    function [value,terms0,dist0] = evaluate(AA,FF,dist0)
        res = sum(X.*AA(:,task).*(FF(:,l)+FF(:,gt)),1)-y;
        if nargin<3
            dist0 = zeros(numel(ei),1);
            % Bound peak temporary storage even for a dense input graph.
            chunk = max(1,floor(2^19/d));
            for head = 1:chunk:numel(ei)
                ii = head:min(head+chunk-1,numel(ei));
                dif = FF(:,ei(ii))-FF(:,ej(ii));
                dist0(ii) = sqrt(sum(dif.^2,1))';
            end
        end
        terms0 = [res*res',lambda1*sum(sqrt(sum(AA.^2,2))),...
                  lambda2*sum(ew.*dist0.^cfg.p)^(1/cfg.p),lambda3*sum(abs(FF(:)))];
        value = sum(terms0);
    end
end

function [A,B] = mmtpl_start(data,target,S,g,l,n,cfg)
% Initialize solely from training observations and their supplied graph.
T = numel(data); d = size(data{1},1); K = T+sum(n);
if cfg.init==0 || cfg.init==1
    saved = rng; guard = onCleanup(@()rng(saved)); %#ok<NASGU>
    if cfg.seed==0, rng('default'); else, rng(cfg.seed,'twister'); end
end
if cfg.init==0
    A = randn(d,T); B = rand(d,K); return
end
assert(any(cfg.init==[1 2 3]),'Unknown initialization');
A = ones(d,T); B = zeros(d,K);
start = 0;
for t = 1:T
    X = double(data{t}); y = double(target{t}(:));
    idx = l(start+(1:n(t))); start = start+n(t);
    R = cfg.ridge*eye(d);
    b = (X*X'+R)\(X*y);
    B(:,g(t)) = b;
    if cfg.init == 1
        B(:,idx) = randn(d,n(t));
    elseif cfg.init == 3 && ~strcmp(cfg.part,'global')
        G = S(idx,idx);
        [order,~,bounds] = dmperm(G+G'+speye(n(t)));
        if numel(bounds)>2 && min(diff(bounds))>d
            % Orient the multiplicative factor by the sign of the global
            % effect and scale by the range of connected-component slopes.
            nc=numel(bounds)-1;
            W=zeros(d,nc); se=W;
            group=zeros(1,n(t));
            for k=1:nc
                sub=order(bounds(k):bounds(k+1)-1);
                U=X(:,sub); group(sub)=k;
                P=(U*U'+R)\U;
                W(:,k)=P*y(sub);
                sigma=norm(y(sub)-U'*W(:,k))/sqrt(numel(sub)-d);
                se(:,k)=sigma*sqrt(sum(P.^2,2));
            end
            % Shrink indistinguishable component slopes only at the start.
            % No support constraint is imposed in the subsequent solver.
            cutoff=sqrt(2*log(max(2,d*nc*T)));
            weak=max(abs(W)-cutoff*se,[],2)<=0;
            orient=sign(b); orient(orient==0)=1;
            W=W.*orient;
            [base,at]=min(W,[],2);
            uncertainty=se(sub2ind([d nc],(1:d)',at));
            near=W-base<=cutoff*hypot(se,uncertainty);
            baseline=sum(near.*W,2)./sum(near,2);
            W=near.*baseline+(~near).*W;
            useMedian=min(W,[],2)<0;
            baseline(useMedian)=median(W(useMedian,:),2);
            spread=max(W,[],2)-min(W,[],2);
            a=max(spread,.05*abs(b));
            a=max(a,sqrt(eps)); a(weak)=1e-6;
            W(weak,:)=0; baseline(weak)=0;
            A(:,t)=a.*orient;
            B(:,g(t))=baseline./a;
            B(:,idx)=(W(:,group)-baseline)./a;
        end
    end
    if strcmp(cfg.part,'local') && cfg.init~=1
        % Absorb the global column before the caller freezes it at zero.
        % Without component fits the local columns are zero and this
        % reduces to the same repeated ridge slope as initialization 2.
        B(:,idx) = B(:,idx)+B(:,g(t));
    end
    if cfg.init==2 && cfg.residual>0 && ~strcmp(cfg.part,'global')
        assert(all(X(end,:)==1),'Residual initialization requires a constant-one final feature.');
        B(end,idx) = B(end,idx)+cfg.residual*(y'-b'*X);
    end
end
end


function C=mmtpl_cliques(S,l,g)
% Return an empty map for graphs that cannot use the accelerated moves.
C=[]; N=numel(l);
if nnz(S(l,g)) || nnz(S(g,l)), return; end
W=S(l,l); W=W+W'; W=W-spdiags(diag(W),0,N,N);
[order,~,bounds]=dmperm(W+speye(N));
sizes=diff(bounds); nc=numel(sizes);
if nnz(W)==0 || nnz(W)~=sum(sizes.*(sizes-1)), return; end
member=zeros(1,N); member(order)=repelem(1:nc,sizes);
representative=order(bounds(1:end-1));
C.member=member; C.nodes=representative;
C.representative=representative(member);
C.mean=sparse(1:N,member,1./sizes(member),N,nc);
[i,j,w]=find(triu(W,1));
C.i=i; C.j=j;
C.capacity=w(:).*reshape(sizes(member(i)),[],1);
end
