function starts = mmtpl_half_warm(X,Y,S,reg)
%MMTPL_HALF_WARM Training-only calibration for the paired exponent study.
% The last row of X is a constant. Slopes are fitted to centered targets.
% Choose a ridge per response by exact linear-smoother leave-one-out error.
% Matching both objective values at the same initial state corrects for
% differences in graph size AND concentration of edge lengths.
[d,n]=size(X); T=size(Y,2);
assert(all(X(end,:)==1) && size(Y,1)==n && n>1);
[U,D,V]=svd(X(1:end-1,:)','econ');
s=diag(D); projections=U'*Y;
ridgeGrid=2.^(-6:2:10);
best=inf(1,T); press=zeros(d-1,T);
for ridge=ridgeGrid
    filter=s./(s.^2+ridge);
    leverage=(U.^2)*(s.*filter)+1/n;
    W=V*(filter.*projections);
    residual=(Y-X(1:end-1,:)'*W)./max(1-leverage,eps);
    error=sum(residual.^2,1);
    replace=error<best;
    press(:,replace)=W(:,replace);
    best(replace)=error(replace);
end
idx=1:n+1:T*(n+1); local=setdiff(1:T*(n+1),idx);
[i,j,w]=find(S);
starts=struct([]);
for k=1:size(reg,1)
    ridge=reg(k,4);
    if ridge==0
        W=press;
    else
        W=V*((s./(s.^2+ridge)).*projections);
    end
    W=[W;zeros(1,T)];
    % Split each signed slope into two factors without changing predictions.
    A=sign(W).*sqrt(abs(W)+.01);
    A(A==0)=.1; A(end,:)=1;
    B=zeros(d,T*(n+1)); B(:,idx)=W./A;
    residual=Y-X'*W;
    B(end,local)=reg(k,5)*residual(:)';
    % At initialization only the bias varies locally. Cross-task edges
    % involve the complete global vectors. O(E) local workspace suffices.
    lengths=abs(B(end,i)-B(end,j))';
    cross=ismember(i,idx) | ismember(j,idx);
    lengths(cross)=sqrt(sum((B(:,i(cross))-B(:,j(cross))).^2,1))';
    z=w.*lengths;
    if any(z>0)
        ratio=sum(z)/sum(sqrt(z))^2;
    else
        ratio=1/max(1,numel(z));
    end
    starts(k).A=A;
    starts(k).B=B;
    starts(k).ratio=ratio;
    starts(k).smooth=max(1e-5,.05*median(lengths));
end
end
