function [pred,thetaQuery]=network_predict(Q,theta,neighbors)
%NETWORK_PREDICT Predict with a weighted geometric median in parameter space.
%   Q{t} and theta{t} use columns for samples. neighbors{t} maps queries
%   (rows) to training samples (columns), as returned by network_graph.
%   Translation equivariance allows using the complete trained models for
%   both methods. Do not add the task intercept or global model twice.
assert(iscell(Q) && iscell(theta) && iscell(neighbors));
T=numel(Q); assert(numel(theta)==T && numel(neighbors)==T);
pred=cell(T,1); thetaQuery=cell(T,1);
for t=1:T
    W=sparse(neighbors{t});
    A=double(theta{t}); U=double(Q{t});
    assert(size(U,1)==size(A,1) && isequal(size(W),[size(U,2),size(A,2)]));
    assert(isreal(W) && all(nonzeros(W)>0) && all(isfinite(nonzeros(W))) && all(sum(W,2)>0));
    assert(isreal(A) && isreal(U) && all(isfinite(A(:))) && all(isfinite(U(:))));
    C=zeros(size(U));
    % Limits temporary storage for high-dimensional, densely tied queries.
    block=max(1,min(1024,floor(2^20/max(1,size(A,1)*nnz(W)/max(1,size(W,1))))));
    for lo=1:block:size(U,2)
        ix=lo:min(lo+block-1,size(U,2));
        C(:,ix)=geometric_median(A,W(ix,:));
    end
    pred{t}=sum(U.*C,1);
    if nargout>1, thetaQuery{t}=C; end
end
end

function C=geometric_median(A,W)
% Batched modified Weiszfeld iteration. When a candidate equals one or
% more training vectors, use their combined weight in the subgradient
% test. This avoids treating a nonoptimal data point as stationary.
[i,j,w]=find(W); i=i(:); j=j(:); w=w(:);
n=size(W,1); H=sparse(1:numel(i),i,1,numel(i),n);
C=(A*W')./full(sum(W,2))';
centers=A(:,j);
stop=false(1,n); previous=inf(1,n);
for iter=1:200
    offset=centers-C(:,i);
    r=sqrt(sum(offset.^2,1))';
    cost=(w.*r)'*H;
    if iter>1
        stop=stop | abs(previous-cost)<=1e-5*max(previous,eps);
        if all(stop), break; end
    end
    previous=cost;
    hit=(r<=32*eps(max(1,sqrt(sum(centers.^2,1))')));
    weights=w./max(r,realmin); weights(hit)=0;
    denom=weights'*H;
    residual=(offset.*weights')*H;
    at=(w.*hit)'*H;
    fraction=max(0,1-at./max(sqrt(sum(residual.^2,1)),realmin));
    fraction(stop | denom==0)=0;
    C=C+residual.*(fraction./max(denom,realmin));
end
end
