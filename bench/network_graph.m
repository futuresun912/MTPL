function [local,joint,neighbors] = network_graph(X,Q,k,gamma)
%NETWORK_GRAPH Build sparse sample graphs and a joint multi-level graph.
% Inputs are cell arrays of d-by-n training matrices X and d-by-m queries Q.
% local{t} is the symmetrized graph for task t (MTPL). joint (MMTPL)
% interleaves one task node and all its local nodes, with unit-weight edges
% between different task nodes. neighbors{t} is m-by-n, query by training.
% No query participates in the training graphs. Include all kth-place ties.
% Weights exp(-gamma*EuclideanDistance) follow the released SARCOS code.
if nargin<2, Q=[]; end
if nargin<3, k=5; end
if nargin<4, gamma=.01; end
assert(iscell(X) && ~isempty(X) && (isempty(Q) || (iscell(Q) && numel(Q)==numel(X))));
assert(isscalar(k) && isfinite(k) && k>=1 && k==floor(k));
assert(isscalar(gamma) && isfinite(gamma) && gamma>=0);
T=numel(X); d=size(X{1},1);
local=cell(T,1); neighbors=cell(T,1);
ii=cell(T,1); jj=cell(T,1); ww=cell(T,1);
g=zeros(1,T); offset=0;
for t=1:T
    Z=double(X{t}); n=size(Z,2);
    assert(d>0 && n>0 && size(Z,1)==d && isreal(Z) && all(isfinite(Z(:))));
    G=knn_weights(Z,Z,k,gamma,true);
    local{t}=(G+G')/2;
    if nargout>1
        g(t)=offset+1;
        [i,j,w]=find(local{t});
        ii{t}=i(:)+g(t); jj{t}=j(:)+g(t); ww{t}=w(:);
        offset=offset+n+1;
    end
    if ~isempty(Q) && nargout>2
        U=double(Q{t});
        assert(size(U,1)==d && isreal(U) && all(isfinite(U(:))));
        neighbors{t}=knn_weights(Z,U,k,gamma,false);
    end
end
if nargout>1
    [a,b]=find(~eye(T));
    joint=sparse([vertcat(ii{:}); reshape(g(a),[],1)],...
                 [vertcat(jj{:}); reshape(g(b),[],1)],...
                 [vertcat(ww{:}); ones(numel(a),1)],offset,offset);
end
end

function W=knn_weights(X,U,k,gamma,excludeSelf)
n=size(X,2); m=size(U,2); k=min(n-double(excludeSelf),k);
if k==0 || m==0, W=sparse(m,n); return; end
% Bound pairwise workspace. Sorting the rows separately also preserves
% all duplicate training observations when excluding a single self edge.
block=max(1,min(512,floor(2^19/n)));
blocks=cell(ceil(m/block),1); xx=sum(X.^2,1);
hasMink=exist('mink','builtin') || exist('mink','file');
for h=1:numel(blocks)
    ix=(h-1)*block+1:min(h*block,m);
    Q=U(:,ix);
    qq=sum(Q.^2,1)';
    D=max(0,qq+xx-2*(Q'*X));
    assert(all(isfinite(D(:))),'Non-finite distance. Rescale the input.');
    if excludeSelf
        D(sub2ind(size(D),1:numel(ix),ix))=Inf;
    end
    if hasMink
        sorted=mink(D,k,2);
    else
        sorted=sort(D,2);
    end
    cut=sorted(:,k);
    % Allow roundoff of the Gram formula at a tie.
    tol=32*eps(max(1,max(qq,cut)));
    [i,j]=find(D<=cut+tol);
    dist=sqrt(D(sub2ind(size(D),i,j)));
    w=exp(-gamma*dist);
    assert(all(w>0),'Kernel underflow. Reduce gamma or rescale features.');
    blocks{h}=sparse(i(:),j(:),w(:),numel(ix),n);
end
W=vertcat(blocks{:});
end
