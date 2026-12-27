function test_network_helpers()
%TEST_NETWORK_HELPERS Deterministic checks for graph, prediction and metrics.
% A duplicate observation is a valid neighbor; only the diagonal is removed.
[L,J,N]=network_graph({[0 1 2 2],0},{[1.5 1],0},1,0);
assert(issparse(J) && issparse(L{1}) && issparse(N{1}));
assert(isequal(full(L{1}),[0 1 0 0;1 0 .5 .5;0 .5 0 1;0 .5 1 0]));
assert(J(1,6)==1 && J(6,1)==1 && nnz(J)==nnz(L{1})+2);
assert(isequal(J(2:5,2:5),L{1}) && nnz(L{2})==0);
assert(isequal(full(N{1}),[0 1 1 1;0 1 0 0]));
[p,c]=network_predict({[1.5 1],0},{[9 1 2 2],5},N);
assert(norm(c{1}-[2 1])<1e-4 && norm(p{1}-[3 1])<1e-4 && p{2}==0);
% The initial weighted mean equals a nonoptimal support point.
[p,c]=network_predict({[1 2]},{[-3 0 1 1 1]},{sparse(ones(2,5))});
assert(norm(c{1}-[1 1])<1e-3 && norm(p{1}-[1 2])<1e-3);
% The correct mean of task RMSE differs from pooled RMSE.
[r,n,a]=network_metrics({[0 2],[0 1 2]}, {[0 2],[1 2 3]});
assert(norm([r n a]-[.6 .6 .6])<1e-12);
[~,n]=network_metrics({[1 1]},{[1 1]});
assert(isnan(n));
% Ties at block boundaries are retained, and every sample has valid edges.
A=repmat(0:259,1,2);
[L,J,N]=network_graph({A},{A},1,.01);
assert(nnz(L{1})==520 && nnz(J)==520 && nnz(N{1})==1040);
assert(all(diag(L{1})==0) && all(sum(L{1},2)==1));
disp('Network Lasso graph, Weber and metric checks passed.');
end
