function test_mtpl_components()
%TEST_MTPL_COMPONENTS Check graph-component proposals and their fallback.
root=fileparts(fileparts(mfilename('fullpath')));
prior=path; restore=onCleanup(@()path(prior)); %#ok<NASGU>
addpath(fullfile(root,'MTPL'),fullfile(root,'MMTPL'),fullfile(root,'bench'));
X={ones(1,5),ones(1,5)};
y={[3 -1 5 10 15],[-4 2 3 5 6]};
S={blkdiag(ones(2),ones(3)),blkdiag(ones(2),ones(3))};
o=struct('init',2,'nIterOut',4,'nIterIn',8,'absTol',0);
for penalty=[0 1e5]
    [theta,st,A,B,G]=Least_MTPL(X,y,S,1,penalty,.01,2,o);
    check_fit(theta,st,A,B,G,X,y,S,penalty);
    delta=norm(G{1}(:,2)-G{1}(:,3));
    % The block-constant proposal must not tie predictions by force.
    if penalty==0, assert(delta>1e-3); else, assert(delta<1e-10); end
end
for mode={'global','local'}
    o.mode=mode{1};
    [theta,st,A,B,G]=Least_MTPL(X,y,S,1,1,.01,2,o);
    check_fit(theta,st,A,B,G,X,y,S,1);
    for t=1:2
        if strcmp(o.mode,'global'), assert(nnz(G{t}(:,2:end))==0);
        else, assert(nnz(G{t}(:,1))==0); end
    end
end
o.mode='full';
% A directed path and an empty graph cannot use the clique shortcut.
S={diag(1:4,1),zeros(5)};
[theta,st,A,B,G]=Least_MTPL(X,y,S,1,1,.01,2,o);
check_fit(theta,st,A,B,G,X,y,S,1);
o.init=1;
[~,st1]=Least_MTPL(X,y,S,1,1,.01,2,o);
assert(norm(st.Fval-st1.Fval,inf)<1e-8);
test_local_residual();
fprintf('MTPL component and local residual checks passed.\n');
end

function check_fit(theta,st,A,B,G,X,y,S,l)
assert(all(isfinite(st.Fval)) && all(diff(st.Fval)<=1e-8));
total=sum(A(:).^2);
for t=1:numel(X)
    combined=(A+B{t})*(G{t}(:,1)+G{t}(:,2:end));
    assert(norm(theta{t}-combined,'fro')<1e-8);
    residual=y{t}-sum(X{t}.*combined,1);
    total=total+sum(residual.^2)+sum(B{t}(:).^2)+.01*sum(abs(G{t}(:)));
    for i=1:numel(y{t})
        for j=1:numel(y{t})
            total=total+l*S{t}(i,j)*norm(G{t}(:,i+1)-G{t}(:,j+1));
        end
    end
end
assert(abs(total-st.Fval(end))<1e-8*max(total,1));
end

function test_local_residual()
% Check weighted normal equations independently. K=d reconstructs every
% initial column exactly. Exercise the batched and dual solve branches.
X={[0 0 1 2 3 4 5 6;ones(1,8)], ...
    [0 0 2 3 1;1 1 0 2 1;1 1 2 1 2;ones(1,5)]};
Y={[1 3 1 2 4 -2 1 3],[2 -1 4 5 3]}; window=[3 2];
for t=1:2
    U=X{t}; y=Y{t}; [d,n]=size(U);
    o=struct('init',3,'localWindow',window(t),'localRidge',.2,...
        'ridge',.03,'nIterOut',3,'nIterIn',4,'nIterGraph',1,'keepStart',true);
    S={diag(1:n-1,1)};
    prior=rng;
    [theta,st,A,B,G]=Least_MTPL({U},{y},S,1,.1,.01,d,o);
    assert(isequal(prior,rng));
    check_fit(theta,st,A,B,G,{U},{y},S,.1);
    w=(U*U'+o.ridge*eye(d))\(U*y');
    for i=1:n
        distances=sum((U-U(:,i)).^2,1);
        sorted=sort(distances); cut=sorted(window(t));
        weights=exp(-4*distances/max(cut,eps));
        weights(distances>cut)=0;
        Z=diag(weights);
        expected=w+(U*Z*U'+o.localRidge*eye(d))\(U*Z*(y'-U'*w));
        assert(norm(expected-st.initialTheta{1}(:,i))<1e-9);
    end
    % Duplicate train features remain tied even when the kernel radius is zero.
    assert(norm(st.initialTheta{1}(:,1)-st.initialTheta{1}(:,2))<1e-9);
    for mode={'global','local'}
        o.mode=mode{1}; o.keepStart=false;
        [theta,st,A,B,G]=Least_MTPL({U},{y},S,1,.1,.01,d,o);
        assert(~isfield(st,'initialTheta'));
        check_fit(theta,st,A,B,G,{U},{y},S,.1);
        if strcmp(o.mode,'global'), assert(nnz(G{1}(:,2:end))==0);
        else, assert(nnz(G{1}(:,1))==0); end
    end
end
end
