function test_mmtpl()
%TEST_MMTPL Independently evaluate Eqs. (8), (12) on small directed graphs.
root=fileparts(fileparts(mfilename('fullpath')));
old=path; rng0=rng;
restore=onCleanup(@()cleanup(old,rng0)); %#ok<NASGU>
addpath(fullfile(root,'MTPL'),fullfile(root,'MMTPL'),fullfile(root,'bench'));
rng(41,'twister');
checks=0;
for T=[1 2 5]
    for d=[1 3]
        X=cell(1,T); Y=X; K=0;
        for t=1:T
            n=t+3;
            X{t}=randn(d,n); Y{t}=randn(n,1); K=K+n+1;
        end
        W=rand(K); W(W<.6)=0;
        for p=[1 .5]
            for lambda=[0 1]
                o=struct('p',p,'nIterIn',3,'nIterOut',4,'init',0);
                rng1=rng;
                [th,st,A,B]=Least_MMTPL(X,Y,W,.2,lambda,.1,o);
                assert(isequal(rng1,rng),'The optimizer changed the caller RNG.');
                F=[B{:}]; sse=0;
                for t=1:T
                    model=A(:,t).*(B{t}(:,1)+B{t}(:,2:end));
                    assert(norm(th{t}-model,'fro')<1e-12);
                    sse=sse+sum((sum(X{t}.*model,1)-Y{t}').^2);
                end
                network=0;
                for i=1:K
                    for j=1:K
                        network=network+(W(i,j)*norm(F(:,i)-F(:,j)))^p;
                    end
                end
                value=sse+lambda*network^(1/p)+.2*sum(sqrt(sum(A.^2,2)))+.1*sum(abs(F(:)));
                assert(abs(st.Fval(end)-value)<1e-9*max(1,value));
                assert(all(isfinite(st.Fval)) && all(diff(st.Fval)<=1e-10));
                assert(norm(st.Fval-sum(st.terms,2))<=1e-9*max(1,norm(st.Fval)));
                checks=checks+1;
            end
        end
    end
end
for mode={'global','local'}
    o=struct('part',mode{1},'p',.5,'nIterOut',3,'init',2);
    [~,s,~,B]=Least_MMTPL({ones(1,2)},{[1 1]},sparse(3,3),1,1,1,o);
    if strcmp(mode{1},'global'), assert(nnz(B{1}(:,2:end))==0);
    else, assert(nnz(B{1}(:,1))==0); end
    assert(s.edgeCount==0 && all(isfinite(s.Fval)));
end
fprintf('MMTPL passed %d ordered-pair objective checks and both graph-free ablations.\n',checks);
end

function cleanup(old,rng0)
path(old); rng(rng0);
end
