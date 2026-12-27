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
% Equal initial local coefficients and high enough fusion weight admit
% a dual flow. No self-loop is needed in the complete local component.
U=[-1 0 1 2;ones(1,4)]; Y=[1 2 3 4];
W=sparse(5,5); W(2:5,2:5)=ones(4)-eye(4);
o=struct('cliqueMoves',true,'initialA',ones(2,1),'initialB',zeros(2,5),...
         'nIterOut',10,'nIterIn',6,'absTol',1e-3,'fixedA',true);
[theta,s,A,B]=Least_MMTPL({U},{Y},W,.25,100,.1,o);
assert(s.cliqueSteps>0 && s.cliqueRatio<=1);
assert(all(all(B{1}(:,2:end)==B{1}(:,2))));
r=Y-sum(U.*theta{1},1);
f=sum(r.^2)+.25*sum(abs(A(:)))+.1*sum(abs(B{1}(:)));
assert(abs(s.Fval(end)-f)<1e-9);
% A tied stationary point can fail the flow test. The optimizer should
% release it and lower the original objective by separating local slopes.
q=o; q.initialA=1; q.initialB=zeros(1,5);
[~,s,~,B]=Least_MMTPL({ones(1,4)},{[1 -1 2 -2]},W,.25,1e-7,.1,q);
assert(s.cliqueRatio>1 && s.nIter>s.cliqueSteps && s.Fval(end)<s.Fval(1));
assert(any(B{1}(:,2:end)~=B{1}(:,2)));
% A non-clique must fall back to ordinary unconstrained updates.
W(2,3)=0; W(3,2)=0;
[~,s]=Least_MMTPL({U},{Y},W,.25,1,.1,o);
assert(s.cliqueSteps==0);
% Component initialization preserves every fitted slope when the
% task-global column is absorbed into the local-only representation.
X=[-3 -2 -1 1 2 3 -3 -2 -1 1 2 3;ones(1,12)];
Y=[2*X(1,1:6)+1, -3*X(1,7:12)+2];
C=ones(6)-eye(6); S=sparse(blkdiag(0,C,C));
o=struct('init',3,'nIterOut',1,'nIterIn',1);
[~,fullFit]=Least_MMTPL({X},{Y},S,.1,1,.1,o);
o.part='local'; [~,localFit,~,B]=Least_MMTPL({X},{Y},S,.1,1,.1,o);
assert(all(B{1}(:,1)==0) && fullFit.terms(1,1)<.01);
assert(abs(fullFit.terms(1,1)-localFit.terms(1,1))<1e-10);
% A connected graph gives the ordinary ridge fallback.
S=sparse(blkdiag(0,ones(12)-eye(12)));
[~,a]=Least_MMTPL({X},{Y},S,.1,1,.1,o);
o.init=2; [~,b]=Least_MMTPL({X},{Y},S,.1,1,.1,o);
assert(isequal(a.Fval,b.Fval) && a.terms(1,1)>1);
% Match graph penalties for the same starts using directed weights.
X=[-1 0 1 2 -2;ones(1,5)]; Y=[1 -2 0 1 0]';
W=sparse([1 3 4 5 6],[2 2 1 4 5],[.5 .7 1 2 .25],6,6);
warm=mmtpl_half_warm(X,Y,W,[1 .1 .1 0 .5]);
o=struct('initialA',warm.A,'initialB',warm.B,'nIterIn',1,'nIterOut',1);
[~,first]=Least_MMTPL({X},{Y},W,1,.1,.1,o);
o.p=.5; [~,second]=Least_MMTPL({X},{Y},W,1,.1*warm.ratio,.1,o);
assert(abs(first.Fval(1)-second.Fval(1))<1e-10);
fprintf('MMTPL passed %d ordered-pair objective checks and both graph-free ablations.\n',checks);
end

function cleanup(old,rng0)
path(old); rng(rng0);
end
