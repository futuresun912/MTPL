function test_warmup()
%TEST_WARMUP Check target scoring, ablations and rollback for both solvers.
root=fileparts(fileparts(mfilename('fullpath')));
old=path; guard=onCleanup(@()path(old)); %#ok<NASGU>
addpath(fullfile(root,'MTPL'),fullfile(root,'MMTPL'));
X={[1 -1 2 .5; ones(1,4)],[-1 2 0; ones(1,3)]};
Y={[1 2 -3 5],[2 3 -1]};
S={diag([2 1 .5],1),diag([1 .25],-1)};
W=blkdiag(0,S{1},0,S{2}); W(1,6)=.35;
o=struct('init',0,'nIterOut',1,'nIterIn',4,'absTol',0,'seed',4);
for name={'full','local','global'}
    o.mode=name{1};
    w=o; w.warmSteps=1; w.warmFraction=.25;
    [~,base]=Least_MTPL(X,Y,S,1,.2,.1,2,o);
    [~,low,A,B,G]=Least_MTPL(X,Y,S,.25,.05,.025,2,o);
    [~,s,~,~,final]=Least_MTPL(X,Y,S,1,.2,.1,2,w);
    % The same low-penalty iterate rescored at full regularization.
    penalty=sum(A(:).^2);
    for t=1:2
        [i,j,v]=find(S{t});
        penalty=penalty+sum(B{t}(:).^2)+.1*sum(abs(G{t}(:)))+...
            .2*sqrt(sum((G{t}(:,i+1)-G{t}(:,j+1)).^2,1))*v;
    end
    check(s,base,low.Fval(end)+.75*penalty,final);
    for p=[.5 1]
        o.p=p; w.p=p;
        [~,base]=Least_MMTPL(X,Y,W,1,.2,.1,o);
        [~,low]=Least_MMTPL(X,Y,W,.25,.05,.025,o);
        [~,s,~,final]=Least_MMTPL(X,Y,W,1,.2,.1,w);
        check(s,base,low.terms(end,1)+4*sum(low.terms(end,2:4)),final);
        assert(isequal(size(s.warmWork),[1 3]) && all(s.warmWork>0));
    end
end
% This global coefficient exactly minimizes 5*(2-b)^2 + 2*abs(b).
% Reduced shrinkage moves away from it. The target must reject both moves.
o=struct('initialA',1,'initialB',[1.8 zeros(1,5)],'fixedA',true,...
         'mode','global','warmSteps',2,'nIterOut',2);
[~,s,A,B]=Least_MMTPL({ones(1,5)},{2*ones(1,5)},zeros(6),0,0,2,o);
assert(s.warmBestStep==0 && all(s.warmFval(2:end)>s.warmFval(1)));
assert(A==1 && abs(B{1}(1)-1.8)<1e-10 && nnz(B{1}(2:end))==0);
% Tied local coefficients are eligible for clique updates after warm-up.
o=struct('init',2,'cliqueMoves',true,'warmSteps',2,'nIterOut',4,'nIterIn',3);
[~,s,~,B]=Least_MMTPL({X{1}},{Y{1}},blkdiag(0,ones(4)),.2,100,.1,o);
assert(s.cliqueSteps>0 && s.cliqueSteps<=s.nIter);
assert(all(all(B{1}(:,2:end)==B{1}(:,2))));
assert(norm(s.Fval-sum(s.terms,2),inf)<1e-9);
% With the scale fixed at one, MTPL should simply continue the same fit.
o=struct('init',3,'warmSteps',2,'warmFraction',1,'nIterOut',3,...
         'nIterIn',4,'absTol',0,'keepStart',true,'maxDirect',0);
[theta,s]=Least_MTPL(X,Y,S,1,.2,.1,2,o);
o.warmSteps=0; o.nIterOut=5;
[plain,base]=Least_MTPL(X,Y,S,1,.2,.1,2,o);
assert(norm([theta{:}]-[plain{:}],'fro')<1e-9);
assert(norm([s.warmFval(1:2);s.Fval]-base.Fval,inf)<1e-9);
fprintf('Warm-up score, continuation and rollback checks passed.\n');
end

function check(s,base,score,coefficients)
assert(base.warmTime==0 && base.warmBestStep==0);
assert(abs(base.Fval(1)-s.warmFval(1))<1e-9);
assert(abs(s.warmFval(2)-score)<1e-9*max(1,score));
[best,pos]=min(s.warmFval);
assert(s.warmBestStep==pos-1 && abs(s.Fval(1)-best)<1e-9);
assert(s.warmTime>=0 && s.time>=s.warmTime);
assert(all(diff(s.Fval)<=1e-9) && s.nIter==1);
for t=1:numel(coefficients)
    if strcmp(s.mode,'global'), assert(nnz(coefficients{t}(:,2:end))==0); end
    if strcmp(s.mode,'local'), assert(nnz(coefficients{t}(:,1))==0); end
end
end
