function tune_octave_run(work)
%TUNE_OCTAVE_RUN One solver call for tune_octave.py. Settings are data only.
c=load(fullfile(work,'settings.mat'));
root=fileparts(fileparts(mfilename('fullpath')));
old=path; restore=onCleanup(@()path(old)); %#ok<NASGU>
addpath(fullfile(root,c.method));
isMTPL=strcmp(c.method,'MTPL');
if strcmp(c.stage,'split')
    % Isolate outer labels from every search trial.
    if isMTPL, name='toyData.mat'; else, name='toyData_Syn.mat'; end
    D=load(fullfile(root,c.method,name),'data','target','S');
    rng(c.seed,'twister');
    train=cell(size(D.data)); test=train; val=train; inner=train;
    for t=1:numel(train)
        n=size(D.data{t},2); order=randperm(n); k=round(.2*n);
        test{t}=order(1:k); train{t}=order(k+1:end);
        h=round(.2*numel(train{t}));
        val{t}=train{t}(1:h); inner{t}=train{t}(h+1:end);
    end
    subset(D,isMTPL,inner,val,fullfile(work,'inner.mat'));
    subset(D,isMTPL,train,test,fullfile(work,'outer.mat'));
    return
end
D=load(c.input,'X','Y','S','Q','V','edge');
opts=struct('nIterOut',c.outer,'nIterIn',30,'init',c.init,'warmSteps',c.warmSteps);
L=c.penalties;
if isMTPL
    [theta,s]=Least_MTPL(D.X,D.Y,D.S,L(1),L(2),L(3),c.rank,opts);
else
    [theta,s]=Least_MMTPL(D.X,D.Y,D.S,L(1),L(2),L(3),opts);
end
assert(all(isfinite(s.Fval)) && all(diff(s.Fval)<=1e-7));
assert(abs(s.Fval(1)-min(s.warmFval))<=1e-8*max(1,s.Fval(1)));
pred=network_predict(D.Q,theta,D.edge);
[rmse,nmse,mae]=network_metrics(D.V,pred);
assert(isfinite(rmse));
metrics=struct('rmse',rmse,'nmse',nmse,'mae',mae,'iterations',s.nIter,...
    'warm_best',s.warmBestStep,'warm_s',s.warmTime,'fit_s',s.time,...
    'base_obj',s.warmFval(1),'start_obj',s.Fval(1),'end_obj',s.Fval(end));
save(fullfile(work,'metrics.mat'),'-struct','metrics','-v7');
if strcmp(c.stage,'selected')
    method=c.method; penalties=L; numK=c.rank; stats=s;
    save(fullfile(work,'best.mat'),'method','theta','pred','opts','penalties','numK','stats','-v7');
end
end

function subset(D,isMTPL,train,query,file)
X=cell(numel(train),1); Y=X; Q=X; V=X; S=X; edge=X;
offset=1; keep=[];
for t=1:numel(train)
    a=train{t}; b=query{t};
    X{t}=D.data{t}(:,a); Y{t}=D.target{t}(a);
    Q{t}=D.data{t}(:,b); V{t}=D.target{t}(b);
    if isMTPL
        S{t}=D.S{t}(a,a); edge{t}=D.S{t}(b,a);
    else
        edge{t}=D.S(offset+b,offset+a);
        keep=[keep,offset,offset+a]; %#ok<AGROW>
        offset=offset+1+size(D.data{t},2);
    end
end
if ~isMTPL, S=D.S(keep,keep); end
save(file,'X','Y','S','Q','V','edge','-v7');
end
