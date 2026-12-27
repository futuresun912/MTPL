function toy_holdout(method,output,repeats)
%TOY_HOLDOUT Compare parameter blocks on unseen vertices of supplied graphs.
% Retain the author-provided edges from each test vertex to training nodes.
% This conditional prediction task is easier than graph discovery.
if nargin<2, output=fullfile('results',[lower(method) '_vertices.csv']); end
if nargin<3, repeats=5; end
assert(any(strcmp(method,{'MTPL','MMTPL'})) && isscalar(repeats) && repeats>=1 && repeats==fix(repeats));
root=fileparts(fileparts(mfilename('fullpath')));
old=path; reset=onCleanup(@()path(old)); %#ok<NASGU>
addpath(fullfile(root,method),fullfile(root,'bench'));
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
isMTPL=strcmp(method,'MTPL');
if isMTPL, name='toyData.mat'; else, name='toyData_Syn.mat'; end
D=load(fullfile(root,method,name),'data','target','S');
fid=fopen(output,'w'); assert(fid>=0,'Cannot open toy result file.');
closer=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'method,seed,mode,train,test,iterations,initial,final,rmse,nmse,mae\n');
T=numel(D.data);
for seed=62000:61999+repeats
    rng(seed,'twister');
    X=cell(T,1); Y=X; Q=X; truth=X; edge=X; S=X; keep=[]; offset=1;
    for t=1:T
        n=size(D.data{t},2); p=randperm(n); ntest=round(.2*n);
        test=p(1:ntest); train=p(ntest+1:end);
        X{t}=D.data{t}(:,train); Q{t}=D.data{t}(:,test);
        Y{t}=D.target{t}(train); truth{t}=D.target{t}(test);
        if isMTPL
            S{t}=D.S{t}(train,train); edge{t}=D.S{t}(test,train);
        else
            edge{t}=D.S(offset+test,offset+train);
            keep=[keep,offset,offset+train]; %#ok<AGROW>
            offset=offset+n+1;
        end
        assert(all(sum(edge{t},2)>0),'A held-out vertex has no training neighbors.');
    end
    if ~isMTPL, S=D.S(keep,keep); end
    for mode={'full','global','local'}
        opts=struct('mode',mode{1},'nIterOut',40,'nIterIn',30);
        if isMTPL
            opts.init=2; opts.nIterGraph=2;
            [theta,s]=Least_MTPL(X,Y,S,4,256,64,6,opts);
        else
            opts.init=3;
            [theta,s]=Least_MMTPL(X,Y,S,64,1/16,1/4,opts);
        end
        assert(all(isfinite(s.Fval)) && all(diff(s.Fval)<=1e-7));
        pred=network_predict(Q,theta,edge);
        [r,u,a]=network_metrics(truth,pred);
        fprintf(fid,'%s,%d,%s,%d,%d,%d,%.15g,%.15g,%.15g,%.15g,%.15g\n',...
            method,seed,mode{1},sum(cellfun(@numel,Y)),sum(cellfun(@numel,truth)),...
            s.nIter,s.Fval(1),s.Fval(end),r,u,a);
        if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
    end
end
end
